"""Harvest deep-overlap pairs from pile.json end states: both bodies of the deepest pair (plus their
contact partners) free, contact ring frozen, real table, started from the recorded (already
overlapped) poses. Records the pair's overlap after 2 s in legophys and in Rapier (depenetration test).

usage: python harvest_overlap.py OUT.jsonl STATE_DIR RUN_DIR   (min overlap env MIN_MM=1.0)
"""
import json, os, sys, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import harvest, oracles
from frozen import extract, load_state
from grow import contact_graph
from lp_scene import DT, quat_rot
from scenes import Trace

MIN = float(os.environ.get("MIN_MM", 1.0))


def pair_overlap(w, a, b):
    worst = 0.0
    for x, y, g in w.current_contacts():
        if {x, y} == {a, b}:
            worst = max(worst, -g)
    return worst * 1e3


def main():
    out, sdir, run = sys.argv[1:4]
    os.makedirs(sdir, exist_ok=True)
    with open(out, "a") as f:
        for pj in sorted(glob.glob(os.path.join(run, "seed*", "failed_attempt_*", "pile.json"))):
            d = json.load(open(pj))
            ov = sorted(d.get("final_overlaps_internal_ids") or [], key=lambda r: r[2])
            if not ov or -ov[0][2] * 1e3 < MIN:
                continue
            a, b, g = ov[0]
            if a == 0 or b == 0:
                continue
            tag = os.path.basename(run) + "__" + os.path.basename(os.path.dirname(pj))
            sp = os.path.join(sdir, tag + ".json")
            if not os.path.exists(sp):
                harvest.state_from_pile(pj, sp)
            st = load_state(sp)
            gr = contact_graph(st)
            dyn = sorted((gr[a] | gr[b] | {b}) - {a, 0})
            ring = set()
            for x in [a] + dyn:
                ring |= gr[x]
            ring = sorted(ring - set([a] + dyn) - {0})
            sc, ids, _ = extract(st, [a], frozen=ring, dynamic=dyn)
            w = sc.build()
            ia, ib = ids[a] + 1, ids[b] + 1  # native body ids (env is 1)
            o0 = pair_overlap(w, ia, ib)
            t0 = time.time()
            w.step(int(2.0 / DT))
            o_l = pair_overlap(w, ia, ib)
            wall = time.time() - t0
            row = {"state": sp, "a": a, "b": b, "names": [st["bodies"][a - 1]["name"], st["bodies"][b - 1]["name"]],
                   "pile_overlap_mm": -g * 1e3, "start_overlap_mm": o0, "lego_overlap_2s_mm": o_l,
                   "dynamic": dyn, "frozen": ring, "lego_wall_s": wall}
            try:
                # Rapier: rebuild at the Rapier end pose and use the legophys geometry query for overlap
                fr = oracles.rapier_run(sc, int(2.0 / DT), record_every=int(2.0 / DT))
                from lp_scene import Scene
                sc2 = Scene()
                for k, (m, x, q) in enumerate(sc.items):
                    bb = fr[-1]["bodies"][k]
                    sc2.add(m, bb[:3], bb[3:7])
                row["rapier_overlap_2s_mm"] = pair_overlap(sc2.build(), ia, ib)
            except Exception as e:
                row["rapier_error"] = repr(e)[:200]
            f.write(json.dumps(row) + "\n"); f.flush()
            print(tag, row["names"], "pile %.2f start %.2f lego2s %.2f rapier2s %s" % (
                row["pile_overlap_mm"], o0, o_l, row.get("rapier_overlap_2s_mm")), flush=True)


if __name__ == "__main__":
    main()
