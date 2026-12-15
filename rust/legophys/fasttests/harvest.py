"""Harvest small failing scenes from finished pile runs (portable pile.json final poses).

For every unsettled pile: take the K bodies with the largest settlement path, build
  target + its contact partners dynamic, their contact ring frozen, real table
and run it in legophys (current interpreter's wheel) and in the Rapier reference for S seconds.
Writes harvest.jsonl rows; a row is a candidate engine-defect scene when legophys moves the target
more than LIMIT while Rapier holds it.

usage: python harvest.py OUT.jsonl STATE_DIR RUN_DIR [RUN_DIR...]   (env K, S, LIMIT)
"""
import ast
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import oracles
from frozen import extract, load_state
from grow import contact_graph
from lp_scene import DT
from scenes import Trace

K = int(os.environ.get("K", 3))
S = float(os.environ.get("S", 2.0))
LIMIT = float(os.environ.get("LIMIT", 0.5))


def state_from_pile(pile_json, out):
    d = json.load(open(pile_json))
    seed_dir = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(pile_json))))
    bodies = []
    for i, (p, pose, vel) in enumerate(zip(d["plan"], d["final_poses_xyzwxyz"], d["final_velocities"])):
        mp = os.path.join(seed_dir, "pieces", p["part_id"] + ".json")
        bodies.append({"id": i + 1, "name": p["part_id"], "manifest_path": mp,
                       "manifest_sha256": p.get("manifest_sha256"), "pose_xyz_wxyz": pose, "vel": vel})
    st = {"schema": "fasttests-pile-state-v1", "source": pile_json, "native_sha256": d["engine"].get("native_sha256"),
          "tick": d.get("ticks"), "bodies": bodies}
    json.dump(st, open(out, "w"))
    return d


def worst_bodies(d):
    s = d.get("settlement") or {}
    b = s.get("bodies")
    if isinstance(b, str):
        b = ast.literal_eval(b)
    if not b:
        return []
    b = sorted(b, key=lambda r: -float(r.get("translation_path_m", 0)))
    return [(int(r["id"]), float(r.get("translation_path_m", 0))) for r in b[:K]]


def evaluate(state_path, target):
    st = load_state(state_path)
    g = contact_graph(st)
    dyn = sorted(x for x in g[target])
    ring = set()
    for x in [target] + dyn:
        ring |= g[x]
    ring = sorted(ring - set([target] + dyn))
    sc, ids, _ = extract(st, [target], frozen=ring, dynamic=dyn)
    t0 = time.time()
    w = sc.build()
    tr = Trace(w, int(S / DT), every=25)
    lw = time.time() - t0
    i = ids[target]
    lego = tr.drift(i, 0.0) * 1e3
    row = {"state": state_path, "target": target, "name": st["bodies"][target - 1]["name"], "dynamic": dyn,
           "frozen": ring, "lego_mm": lego, "lego_partner_max_mm": max([tr.drift(ids[x], 0) * 1e3 for x in dyn] + [0]),
           "lego_overlap_mm": float(tr.O.max() * 1e3), "lego_wall_s": lw}
    try:
        fr = oracles.rapier_run(sc, int(S / DT), record_every=50)
        R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
        row["rapier_mm"] = float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
    except Exception as e:
        row["rapier_error"] = repr(e)[:300]
    row["candidate"] = row["lego_mm"] > LIMIT and row.get("rapier_mm", 1e9) < LIMIT
    return row


def main():
    out, state_dir, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(state_dir, exist_ok=True)
    with open(out, "a") as f:
        for run in runs:
            for pj in sorted(glob.glob(os.path.join(run, "seed*", "failed_attempt_*", "pile.json"))):
                d = json.load(open(pj))
                if (d.get("checks") or {}).get("settled", True):
                    continue
                tag = os.path.basename(os.path.dirname(pj))
                sp = os.path.join(state_dir, f"{os.path.basename(run)}__{tag}.json")
                if not os.path.exists(sp):
                    state_from_pile(pj, sp)
                for tgt, path in worst_bodies(d):
                    try:
                        row = evaluate(sp, tgt)
                    except Exception as e:
                        row = {"state": sp, "target": tgt, "error": repr(e)[:300]}
                    row["settlement_path_m"] = path
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(json.dumps({k: row.get(k) for k in ("state", "target", "name", "lego_mm", "rapier_mm", "candidate", "lego_wall_s", "error")}), flush=True)


if __name__ == "__main__":
    main()
