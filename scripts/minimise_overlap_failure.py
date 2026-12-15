"""Delta-debug a pile overlap failure by re-simulating subsets of the recorded spawn plan.

Each kept part is spawned at its recorded spawn time and pose; omitted parts never
exist. A subset 'fails' if the target pair's final overlap exceeds the threshold.
Native only, deterministic; the result is a fresh minimal input, not a snapshot.
"""
import json
import sys
from pathlib import Path

import legophys

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402


def replay(parts, plan, keep, total_s):
    keep = sorted(keep, key=lambda i: (plan[i]["spawn_time_s"], i))
    w, ids, t = None, {}, 0.
    for i in keep:
        st = plan[i]["spawn_time_s"]
        if w is not None and st > w.time:
            w.step(round((st - w.time) / w.dt))
        text = parts[plan[i]["part_id"]]["text"]
        if w is None:
            w = legophys.World.from_catalog_part(text, xyz=plan[i]["spawn_xyz_m"], wxyz=plan[i]["spawn_wxyz"])
            ids[i] = 1
        else:
            ids[i] = w.add_catalog_part(text, plan[i]["spawn_xyz_m"], plan[i]["spawn_wxyz"])
    w.step(max(0, round((total_s - w.time) / w.dt)))
    return w, ids


def pair_overlap(w, ids, a, b_):
    ia, ib = (0 if a is None else ids[a]), ids[b_]
    return max([-g for x, y, g in w.current_contacts() if {x, y} == {ia, ib}], default=0.)


def minimise(parts, plan, a, b_, total_s, threshold):
    def fails(keep):
        w, ids = replay(parts, plan, keep, total_s)
        return pair_overlap(w, ids, a, b_) > threshold
    base = [i for i in range(len(plan)) if i not in (a, b_)]
    must = [x for x in (a, b_) if x is not None]
    if not fails(base + must):
        return None
    keep, n = base, 2
    while keep:
        chunk = max(1, len(keep) // n)
        for s in range(0, len(keep), chunk):
            trial = keep[:s] + keep[s+chunk:]
            if fails(trial + must):
                keep, n = trial, max(n - 1, 2)
                break
        else:
            if chunk == 1:
                break
            n = min(len(keep), n * 2)
    return keep


if __name__ == "__main__":
    pile = json.loads(Path(sys.argv[1]).read_text())
    pieces = sys.argv[2]
    raw, listing, parts, native, _ = b.load_list(pile["pile_eligible_list"]["path"], pieces_dir=pieces,
                                                 engine_override=bool(pile["pile_eligible_list"].get("engine_override")))
    plan = pile["plan"]
    a_id, b_id, g = min(pile["final_overlaps_internal_ids"], key=lambda c: c[2])
    if len(sys.argv) > 4:
        want = {int(sys.argv[3]), int(sys.argv[4])}
        a_id, b_id, g = next(c for c in pile["final_overlaps_internal_ids"] if {c[0], c[1]} == want)
    a, b_ = (None if a_id == 0 else a_id - 1), b_id - 1
    keep = minimise(parts, plan, a, b_, pile["simulated_s"], 1e-3)
    out = {"source_pile": sys.argv[1], "engine": {"version": legophys.__version__, "native_sha256": native},
           "target_pair": [None if a is None else plan[a]["part_id"], plan[b_]["part_id"]], "pile_overlap_mm": -g * 1e3,
           "minimal_others": None if keep is None else [plan[i] | {"index": i} for i in keep],
           "target_entries": [plan[i] | {"index": i} for i in (a, b_) if i is not None],
           "total_s": pile["simulated_s"], "threshold_mm": 1.0}
    if keep is not None:
        w, ids = replay(parts, plan, keep + [x for x in (a, b_) if x is not None], pile["simulated_s"])
        out["minimal_overlap_mm"] = pair_overlap(w, ids, a, b_) * 1e3
    print(json.dumps(out, indent=1))
