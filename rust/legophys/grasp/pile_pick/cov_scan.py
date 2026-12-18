"""Covered-part GRASP candidates (coordinator / Matt): targets with 1-2 parts resting on them (pile_pick.exposure
covered; each cover itself uncovered, i.e. on top of the pile). Feasibility = dense-pick's planner at the harness
defaults (no covered gate, finger swept-mesh clearance JAW_BAND_RULE=swept, approach up to 90 deg) with the per-target
base pose search (base_search.search). Prints one JSON line per feasible covered target (base pose + grasp payload),
failures to stderr with the planner's reasons.
usage: ROBOT_FILE=.. cov_scan.py PILE_DIR [MAX_TARGETS]"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
pile = Path(sys.argv[1]); os.environ["PILE"] = str(pile)
import base_search
from pile_pick import shape_points, world_points, exposure

pj = json.loads((pile / "pile.json").read_text())
texts = [(pile.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
P = np.asarray(pj["final_poses_xyzwxyz"], float)
wp = world_points(P, [shape_points(t) for t in texts])
maxn = int(sys.argv[2]) if len(sys.argv) > 2 else 99


def covers(i):
    me = wp[i]; top = me[:, 2].max(); lo, hi = me[:, :2].min(0) - 0.003, me[:, :2].max(0) + 0.003
    return [j for j, o in enumerate(wp) if j != i and (np.all((o[:, :2] >= lo) & (o[:, :2] <= hi), axis=1) & (o[:, 2] > top - 1e-3)).any()]


n = 0
for i in range(len(P)):
    if not exposure(i, wp, margin=0.003, depth=0.0)[0]:
        continue
    cov = covers(i)
    if not cov or len(cov) > 2 or any(covers(j) for j in cov):
        continue
    rec = base_search.search(i)
    rec.update(pile=str(pile), covers=[(j, pj["plan"][j]["part_id"]) for j in cov])
    if rec["status"] == "ok":
        print(json.dumps(rec), flush=True); n += 1
        if n >= maxn:
            break
    else:
        print(json.dumps(rec), file=sys.stderr, flush=True)
