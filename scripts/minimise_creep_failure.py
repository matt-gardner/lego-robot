"""Minimise a pile creep (settle) failure from a restored rc snapshot's poses.

Start: target + its recursive support closure (bodies below whose xy footprint overlaps).
Then delta-debug the non-target bodies while the target still fails the unchanged
settle gate (1 s path window, 1e-4 m) after `secs` from rest. Native only.
"""
import json
import sys
from pathlib import Path

import numpy as np
import legophys

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402

pile_dir, target, secs = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 6.
pieces = pile_dir.parent / "pieces"
plan = json.loads((pile_dir / "pile.json").read_text())["plan"]
w0 = legophys.World.restore((pile_dir / "world.snapshot").read_bytes())
P = [list(map(float, q)) for q in w0.poses()]
text = {i: (pieces / f"{plan[i]['part_id']}.json").read_text() for i in range(len(plan))}
box = {}
for i in range(len(plan)):
    c = b.shape_points(text[i]) @ b.rot(P[i][3:]).T + P[i][:3]
    box[i] = (c.min(0), c.max(0))


def supports(i):
    lo, hi = box[i]
    return {j for j in box if j != i and box[j][1][2] <= hi[2] and box[j][0][2] < lo[2] + .002
            and np.all(np.minimum(hi[:2], box[j][1][:2]) > np.maximum(lo[:2], box[j][0][:2]))}


closure, todo = set(), [target]
while todo:
    i = todo.pop()
    for j in supports(i):
        if j not in closure:
            closure.add(j)
            todo.append(j)


def fails(keep):
    w = None
    for i in [target] + sorted(keep):
        if w is None:
            w = legophys.World.from_catalog_part(text[i], xyz=P[i][:3], wxyz=P[i][3:])
        else:
            w.add_catalog_part(text[i], P[i][:3], P[i][3:])
    w.configure_settlement(1., max_motion_m=1e-4)
    w.step(round(secs / w.dt))
    s = w.settlement(criterion="path")
    return (not s["settled"]) and s.get("worst_index") == 0 and s["worst_path_m"] < .01, s


keep = sorted(closure)
ok, s = fails(keep)
if not ok:  # support closure alone settles: start from the whole pile instead
    keep = [i for i in range(len(plan)) if i != target]
    ok, s = fails(keep)
out = {"pile": str(pile_dir), "engine": legophys.__version__, "target": target, "target_part": plan[target]["part_id"],
       "support_closure": len(keep), "closure_fails": ok, "closure_worst_path_mm": s["worst_path_m"] * 1e3}
if ok:
    n = 2
    while keep:
        chunk = max(1, len(keep) // n)
        for st in range(0, len(keep), chunk):
            trial = keep[:st] + keep[st+chunk:]
            if fails(trial)[0]:
                keep, n = trial, max(n - 1, 2)
                break
        else:
            if chunk == 1:
                break
            n = min(len(keep), n * 2)
    ok2, s2 = fails(keep)
    out.update(minimal=[{"index": i, "part_id": plan[i]["part_id"], "pose": P[i]} for i in keep],
               target_pose=P[target], minimal_fails=ok2, minimal_worst_path_mm=s2["worst_path_m"] * 1e3)
print(json.dumps(out, indent=1))
