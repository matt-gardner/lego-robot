"""Minimise a pile settle failure: start bodies at recorded final poses with zero
velocity, simulate, and delta-debug the body subset while the target still fails
the unchanged settle criterion (1 s path window, 1e-4 m). Native only."""
import json
import sys
from pathlib import Path

import numpy as np
import legophys

sys.path.insert(0, str(Path(__file__).parent))
import build_large_catalog_piles as b  # noqa: E402


def fails(parts, plan, poses, keep, target, seconds=4.):
    order = [target] + [i for i in keep if i != target]
    w = None
    for i in order:
        t = parts[plan[i]["part_id"]]["text"]
        p = poses[i]
        if w is None:
            w = legophys.World.from_catalog_part(t, xyz=p[:3], wxyz=p[3:])
        else:
            w.add_catalog_part(t, p[:3], p[3:])
    w.configure_settlement(1., max_motion_m=1e-4)
    w.step(round(seconds / w.dt))
    s = w.settlement(criterion="path")
    return (not s["settled"]) and s.get("worst_index") == 0, s, w


def minimise(parts, plan, poses, target):
    keep = [i for i in range(len(plan)) if i != target]
    ok, _, _ = fails(parts, plan, poses, keep, target)
    if not ok:
        return None
    n = 2
    while keep:
        chunk = max(1, len(keep) // n)
        reduced = False
        for s in range(0, len(keep), chunk):
            trial = keep[:s] + keep[s+chunk:]
            if fails(parts, plan, poses, trial, target)[0]:
                keep, n, reduced = trial, max(n - 1, 2), True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(keep), n * 2)
    return keep


if __name__ == "__main__":
    repro = json.loads(Path(sys.argv[1]).read_text())
    raw, listing, parts, native, _ = b.load_list(repro["list"]["path"])
    plan, poses, target = repro["plan"], [list(map(float, p)) for p in repro["final_poses_xyzwxyz"]], repro["target_body_index"]
    alone, s_alone, w = fails(parts, plan, poses, [], target)
    out = {"target_part_id": plan[target]["part_id"], "target_pose": poses[target],
           "fails_alone_from_final_pose": alone, "alone_settlement": s_alone}
    if not alone:
        keep = minimise(parts, plan, poses, target)
        out["minimal_neighbours"] = None if keep is None else [{"index": i, "part_id": plan[i]["part_id"], "pose": poses[i]} for i in keep]
    print(json.dumps(out, indent=1, default=str))
