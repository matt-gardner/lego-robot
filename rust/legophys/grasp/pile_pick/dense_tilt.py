"""Part-frame grasp for one uncovered dense-pile part (tilted or not), with the pile placed so the 5-DOF arm can
reach the part's own frame.

SO-101 is 5-DOF: the approach axis can only tilt in the vertical plane through the arm base (the arm plane). A top
part resting tilted by theta about some horizontal axis is gripped in its own frame (approach along its up axis u,
jaws closing along one of its other body axes) only if u's horizontal component lies in the arm plane. The pile is a
scene object we place on the table, so we translate it (pile + rim, rigid, no pose change) until the target sits at
radius r on the line through the base along +-u_xy. Then pick_plan.plan_tilted's geometry (covered along u, width,
jaw bands in the plane normal to u, IK with desired rotation, full-arm swept clearance) decides.

usage: PILE=... TARGET=i python dense_tilt.py   -> prints candidate OFFX/OFFY/TILT_JSON lines (best first)"""
import json, math, os, sys, itertools
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def offsets(P, texts, T, radii=(0.17, 0.20, 0.23)):
    from pile_pick import shape_points, world_points, quat_rot
    wp = world_points(P, [shape_points(t) for t in texts])
    p = wp[T][:, :2].mean(0)
    R = quat_rot(P[T][3:]); k = int(np.argmax(np.abs(R[2, :]))); u = R[:, k] * np.sign(R[2, k])
    tilt = math.degrees(math.acos(min(1.0, u[2])))
    if np.linalg.norm(u[:2]) < 1e-3:
        cen = np.vstack(wp)[:, :2].mean(0); d = (p - cen) / np.linalg.norm(p - cen); dirs = [-d]
    else:
        d = u[:2] / np.linalg.norm(u[:2]); dirs = [d, -d]
    return tilt, [(r, s, r * dd - p) for r, (s, dd) in itertools.product(radii, enumerate(dirs))]


def plan_one(T, off, opened_frac=0.3):
    import pile_pick, pick_plan
    pile_pick.OFFSET[:] = [off[0], off[1], 0.0]
    w, robot, pj, texts, rim = pile_pick.build()
    pile_pick.control(w, w.joints()); w.step(round(0.5 / w.dt))
    doc = json.loads(pile_pick.ROBOT.read_text())
    lim = np.asarray(w.arm_limits()); op = lim[5, 0] + opened_frac * (lim[5, 1] - lim[5, 0])
    P = np.asarray(w.poses())
    R = pile_pick.quat_rot(P[T][3:])
    flat = float(np.abs(R[2, :]).max()) >= pick_plan.FLAT_VERTICAL
    if flat:
        out, cnt = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999, only=[T])
    else:
        out, cnt = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op, only=[T])
    return [o for o in out if o["target"] == T], cnt


if __name__ == "__main__":
    import pile_pick
    T = int(os.environ["TARGET"])
    d = Path(os.environ["PILE"]); pj = json.loads((d / "pile.json").read_text())
    texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    tilt, offs = offsets(np.asarray(pj["final_poses_xyzwxyz"], float), texts, T)
    print("target", T, pj["plan"][T]["part_id"], "tilt", round(tilt, 1), flush=True)
    for r, s, off in offs:
        out, cnt = plan_one(T, off)
        print(json.dumps(dict(r=r, side=s, OFFX=round(float(off[0]), 5), OFFY=round(float(off[1]), 5), ok=bool(out), counts=cnt,
                              cand=out[0] if out else None)), flush=True)
        if out:
            break
