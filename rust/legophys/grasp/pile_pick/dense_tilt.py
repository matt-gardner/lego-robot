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


def arm_plane_dir(w, robot, pos):
    """Horizontal direction of the arm's reachable tilt plane at grasp-site position pos (d approach / d wrist flex)."""
    q0 = np.asarray(w.joints(), float)
    qv, _, _, ok = robot.ik(w, "grasp", list(map(float, pos)), 0.0, seed=list(map(float, q0)))
    from pile_pick import quat_rot
    Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:])); qd = list(map(float, qv)); qd[3] += 1e-3
    dz = quat_rot(np.asarray(robot.site_pose(w, "grasp", qd)[3:]))[:, 2] - Rv[:, 2]
    return dz[:2] / np.linalg.norm(dz[:2])


def place_on_plane(d, r, z=0.03):
    """Target xy on the base side such that the arm plane there is parallel to d (iterate rotations about the pan axis)."""
    w, robot = _robot()
    B = np.asarray(w.arm_fk(list(w.joints()))[0][:2])
    # The 5-DOF arm reaches tilted approaches only when the part's up axis leans TOWARD the base (top face facing the
    # arm, up to ~60 deg at r >= 0.2 m); leaning away only to ~10-20 deg. So put the target at B - r*d (d = u_xy).
    ang = math.atan2(-d[1], -d[0])
    if math.cos(ang) < 0.2:
        return None                         # would need the target behind the base (pile rotation, not translation)
    for _ in range(6):
        x = B + r * np.array([math.cos(ang), math.sin(ang)])
        t = arm_plane_dir(w, robot, np.r_[x, z])
        err = math.atan2(d[1], d[0]) - math.atan2(t[1], t[0])
        err = (err + math.pi / 2) % math.pi - math.pi / 2     # the plane direction is defined up to sign
        ang += err
    return x


def _place_P(P, yaw, off):
    """Pile-frame poses -> world under pile_pick's rigid placement (yaw about z, then translate)."""
    import pile_pick
    pile_pick.YAW[0] = yaw; pile_pick.OFFSET[:] = [off[0], off[1], 0.0]
    Q = P.copy()
    for k in range(len(P)):
        x, q = pile_pick.place(P[k][:3], P[k][3:]); Q[k, :3] = x; Q[k, 3:] = q
    return Q


def offsets(P, texts, T, radii=(0.20, 0.17, 0.23), azimuths=(0.0, 25.0, -25.0)):
    """Rigid placements (yaw, offset) putting target T at radius r, azimuth az from the pan axis, with its up axis
    leaning toward the base inside the arm plane (flat parts: pile centre beyond the target)."""
    from pile_pick import shape_points, world_points, quat_rot
    wp = world_points(P, [shape_points(t) for t in texts])
    p = wp[T][:, :2].mean(0)
    R = quat_rot(P[T][3:]); k = int(np.argmax(np.abs(R[2, :]))); u = R[:, k] * np.sign(R[2, k])
    tilt = math.degrees(math.acos(min(1.0, u[2])))
    if tilt < 3.0:
        cen = np.vstack(wp)[:, :2].mean(0); d = (p - cen) / np.linalg.norm(p - cen)
    else:
        d = u[:2] / np.linalg.norm(u[:2])
    out = []
    for r, az in itertools.product(radii, azimuths):
        e = np.array([math.cos(math.radians(az)), math.sin(math.radians(az))])
        x = place_on_plane(-e, r)              # target position whose arm plane is along e (target on the base side)
        if x is None:
            continue
        ex = (x - BASE_XY) / np.linalg.norm(x - BASE_XY)
        t_dir = arm_plane_dir(*_robot(), np.r_[x, 0.03]); t_dir = t_dir if t_dir @ ex > 0 else -t_dir
        yaw = math.atan2(-t_dir[1], -t_dir[0]) - math.atan2(d[1], d[0])     # rotate d onto -t_dir (lean toward base)
        c, s_ = math.cos(yaw), math.sin(yaw)
        pr = np.array([c * p[0] - s_ * p[1], s_ * p[0] + c * p[1]])
        out.append((r, az, yaw, x - pr))
    return tilt, out


_RB = []
BASE_XY = np.array([0.0388, 0.0])


def _robot():
    if not _RB:
        import legophys.robot_file as rf
        _RB.extend(rf.load(os.environ["ROBOT_FILE"]))
    return _RB


def plan_one(T, yaw, off, opened_frac=0.3, geometry_cache=None):
    """Geometry-only planning: robot-only world (IK/FK) + pile.json final poses under the placement (no dynamics)."""
    import pile_pick, pick_plan
    w, robot = _robot()
    d = Path(os.environ["PILE"]); pj = json.loads((d / "pile.json").read_text())
    texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    doc = json.loads(pile_pick.ROBOT.read_text())
    lim = np.asarray(w.arm_limits()); op = lim[5, 0] + opened_frac * (lim[5, 1] - lim[5, 0])
    P0 = np.load(os.environ["START_POSES_PILE"]) if os.environ.get("START_POSES_PILE") else np.asarray(pj["final_poses_xyzwxyz"], float)
    P = _place_P(P0, yaw, off)
    pick_plan.WHY.clear()
    R = pile_pick.quat_rot(P[T][3:])
    flat = float(np.abs(R[2, :]).max()) >= pick_plan.FLAT_VERTICAL
    if flat:
        out, cnt = pick_plan.plan_targets(w, robot, doc, P, texts, pj["plan"], op, max_n=999, only=[T], geometry_cache=geometry_cache)
        if not [o for o in out if o["target"] == T]:
            pick_plan.ALLOW_FLAT[0] = True          # wide flat parts: tilted planner with the local-section width rule
            try:
                out, cnt2 = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op, only=[T], geometry_cache=geometry_cache)
            finally:
                pick_plan.ALLOW_FLAT[0] = False
            cnt = dict(cnt, **{"tilted_" + k: v for k, v in cnt2.items()})
    else:
        out, cnt = pick_plan.plan_tilted(w, robot, doc, P, texts, pj["plan"], op, only=[T], geometry_cache=geometry_cache)
    return [o for o in out if o["target"] == T], dict(cnt, why=list(pick_plan.WHY))


if __name__ == "__main__":
    T = int(os.environ["TARGET"])
    d = Path(os.environ["PILE"]); pj = json.loads((d / "pile.json").read_text())
    texts = [(d.parent / "pieces" / f"{r['part_id']}.json").read_text() for r in pj["plan"]]
    tilt, offs = offsets(np.asarray(pj["final_poses_xyzwxyz"], float), texts, T)
    print("target", T, pj["plan"][T]["part_id"], "tilt", round(tilt, 1), flush=True)
    for r, az, yaw, off in offs:
        out, cnt = plan_one(T, yaw, off)
        print(json.dumps(dict(r=r, az=az, PILE_YAW_DEG=round(math.degrees(yaw), 4), OFFX=round(float(off[0]), 5), OFFY=round(float(off[1]), 5),
                              ok=bool(out), counts=cnt, cand=out[0] if out else None)), flush=True)
        if out:
            break
