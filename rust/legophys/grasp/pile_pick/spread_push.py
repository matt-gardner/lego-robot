"""Spread push for pile picking: the closed gripper sweeps a straight chord across the pile at low height, following
A's push_pile.py conventions (grasp site at HEIGHT above the table + 2.4 mm, heading radial + 90 deg, IK waypoints
every 5 mm, constant speed, approach from 60 mm above the chord start, retract upward).
Chords are tangential (perpendicular to the base->pile radial) at offsets OFFSETS * R from the pile centre, with
R = pile radius; they start and end CLEAR mm outside the pile. The approach (home -> above start -> start) is
checked with pick_plan's swept-volume test, so the only intended contacts are during the sweep itself.

push(w, robot, robot_doc, texts, k) -> report dict (status, contacts, max part speed, parts off table)
"""
import math
import numpy as np
import pile_pick
from pile_pick import shape_points, world_points, TABLE_Z
import pick_plan

HEIGHT = 0.008
SPEED = 0.05
CLEAR = 0.03
STROKE = 0.12
OFFSETS = (0.4, -0.4, 0.0)
DIRS = (1, -1, 1)


def _waypoints(w, robot, start, end, heading, seed):
    """IK every 5 mm; keeps the longest contiguous reachable run (so a chord longer than the arm's reach is
    shortened to its reachable part). Returns (path, start, end) or None if under 40 mm remain."""
    n = max(1, int(np.linalg.norm(end - start) / 0.005))
    pts = [start + (end - start) * k / n for k in range(n + 1)]
    qs = []
    for p in pts:
        q, err, _, ok = robot.ik(w, "grasp", p.tolist(), heading, seed=list(map(float, seed)))
        qs.append(np.r_[q[:5], seed[5]] if ok else None)
        if ok:
            seed = qs[-1]
    best, cur = (0, -1), None
    for i, q in enumerate(qs + [None]):
        if q is not None and cur is None:
            cur = i
        if q is None and cur is not None:
            if i - cur > best[1] - best[0] + 1:
                best = (cur, i - 1)
            cur = None
    if best[1] - best[0] < 8:
        return None
    return qs[best[0]:best[1] + 1], pts[best[0]], pts[best[1]]


def push(w, robot, robot_doc, texts, k, on_tick=None):
    P = np.asarray(w.poses()); n = len(texts)
    wp = np.vstack(world_points(P[:n], [shape_points(t) for t in texts]))
    on = wp[(wp[:, 2] > TABLE_Z - 0.002)]
    c = np.r_[on[:, :2].mean(0), 0.0]
    R = float(np.percentile(np.linalg.norm(on[:, :2] - c[:2], axis=1), 95))
    radial = math.atan2(c[1], c[0]); rhat = np.array([math.cos(radial), math.sin(radial), 0.]); that = np.array([-rhat[1], rhat[0], 0.])
    off, d = OFFSETS[k % len(OFFSETS)], DIRS[k % len(DIRS)]
    rc = float(np.hypot(c[0], c[1]))
    off = float(np.clip(off, (0.15 - rc) / R, (0.28 - rc) / R))       # keep the chord inside the reach band
    mid = c + rhat * off * R
    start, end = mid - d * that * (R + CLEAR), mid + d * that * (R + CLEAR)
    if np.linalg.norm(end - start) > STROKE:
        end = start + (end - start) / np.linalg.norm(end - start) * STROKE
    start[2] = end[2] = TABLE_Z + HEIGHT + 0.0024
    heading = radial + math.pi / 2
    closed = float(w.arm_limits()[5][0]); q0 = np.asarray(w.joints(), float)
    wp_ = _waypoints(w, robot, start, end, heading, np.r_[q0[:5], closed])
    rep = dict(push=k, offset=off, dir=d, R_mm=R * 1e3)
    if wp_ is None:
        rep["status"] = "ik_unreachable"; return rep
    path, start, end = wp_
    rep.update(start=start.tolist(), end=end.tolist(), chord_mm=float(np.linalg.norm(end - start) * 1e3))
    above = None
    for hz in (0.06, 0.045, 0.03, 0.02):
        for sd in (path[0], np.r_[q0[:5], closed]):
            above = robot.ik(w, "grasp", (start + [0, 0, hz]).tolist(), heading, seed=list(map(float, sd)))
            if above[3]:
                break
        if above[3]:
            break
    if not above[3]:
        rep["status"] = "ik_unreachable_above"; return rep
    qa = np.r_[np.asarray(above[0][:5]), closed]
    vols = pick_plan.ArmVolumes(robot_doc)
    appr = pick_plan._segment(np.r_[q0[:5], closed], qa, 16) + pick_plan._segment(qa, path[0], 16)
    ok, link = pick_plan.swept_clear(w, vols, appr, wp)
    if not ok:
        rep["status"] = f"approach_blocked_link{link}"; return rep
    vmax = 0.0; touched = set(); peak = {}

    def drive(q_from, q_to, ticks):
        nonlocal vmax
        for i in range(1, ticks + 1):
            s = i / ticks; s = s * s * s * (10 - 15 * s + 6 * s * s)           # minimum jerk
            pile_pick.control(w, q_from + (q_to - q_from) * s)
            if on_tick: on_tick(w, True)
            w.step(1)
            if on_tick: on_tick(w, False)
            V = np.asarray(w.velocities())[:n, :3]; sp = np.linalg.norm(V, axis=1)
            if sp.max() > vmax:
                vmax = float(sp.max()); peak.update(body=int(sp.argmax()), t=float(w.time), arm=[(int(a), int(b) - 1) for a, b, *_ in w.current_arm_contacts()][:6],
                                                    z_mm=float(np.asarray(w.poses())[int(sp.argmax()), 2] * 1e3))
            for cc in w.current_arm_contacts():
                touched.add(int(cc[1]) - 1)
    sec = lambda s: max(1, int(round(s / w.dt)))
    q_now = np.r_[q0[:5], closed]
    drive(q_now, qa, sec(1.5)); drive(qa, path[0], sec(1.0))
    seg = sec(0.005 / SPEED)
    for a, b in zip(path[:-1], path[1:]):
        drive(a, b, seg)
    up = robot.ik(w, "grasp", (end + [0, 0, .06]).tolist(), heading, seed=list(map(float, path[-1])))
    q_up = np.r_[np.asarray(up[0][:5]), closed] if up[3] else path[-1]
    drive(path[-1], q_up, sec(1.0)); drive(q_up, np.r_[q0[:5], closed], sec(1.5))
    for _ in range(sec(1.0)):
        if on_tick: on_tick(w, True)
        w.step(1)
        if on_tick: on_tick(w, False)
    P2 = np.asarray(w.poses())[:n]
    disp = np.linalg.norm(P2[:, :3] - P[:n, :3], axis=1)
    off_table = [int(i) for i in range(n) if P2[i, 2] < TABLE_Z - 0.005 or not np.isfinite(P2[i]).all()]
    rep.update(status="ok", touched=len(touched), moved_gt1mm=int((disp > 1e-3).sum()), max_disp_mm=float(disp.max() * 1e3),
               max_part_speed_mm_s=vmax * 1e3, peak=peak, off_table=off_table)
    return rep
