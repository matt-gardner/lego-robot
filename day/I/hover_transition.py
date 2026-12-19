"""Ordinary PLACE recovery: move the *held body* to a level hover at the frozen XY.
FK planning only until a full, bounded joint bridge from the measured carry pose is found.
"""
import numpy as np
from place_feedback import PlaceAbort


def bridge_plan(ik, q, body, goal, points, table, others):
    q = np.asarray(q, float); body = np.asarray(body, float)
    pose = lambda joints: np.asarray(ik.robot.site_pose(ik.w, 'grasp', joints.tolist()), float)
    site = pose(q); rs = ik.rot(site[3:]); rb = ik.rot(body[3:])
    off = rs.T @ (body[:3] - site[:3]); relative = rs.T @ rb
    axis, sign = ik.face
    ik.local = relative[:, axis] * sign
    bounds = [(np.min(p, axis=0), np.max(p, axis=0)) for p in others]
    trials = []
    for dz in (0., -.004, .004, -.008, -.016, -.024, -.032):
        dst = np.r_[goal, body[2] + dz]
        dest, err = ik.solve(dst, np.array([0., 0., 1.]), q, off)
        row = dict(height_change_mm=dz*1000, ik_error_mm=err*1000); trials.append(row)
        if dest is None:
            row['reject'] = 'endpoint_ik'; continue
        delta = dest-q[:5]; swing = np.max(np.abs(delta))
        if swing > np.deg2rad(75):
            row['reject'] = 'joint_excursion'; continue
        # A joint segment need not keep the grasp SITE fixed while rotating. Bound the
        # swept BRICK instead; reject low, distant or obstacle-intersecting paths.
        for t in np.linspace(0, 1, max(2, int(np.ceil(swing/np.deg2rad(1)))+1)):
            site_t = pose(np.r_[q[:5]+delta*t, q[5]]); rot = ik.rot(site_t[3:]); ctr = site_t[:3]+rot@off
            verts = points @ (rot@relative).T + ctr
            lo, hi = verts.min(axis=0), verts.max(axis=0)
            if lo[2] < table+.012 or np.linalg.norm(ctr[:2]-goal) > max(.012, np.linalg.norm(body[:2]-goal)+.005):
                row['reject'] = 'hover_corridor'; break
            if any(np.all(hi+.001 >= a) and np.all(lo-.001 <= b) for a,b in bounds):
                row['reject'] = 'neighbor_bounds'; break
        else:
            row.update(target_xyz_m=dst.tolist(), target_q_rad=dest.tolist(), peak_joint_change_deg=float(np.rad2deg(swing)))
            return dest, trials
    return None, trials


def recover(ik, servo, close, report, goal, locs, table):
    w = ik.w; q = np.asarray(w.joints()); bodies = np.asarray(w.poses()); body = bodies[ik.target]
    others = [p @ ik.rot(b[3:]).T+b[:3] for i,(p,b) in enumerate(zip(locs,bodies)) if i != ik.target]
    dest, trials = bridge_plan(ik,q,body,goal,locs[ik.target],table,others)
    rec = dict(method='measured_body_hover_bridge.v1', q_start_rad=q.tolist(), body_start=body.tolist(), trials=trials)
    report['hover_transition'] = rec
    if dest is None: raise PlaceAbort('no_clear_measured_hover_bridge')
    duration = max(.6, np.max(abs(dest-servo.cmd[:5]))/.25)
    samples = rec['tracking'] = []; tick = 0
    def observe(world):
        nonlocal tick
        tick += 1
        if tick != 1 and tick % 10: return False
        b = np.asarray(world.poses()[ik.target]); gap = (locs[ik.target] @ ik.rot(b[3:]).T)[:,2].min()+b[2]-table
        samples.append(dict(t=float(world.time), q_rad=np.asarray(world.joints()).tolist(), cmd_rad=servo.cmd.tolist(),
                            body=b.tolist(), xy_mm=float(np.linalg.norm(b[:2]-goal)*1000), gap_mm=float(gap*1000), face_deg=ik.measured()))
        return gap < .010 or np.linalg.norm(b[:2]-goal) > max(.014,np.linalg.norm(body[:2]-goal)+.007)
    if servo.move(np.r_[dest,close],round(duration/w.dt),stop=observe) is not None:
        raise PlaceAbort('hover_bridge_left_clear_corridor')
    servo.hold(round(.2/w.dt))
    after = np.asarray(w.poses()[ik.target]); angle = ik.measured()
    rec.update(measured_end=after.tolist(), q_end_rad=np.asarray(w.joints()).tolist(), face_deg=angle,
               xy_error_mm=float(np.linalg.norm(after[:2]-goal)*1000), duration_s=duration)
    if angle>5.: raise PlaceAbort('hover_bridge_face_not_level')
    if rec['xy_error_mm']>6: raise PlaceAbort('hover_bridge_xy_miss')
    ik.set_from_grip()
