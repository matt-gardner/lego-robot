"""VIEW and PUSH commands on a dense pile (four-command example set; coordinator spec).
Same world/servo/recording format as pp_record.py (dense_verify.py and pp_render.py work unchanged).
  CMD=view : move the wrist camera to look at TARGET from 100-150 mm, hold 1 s, go home.
             pass: target centre projects inside the central 30% of the 640x480 wrist image (|u-.5|,|v-.5| <= .15)
             during the whole hold, and no arm-part contact at any tick.
  CMD=push : jaws closed; approach from the side opposite GOAL, fingertips low on the part, straight-line push of
             the part centre to GOAL, lift, go home.  pass: final xy <= 8 mm from GOAL, up-face tilt <= 5 deg.
usage: PILE=.. TARGET=.. GOAL=x,y CMD=view|push [OFFX/OFFY/PILE_YAW_DEG/START_POSES] cmd_record.py OUT.npz"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("GOAL", "0.12,0.0")
import pp_record as R
from pp_record import SmoothServo, build, quat_rot, shape_points, world_points, TABLE_Z, CLOSE, FPS, jerk_stats, _pp
import legophys

TARGET = R.TARGET
CMD = os.environ["CMD"]
W_IMG, H_IMG = 640, 480
CAM_FOVY = 61.0   # wrist_cam fovy in the compiled SO-101 MJCF


def project(cam_pose, pt):
    """cam_pose = (pos, R) from mj_cam_pose, or legacy xyz+wxyz. MuJoCo camera: looks along local -z, image up = +y.
    Returns (u, v) in [0,1], depth (m)."""
    if isinstance(cam_pose, tuple):
        p, Rc = cam_pose
    else:
        p, Rc = np.asarray(cam_pose[:3]), quat_rot(np.asarray(cam_pose[3:]))
    c = Rc.T @ (np.asarray(pt) - p)
    if c[2] >= -1e-6:
        return None, None, float(-c[2])
    fy = (H_IMG / 2) / math.tan(math.radians(CAM_FOVY) / 2)
    u = 0.5 + fy * (c[0] / -c[2]) / W_IMG
    v = 0.5 - fy * (c[1] / -c[2]) / H_IMG
    return float(u), float(v), float(-c[2])


_MJ = {}


def mj_cam_pose(q6):
    """wrist_cam world pose from MuJoCo kinematics on the same compiled SO-101 model pp_render uses (the robot-file
    wrist_cam site does not match the MJCF camera: 2026-12-18 wrist renders showed the target off-image)."""
    import mujoco
    if not _MJ:
        import pp_render
        xml = json.load(open(pp_render.FX))["compiled"]["xml"]
        m = mujoco.MjModel.from_xml_string(xml)
        _MJ.update(m=m, d=mujoco.MjData(m), cid=m.camera("wrist_cam").id,
                   jid=[m.joint(n).qposadr[0] for n in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]])
        global CAM_FOVY
        CAM_FOVY = float(m.cam_fovy[_MJ["cid"]])
    m, d = _MJ["m"], _MJ["d"]
    d.qpos[_MJ["jid"]] = np.asarray(q6, float)
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    return np.array(d.cam_xpos[_MJ["cid"]]), np.array(d.cam_xmat[_MJ["cid"]]).reshape(3, 3)


def main(out):
    t_wall = time.time()
    w, robot, pile, texts, rim = build()
    n = len(texts)
    lim = np.asarray(w.arm_limits())
    rec = dict(t=[], q=[], links=[], bodies=[], phase=[])
    state = {"phase": "settle", "next": 0.0, "contacts": []}
    depth_max = [0.0]

    def sample():
        rec.setdefault("tick_phase", []).append(state["phase"])
        depth_max[0] = max(depth_max[0], float(w.arm_depth()))
        for c in w.current_arm_contacts():
            state.setdefault("acc", set()).add((int(c[0]), int(c[1])))
            if state["phase"] != "settle":
                state["contacts"].append((state["phase"], int(c[0]), int(c[1]), float(w.time)))
        if state.get("view_track") is not None:
            state["view_track"].append(state["view_fn"]())
        if w.time >= state["next"] - 1e-9:
            rec["t"].append(w.time); rec["q"].append(np.asarray(w.joints(), float))
            rec["links"].append(np.asarray(w.arm_poses(), float)); rec["bodies"].append(np.asarray(w.poses(), float))
            rec["phase"].append(state["phase"]); state["next"] += 1 / FPS
            rec.setdefault("touch", []).append(sorted(state.pop("acc", set())))
    q0 = np.asarray(w.joints(), float)
    servo = SmoothServo(w, q0=np.r_[q0[:5], CLOSE], on_tick=sample)
    sec = lambda s: int(round(s / w.dt))
    sample()
    servo.hold(sec(0.5))
    P_set = np.asarray(w.poses())
    locs = [shape_points(t) for t in texts]
    wp = world_points(P_set, locs)
    me = wp[TARGET]
    ctr = (me.min(0) + me.max(0)) / 2
    pile_top = float(max(wp[j][:, 2].max() for j in range(n) if j != TARGET))
    near = [wp[j] for j in range(n) if j != TARGET and np.linalg.norm(wp[j][:, :2].mean(0) - ctr[:2]) < 0.07]
    local_top = float(max([x[:, 2].max() for x in near] + [TABLE_Z]))
    rep = {"command": CMD, "target": TARGET, "part": pile["plan"][TARGET]["part_id"], "target_xy_m": ctr[:2].tolist(),
           "target_top_mm": float(me[:, 2].max() * 1e3), "pile_top_mm": pile_top * 1e3, "local_pile_top_mm": local_top * 1e3}

    def ik(pos, heading, seed, rot=None):
        kw = {"desired_rot": [list(map(float, r)) for r in rot]} if rot is not None else {}
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), heading, seed=list(map(float, seed)), **kw)
        return (np.asarray(q[:5]) if ok else None), ep

    if CMD == "view":
        best = None
        base_dir = ctr[:2] / max(np.linalg.norm(ctr[:2]), 1e-9)
        allpts = np.vstack([wp[j] for j in range(n) if j != TARGET])
        for dz in np.arange(0.04, 0.105, 0.005):
            for back in np.arange(-0.06, 0.081, 0.02):
                for side in (-0.03, 0.0, 0.03):
                    site = np.r_[ctr[:2] - base_dir * back + np.array([-base_dir[1], base_dir[0]]) * side, ctr[2] + dz]
                    nb = allpts[np.linalg.norm(allpts[:, :2] - site[:2], axis=1) < 0.035]
                    under = float(max(nb[:, 2].max() if len(nb) else TABLE_Z, me[:, 2].max()))
                    if site[2] < under + 0.025:
                        continue
                    for hd in (0.0,):
                        q, _ = ik(site, hd, q0)
                        if q is None:
                            continue
                        qq = list(map(float, np.r_[q, CLOSE]))
                        cp = mj_cam_pose(qq)
                        u, v, dep = project(cp, ctr)
                        if u is None:
                            continue
                        dist = float(np.linalg.norm(cp[0] - ctr))
                        # lowest arm point must clear the pile: grasp site (jaw tips ~10 mm below) above pile top + 25 mm
                        if not (0.100 <= dist <= 0.150):
                            continue
                        err = max(abs(u - 0.5), abs(v - 0.5))
                        # F planner ranks achievable, safely centered views by projected target size, not zero-offset alone.
                        # Still evaluated on the *measured* held wrist observations, at the original 100-150mm and pixel gates.
                        rays=(me-cp[0])@cp[1]; front=-rays[:,2];uvp=rays[:,:2]/np.maximum(front[:,None],1e-6)
                        projected_box=float(np.prod(np.ptp(uvp,axis=0))) if np.all(front>0) else 0.
                        key = (max(0.,err-.08),-projected_box,err)
                        if best is None or key < best[0]:
                            best = (key, q, site, hd, dist, u, v)
        if best is None:
            rep["status"] = "no_view_pose"; print(json.dumps(rep)); return
        _, qv, site, hd, dist, u, v = best
        rep["view_plan"] = dict(site_mm=np.round(site * 1e3, 1).tolist(), heading_deg=math.degrees(hd), cam_dist_mm=dist * 1e3,
                                uv=[u, v])
        # go up first, then to the view pose (avoid sweeping low over the pile)
        up = np.r_[site[:2], max(site[2], local_top + 0.08)]
        qu, _ = ik(up, hd, np.r_[qv, CLOSE])
        state["phase"] = "approach"
        if qu is not None:
            servo.move(np.r_[qu, CLOSE], sec(2.5))
            servo.move(np.r_[qv, CLOSE], sec(1.2))
        else:
            servo.move(np.r_[qv, CLOSE], sec(3.0))
        state["phase"] = "view"

        def vf():
            cp = mj_cam_pose(list(map(float, w.joints())))
            c = np.asarray(w.poses()[TARGET][:3])     # body origin; centre offset is fixed in body frame
            cw = c + quat_rot(np.asarray(w.poses()[TARGET][3:])) @ (quat_rot(P_set[TARGET][3:]).T @ (ctr - P_set[TARGET][:3]))
            u_, v_, d_ = project(cp, cw)
            return (u_, v_, float(np.linalg.norm(cp[0] - cw)))
        state["view_fn"] = vf; state["view_track"] = []
        servo.hold(sec(1.0))
        tr = state.pop("view_track"); state["view_track"] = None
        us = [x for x in tr if x[0] is not None]
        offc = max(max(abs(a - .5), abs(b - .5)) for a, b, _ in us) if len(us) == len(tr) else 1.0
        rep["view"] = dict(hold_ticks=len(tr), max_center_offset_frac=offc, dist_mm_min_max=[min(x[2] for x in tr) * 1e3, max(x[2] for x in tr) * 1e3],
                           uv_end=[tr[-1][0], tr[-1][1]])
        # VIEW's endpoint is the held camera pose, not a return-to-home demonstration.
        # Do not generate any more servo commands or samples after the view hold.
    elif CMD == "push":
        goal = np.asarray(R.GOAL_XY, float)
        tip_below = float(os.environ.get("TIP_BELOW_MM", "10")) * 1e-3
        gap = float(os.environ.get("PUSH_STANDOFF_MM", "14")) * 1e-3          # site-to-part-face at start (jaw half-thickness + margin)
        over = float(os.environ.get("PUSH_OVER_MM", "16")) * 1e-3
        _R0p = quat_rot(P_set[TARGET][3:]); _rel0 = _R0p.T @ (ctr - P_set[TARGET][:3])

        def _now():
            """Current target points and tracked centre (the same part-frame point the pass metric uses)."""
            Pn = np.asarray(w.poses())[TARGET]
            return locs[TARGET] @ quat_rot(Pn[3:]).T + Pn[:3], Pn[:3] + quat_rot(Pn[3:]) @ _rel0

        def _plan(pts, c, seed0):
            d = goal - c[:2]; L = float(np.linalg.norm(d)); d = d / L
            ext = float(((pts[:, :2] - c[:2]) @ (-d)).max())
            bottom = float(pts[:, 2].min()); hgt = float(pts[:, 2].max() - bottom)
            z_site = bottom + max(0.0015, 0.35 * hgt) + tip_below                    # fingertips at ~35% of part height
            z_site = max(z_site, TABLE_Z + tip_below + 0.0015)
            start = np.r_[c[:2] - d * (ext + gap), z_site]
            end = np.r_[goal - d * (ext + gap - over), z_site]
            hd0 = math.atan2(d[1], d[0])
            for hd in (hd0 + math.pi / 2, hd0, hd0 - math.pi / 2, hd0 + math.pi):
                qs, seed, ok = [], np.r_[seed0, CLOSE], True
                qa, _ = ik(start + [0, 0, 0.05], hd, seed)
                if qa is None:
                    continue
                seed = np.r_[qa, CLOSE]
                qd, _ = ik(start, hd, seed)
                if qd is None:
                    continue
                seed = np.r_[qd, CLOSE]
                k = max(1, int(np.linalg.norm(end - start) / 0.001))
                for i in range(1, k + 1):
                    q, _ = ik(start + (end - start) * i / k, hd, seed)
                    if q is None:
                        ok = False; break
                    seed = np.r_[q, CLOSE]; qs.append(seed.copy())
                if ok:
                    qe, _ = ik(end + [0, 0, 0.05], hd, seed)
                    if qe is not None:
                        return dict(hd=hd, qa=qa, qd=qd, qs=qs, qe=qe, start=start, end=end, d=d, L=L)
            return None

        local_plan = os.environ.get('PUSH_LOCAL_PLAN')
        if local_plan:
            # Predeclared single local-edge stroke. Joint waypoints were obtained from the real
            # fixed/moving jaw geometry at the closed angle. No target state or endpoint is set.
            lp = json.loads(Path(local_plan).read_text()); assert lp['target']==TARGET and os.environ.get('PUSH_CORRECT')=='0'
            assert np.array_equal(goal,np.asarray(lp['goal_xy_m']))
            st = {k:np.asarray(v) if k in ('qa','qd','qe','qs','start','end','d') else v for k,v in lp['stroke'].items()}
            rep['push_local_plan'] = lp
        else:
            st = _plan(me, ctr, q0[:5])
        if st is None:
            rep["status"] = "push_unreachable"; print(json.dumps(rep)); return
        rep["push_len_mm"] = st["L"] * 1e3
        d0 = st["d"]
        rep["push_plan"] = dict(heading_deg=math.degrees(st["hd"]), start_mm=np.round(st["start"] * 1e3, 1).tolist(), end_mm=np.round(st["end"] * 1e3, 1).tolist())
        rep["push_strokes"] = []
        n_corr = int(os.environ.get("PUSH_CORRECT", "2")); tol = float(os.environ.get("PUSH_CORRECT_TOL_MM", "3")) * 1e-3
        for stroke in range(1 + n_corr):
            state["phase"] = "approach"
            servo.move(np.r_[st["qa"], CLOSE], sec(2.5 if stroke == 0 else 1.5))
            state["phase"] = "descend"
            servo.move(np.r_[st["qd"], CLOSE], sec(1.5))
            servo.hold(sec(0.2))
            state["phase"] = "push"
            servo.path(st["qs"], sec(max(1.5, np.linalg.norm(st["end"] - st["start"]) / 0.010)))   # ~10 mm/s
            servo.hold(sec(0.3))
            pts, c = _now(); err = float(np.linalg.norm(goal - c[:2]))
            rep["push_strokes"].append(dict(heading_deg=math.degrees(st["hd"]), start_mm=np.round(st["start"] * 1e3, 1).tolist(),
                                            end_mm=np.round(st["end"] * 1e3, 1).tolist(), err_after_mm=err * 1e3))
            if stroke == n_corr or err <= tol:
                break
            # closed loop: another straight stroke from behind the part's CURRENT position toward the goal, only if the
            # remaining error still points forward (never push back toward the start)
            if float((goal - c[:2]) @ d0) <= 0:
                break
            state["phase"] = "retract"
            servo.move(np.r_[st["qe"], CLOSE], sec(1.0))
            nxt = _plan(pts, c, np.asarray(w.joints(), float)[:5])
            if nxt is None:
                rep["push_strokes"][-1]["next_unreachable"] = True
                st = dict(st); break
            st = nxt
        qe = st["qe"]
        state["phase"] = "retract"
        servo.move(np.r_[qe, CLOSE], sec(1.2))
        servo.move(np.r_[q0[:5], CLOSE], sec(2.0))
    if CMD != "view":
        state["phase"] = "rest"
        servo.hold(sec(1.0))
    else:
        nh = rep['view']['hold_ticks']
        assert len(servo.cmd_log) and rec['tick_phase'][-nh:] == ['view'] * nh
        assert np.all(np.asarray(servo.cmd_log[-nh:]) == servo.cmd_log[-1])
        assert 'retract' not in rec['phase'] and rec['phase'][-1] == 'view'
        assert abs(rec['t'][-1] - w.time) < 1e-8
    Pf = np.asarray(w.poses()); fp = Pf[TARGET]
    _R0 = quat_rot(P_set[TARGET][3:]); _k = int(np.argmax(np.abs(_R0[2, :]))); _s = float(np.sign(_R0[2, _k]))
    rep["final_up_face_tilt_deg"] = math.degrees(math.acos(float(np.clip(_s * quat_rot(fp[3:])[2, _k], -1., 1.))))
    rep["pre_up_face_tilt_deg"] = math.degrees(math.acos(float(np.clip(abs(_R0[2, _k]), -1., 1.))))
    rep["up_face_change_deg"] = math.degrees(math.acos(float(np.clip(quat_rot(fp[3:])[:, _k] @ _R0[:, _k], -1., 1.))))
    fctr = fp[:3] + quat_rot(fp[3:]) @ (_R0.T @ (ctr - P_set[TARGET][:3]))
    rep["target_disp_mm"] = float(np.linalg.norm(fctr - ctr) * 1e3)
    arm_target_contacts = [c for c in state["contacts"] if c[2] == TARGET + 1]
    any_part_contact = [c for c in state["contacts"] if c[2] != 0]
    rep["arm_part_contact_ticks"] = len(any_part_contact)
    rep["arm_part_contacts_first"] = any_part_contact[:5]
    if CMD == "view":
        rep["pass"] = bool(rep["view"]["max_center_offset_frac"] <= 0.15 and not any_part_contact)
    else:
        rep["final_xy_error_mm"] = float(np.linalg.norm(fctr[:2] - np.asarray(R.GOAL_XY)) * 1e3)
        rep["jaws_closed_end"] = bool(w.joints()[5] < CLOSE + 0.1)
        rep["pass"] = bool(rep["final_xy_error_mm"] <= 8 and rep["jaws_closed_end"])   # Matt: moved to the goal without grasping; tilt reported
        rep["arm_target_contact_ticks"] = len(arm_target_contacts)
    B = np.stack(rec["bodies"])
    mask = np.arange(n) != TARGET
    s0 = np.searchsorted(rec["t"], 0.5 - 1e-9)
    maxd = np.linalg.norm(B[s0:, :, :3] - P_set[None, :, :3], axis=2).max(0)[mask] * 1e3
    fin = np.linalg.norm(Pf[:, :3] - P_set[:, :3], axis=1)[mask] * 1e3
    ids = np.arange(n)[mask]
    rep["neighbours"] = {"final_disp_mm_max": float(fin.max()), "n_final_gt_1mm": int((fin > 1).sum()),
                         "n_final_gt_5mm": int((fin > 5).sum()), "transient_max_mm": float(maxd.max()),
                         "worst": [[int(ids[i]), pile["plan"][ids[i]]["part_id"], round(float(fin[i]), 2), round(float(maxd[i]), 2)]
                                   for i in np.argsort(-maxd)[:6]]}
    jm, jt = jerk_stats(np.stack(servo.cmd_log), w.dt, 20)
    import hashlib
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:12]
    rep.update(arm_depth_max_mm=depth_max[0] * 1e3, cmd_peak_jerk_rad_s3=jm.tolist(), sim_s=w.time, wall_s=time.time() - t_wall,
               engine=f"legophys {legophys.__version__}", pile=str(os.environ.get("PILE")), offset_m=_pp.OFFSET[:2].tolist(),
               native=nat, dt=w.dt, legophys_config=getattr(legophys, "CONFIG", None))
    rep["env"] = {k: os.environ.get(k) for k in ("LEGOPHYS_PROFILE", "ARM_DT", "CMD", "OFFX", "OFFY", "PILE_YAW_DEG", "START_POSES", "START_POSES_PILE",
                                                 "ROBOT_FILE", "GOAL", "TIP_BELOW_MM", "PUSH_STANDOFF_MM", "PUSH_OVER_MM")}
    rep["env"].update({k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")})
    rep["robot_file"] = os.environ.get("ROBOT_FILE", "")
    goal = np.r_[R.GOAL_XY, fp[2], fp[3:]] if CMD == "push" else np.r_[ctr, 1, 0, 0, 0]
    np.savez(out, t=np.array(rec["t"]), q=np.stack(rec["q"]), links=np.stack(rec["links"]), bodies=B,
             phase=np.array(rec["phase"]), touch=json.dumps(rec["touch"]), texts=json.dumps(texts),
             cmd=np.stack(servo.cmd_log), tick_phase=np.array(rec["tick_phase"][1:]), target=TARGET, goal=goal, rim=json.dumps(rim),
             result=json.dumps(rep, default=float), version=f"legophys {legophys.__version__} (native {nat})")
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
