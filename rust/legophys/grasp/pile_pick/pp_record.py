"""Record an SO-101 pick-and-place from an accepted v13-rim pile on the installed legophys (native dynamics only).
Arm motion: A's SmoothServo (helper/physics-a/push-interp @8753afc grasp/smooth_servo.py): every phase is a minimum-jerk
(quintic) joint-space move with zero velocity/acceleration at its ends. Grasp geometry follows grasp/grasp_stress.py
(jaw heading perpendicular to the brick yaw, grasp site 2.4 mm above the brick top, 1 mm jaw clearance).
usage: PILE=<pile dir> TARGET=<body index> GOAL=x,y python pp_record.py OUT.npz"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import legophys
from pile_pick import build, quat_rot, shape_points, world_points, exposure, TABLE_Z, ROBOT
import pile_pick as _pp
from smooth_servo import SmoothServo as _SmoothServo


class SmoothServo(_SmoothServo):
    """A's SmoothServo with gravity feed-forward on the commanded goal (pile_pick.ff; cmd_log keeps q*)."""
    def _tick(self):
        self.w.control(_pp.ff(self.w, self.cmd))
        if hasattr(self, 'native_step_wall_s'):
            wall0 = time.perf_counter(); self.w.step(1); self.native_step_wall_s += time.perf_counter() - wall0
        else:
            self.w.step(1)
        self.cmd_log.append(self.cmd.copy())
        if self.on_tick:
            self.on_tick()


from smooth_servo import jerk_stats

TARGET = int(os.environ["TARGET"])
GOAL_XY = np.array([float(v) for v in os.environ["GOAL"].split(",")])
CLOSE = -0.17453
FPS = 30
DIAG_JAW = os.environ.get("DIAG_JAW") == "1"


_CO_REF = None


def _co_off(goal_xy, off):
    """Held site-brick offset at the goal when the gripper co-rotates with the pan (TRANSPORT_COROTATE)."""
    if _CO_REF is None:
        return np.asarray(off, float)
    o = np.asarray(off, float)
    for _ in range(3):
        p_ = np.asarray(goal_xy) + o
        a = math.atan2(p_[1], p_[0]) - _CO_REF
        o = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.asarray(off, float)
    return o


def _transport_pts(site0, dst):
    """Transport waypoints every 5 mm at constant height. If the start is beyond TRANSPORT_RIN (default 0.21 m) from
    the base axis, first pull radially in to that radius (the reachable band is narrow at the outer edge; sparse s41:
    straight lines from r=0.24 left reach)."""
    rin = float(os.environ.get("TRANSPORT_RIN", "0.21"))
    pts = [np.asarray(site0, float)]
    r0 = float(np.linalg.norm(site0[:2]))
    if r0 > rin and np.linalg.norm(dst[:2]) < r0:
        pts.append(np.r_[np.asarray(site0[:2]) * (rin / r0), site0[2]])
    pts.append(np.asarray(dst, float))
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(1, int(np.linalg.norm(b[:2] - a[:2]) / 0.005))
        out += [a + (b - a) * i / k for i in range(1, k + 1)]
    return out


def place_path(ik, site0, off, goal_xy, z_place, heading, seed):
    """Joint path for transport (site0 -> goal+off at site0 height, 5 mm steps) and place descent (to z_place, 2 mm
    steps). Returns (transport qs, descent qs, failures); a failure is recorded, never skipped silently."""
    dst = np.r_[np.asarray(goal_xy) + _co_off(goal_xy, off), site0[2]]
    tp = _transport_pts(site0, dst)
    k = len(tp)
    qt, qd, fails = [], [], []
    for i, pos in enumerate(tp, 1):
        q, ep = ik(pos, heading, seed)
        if q is None:
            fails.append(dict(phase="transport", step=i, of=k, pos_mm=np.round(pos * 1e3, 2).tolist(), err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            return qt, qd, fails
        seed = np.r_[q, CLOSE]; qt.append(seed.copy())
    drop = max(0.0, float(dst[2] - z_place)); m = max(1, int(drop / 0.002))
    for i in range(1, m + 1):
        pos = dst - [0, 0, drop * i / m]
        q, ep = ik(pos, heading, seed)
        if q is None:
            fails.append(dict(phase="place", step=i, of=m, pos_mm=np.round(pos * 1e3, 2).tolist(), err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            return qt, qd, fails
        seed = np.r_[q, CLOSE]; qd.append(seed.copy())
    return qt, qd, fails


def reachable_goal(ik, site0, off, z_place, heading, seed, P, texts, rep, key):
    """Keep GOAL_XY if the whole transport+place path is reachable, else move it to the nearest reachable clear grid
    goal (pick_plan.goal_candidates). Records rep[key] = {fails, adjusted_from/to}. Returns the reachable goal or None."""
    global GOAL_XY
    import pick_plan
    qt, qd, fails = place_path(ik, site0, off, GOAL_XY, z_place, heading, seed)
    rec = dict(goal_mm=np.round(GOAL_XY * 1e3, 1).tolist(), fails=fails)
    if fails:
        for g, clr in pick_plan.goal_candidates(P, texts, GOAL_XY):
            if not place_path(ik, site0, off, g, z_place, heading, seed)[2]:
                rec.update(adjusted_to_mm=np.round(g * 1e3, 1).tolist(), adjusted_clear_mm=round(clr * 1e3, 1),
                           adjusted_shift_mm=round(float(np.linalg.norm(g - GOAL_XY)) * 1e3, 1))
                GOAL_XY = np.asarray(g, float)
                break
        else:
            rec["unreachable"] = True
    rep[key] = rec
    return None if rec.get("unreachable") else GOAL_XY


def _place(w, robot, servo, state, rep, locs, lift, heading, opened, q0, sec, ik):
    """Transport at lift height to above the goal (IK every 5 mm, one quintic phase), then place (descend until the
    brick bottom is 0.5 mm below its table rest height, stop on table contact), release, retract, go home.
    The goal+held-offset path is re-verified with the ACTUAL held offset; IK failures are recorded in rep."""
    site = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
    brick = np.asarray(w.poses()[TARGET][:3])
    off = site[:2] - brick[:2]                                  # site-to-brick offset as actually held
    if _CO_REF is not None:                                     # express it in the lift-site (unrotated) frame
        a0 = -(math.atan2(site[1], site[0]) - _CO_REF)
        off = np.array([[math.cos(a0), -math.sin(a0)], [math.sin(a0), math.cos(a0)]]) @ off
    zb = float(brick[2]); Rb = quat_rot(w.poses()[TARGET][3:])
    bottom_rel = float((locs[TARGET] @ Rb.T)[:, 2].min()) + zb - site[2]
    landing_offset = getattr(servo, 'landing_offset_m', -0.0005)
    reachable_goal(ik, site, off, TABLE_Z + landing_offset - bottom_rel, heading, np.r_[lift, CLOSE], np.asarray(w.poses()),
                   _TEXTS, rep, "place_reach_held")
    dst = np.r_[GOAL_XY + _co_off(GOAL_XY, off), site[2]]
    tp = _transport_pts(site, dst)
    k = len(tp)
    qs, seed = [], np.r_[lift, CLOSE]
    ikf = rep.setdefault("ik_failures", [])
    for i, pos in enumerate(tp, 1):
        q, ep = ik(pos, heading, seed)
        if q is None:
            ikf.append(dict(phase="transport", step=i, of=k, err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            break
        seed = np.r_[q, CLOSE]; qs.append(seed.copy())
    state["phase"] = "transport"
    feedback = getattr(servo, 'before_place_release', None)
    if feedback is not None and (not qs or ikf):
        servo.place_abort('incomplete_carry_ik')
    carry_s = max(3.0, float(np.linalg.norm(dst[:2] - site[:2])) / .016) if feedback is not None else 3.0
    servo.path(qs, sec(carry_s))
    servo.hold(sec(0.3))
    if feedback is not None:
        servo.before_place_descent()
    zb = float(w.poses()[TARGET][2]); Rb = quat_rot(w.poses()[TARGET][3:])
    bottom = float((locs[TARGET] @ Rb.T)[:, 2].min()) + zb
    drop = max(0., bottom - TABLE_Z - landing_offset)
    site = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
    qs, seed = [], (servo.cmd.copy() if feedback is not None else np.r_[qs[-1][:5] if qs else lift, CLOSE])
    m = max(1, int(drop / 0.002))
    for i in range(1, m + 1):
        q, ep = ik(site - [0, 0, drop * i / m], heading, seed)
        if q is None:
            ikf.append(dict(phase="place", step=i, of=m, err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            break
        seed = np.r_[q, CLOSE]; qs.append(seed.copy())
    if feedback is not None and len(qs) != m:
        servo.place_abort('incomplete_descent_ik')
    touched = lambda w_: any(0 in (a, b) and (TARGET + 1) in (a, b) and g <= 1e-5 for a, b, g in w_.current_contacts())
    state["phase"] = "place"
    stop = servo.path(qs, sec(2.0), stop=touched)
    rep["place_contact_stop"] = stop is not None
    servo.cmd = np.r_[np.asarray(w.joints())[:5], CLOSE] if stop is not None else servo.cmd
    servo.hold(sec(0.3))
    if feedback is not None:
        feedback()
    state["phase"] = "release"
    _links_closed = np.asarray(w.arm_poses(), float)
    _site_closed = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
    servo.move(np.r_[servo.cmd[:5], opened], sec(0.8))
    _links_open = np.asarray(w.arm_poses(), float)
    # Post-release check (coordinator; s73: a released part stayed wedged on the fixed finger and rode home).
    import release_check
    _jaw = os.environ.get("RELEASE_JAW", "1") == "1"
    _rk = {}
    if _jaw:
        # generic release (coordinator): open fully, back the fixed finger off along the jaw axis with a small slow
        # wiggle, and if still touching leave on a slow away+up diagonal before the vertical retract
        import jaw_dir
        _ad = jaw_dir.fixed_finger_away(_links_closed, _links_open, _site_closed)
        _rk = dict(away_dir=(lambda: _ad), seg_s=0.5, lift_mm=8.0)
        rep["release_jaw_dir_xy"] = None if _ad is None else np.round(_ad[:2], 4).tolist()
    def _mv(q6, s):
        servo.move(np.asarray(q6, float), sec(s))

    def _ik6(pos, seed6):
        q_, _ = ik(np.asarray(pos, float), heading, np.asarray(seed6, float))
        return q_
    rc, after = release_check.release_clear(
        w, TARGET, _mv, _ik6, lambda: np.asarray(robot.site_pose(w, "grasp", w.joints())[:3]), servo.cmd.copy(),
        float(np.asarray(w.arm_limits())[5, 1]), **_rk)
    rep["release_check"] = rc
    if _jaw and rc.get("outcome") in ("cleared_after_away", "cleared_after_diagonal", "stuck_on_finger"):
        # retract straight up from where the release sequence left the fingers (not back over the part)
        _cur = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
        site = np.r_[_cur[:2], max(float(site[2]), float(_cur[2]))]
    up, _ = ik(site, heading, servo.cmd)
    if up is None:
        rep.setdefault("ik_failures", []).append(dict(phase="retract", err_mm=round(float(np.linalg.norm(_)) * 1e3, 3)))
        # the part is released: orientation no longer matters, so retract straight up with any reachable orientation
        # (s01713 0.5 ms: a 0.21 mm IK miss left the arm low and the home move swept the jaw through the placed part)
        for dz_r in (0.0, 0.02, 0.04):
            q_, _, _, ok_ = robot.ik(w, "grasp", list(map(float, site + [0, 0, dz_r])), heading, seed=list(map(float, servo.cmd)))
            if ok_:
                up = np.asarray(q_[:5]); rep["retract_fallback_dz_mm"] = dz_r * 1e3
                break
    state["phase"] = "retract"
    g_open = float(servo.cmd[5])                  # keep the post-release-check opening (do not re-close onto the part)
    servo.move(np.r_[up, g_open] if up is not None else servo.cmd, sec(1.2))
    servo.move(np.r_[q0[:5], g_open], sec(2.0))


def main(out):
    t_wall = time.time()
    w, robot, pile, texts, rim = build()
    globals()["_TEXTS"] = texts
    n = len(texts)
    lim = np.asarray(w.arm_limits())
    opened = lim[5, 0] + float(os.environ.get("OPEN_FRAC", .55)) * (lim[5, 1] - lim[5, 0])
    rec = dict(t=[], q=[], links=[], bodies=[], phase=[])
    state = {"phase": "settle", "next": 0.0}
    depth_max = [0.0]; qtime = [0.0]
    if DIAG_JAW:
        w.configure_impulse_ledger()
    jaw_log = []
    actual_contacts={}; last_contact_phase=[None]; track_private=os.environ.get('I_PICKUP_TICK_TIMING')=='1'
    if track_private:from i_route_sweep import count_contacts

    def jaw_probe():
        """DIAG_JAW=1: per tick of close/lift, ledger normal force of each arm link on the target, contact heights
        relative to the target's z extent and centre of mass, gripper joint angle."""
        led = w.impulse_ledger(body_id=TARGET + 1)["last_native_interval"]
        dt_ = w.dt; per = {}
        for pp in led.get("pairs", []):
            ea, eb = pp["a"], pp["b"]
            arm_ep = ea if ea.get("kind") == "arm" else (eb if eb.get("kind") == "arm" else None)
            if arm_ep is None:
                continue
            jn = float(np.linalg.norm(pp["normal_impulse_on_b_world_ns"])) / dt_
            z = float(pp["application_point_world_m"][2])
            d = per.setdefault(int(arm_ep.get("link_id") or -1), [0.0, [], 0]); d[0] += jn; d[1].append(z); d[2] += int(jn > 1e-3)
        P_ = w.poses()[TARGET]; R_ = quat_rot(P_[3:]); pts = locs[TARGET] @ R_.T + np.asarray(P_[:3])
        jaw_log.append(dict(t=w.time, phase=state["phase"], grip=float(w.joints()[5]),
                            links={k: (v[0], min(v[1]), max(v[1]), v[2]) for k, v in per.items()},
                            zlo=float(pts[:, 2].min()), zhi=float(pts[:, 2].max()), zc=float(P_[2])))

    def sample():
        _t = time.perf_counter()
        rec.setdefault("tick_phase", []).append(state["phase"])
        depth_max[0] = max(depth_max[0], float(w.arm_depth()))
        native_contacts=w.current_arm_contacts()
        if track_private and w.time>0:
            phase=state['phase']
            if last_contact_phase[0]!=phase and phase in actual_contacts:actual_contacts[phase]['current_bilateral_run']=0
            count_contacts(actual_contacts,phase,native_contacts,TARGET);last_contact_phase[0]=phase
        for c in native_contacts:
            state.setdefault("acc", set()).add((int(c[0]), int(c[1])))
        if DIAG_JAW and state["phase"] in ("close", "lift", "transport", "place"):
            jaw_probe()
        qtime[0] += time.perf_counter() - _t
        if w.time >= state["next"] - 1e-9:
            rec["t"].append(w.time); rec["q"].append(np.asarray(w.joints(), float))
            rec["links"].append(np.asarray(w.arm_poses(), float)); rec["bodies"].append(np.asarray(w.poses(), float))
            rec["phase"].append(state["phase"]); state["next"] += 1 / FPS
            rec.setdefault("touch", []).append(sorted(state.pop("acc", set())))
    q0 = np.asarray(w.joints(), float)
    servo = SmoothServo(w, q0=np.r_[q0[:5], opened], on_tick=sample)
    if os.environ.get('I_PICKUP_TICK_TIMING')=='1': servo.native_step_wall_s=0.
    sec = lambda s: int(round(s / w.dt))
    sample()
    servo.hold(sec(0.5))                                      # pile re-seats in this world (compiled table)
    P_set = np.asarray(w.poses())
    locs = [shape_points(t) for t in texts]
    wp = world_points(P_set, locs)
    ncov, cov = exposure(TARGET, wp)
    me = wp[TARGET]
    top = float(me[:, 2].max())
    p = (me.min(0) + me.max(0)) / 2
    R = quat_rot(P_set[TARGET][3:])
    yaw = math.atan2(R[1, 0], R[0, 0])
    lo_l, hi_l = locs[TARGET].min(0), locs[TARGET].max(0)
    rep = {"target": TARGET, "part": pile["plan"][TARGET]["part_id"], "exposed_overlaps": ncov, "target_top_mm": top * 1e3,
           "target_xy_m": p[:2].tolist(), "goal_xy_m": GOAL_XY.tolist(),
           "settle_max_disp_mm": float(np.linalg.norm(P_set[:, :3] - np.asarray(rec["bodies"][0])[:, :3], axis=1).max() * 1e3)}
    # goal clearance: nearest other-part sample point to the goal footprint
    others = np.vstack([wp[j] for j in range(n) if j != TARGET])
    rep["goal_clearance_mm"] = float((np.linalg.norm(others[:, :2] - GOAL_XY, axis=1).min() - np.abs(hi_l[:2]).max()) * 1e3)

    TILT = json.loads(os.environ["TILT_JSON"]) if os.environ.get("TILT_JSON") else None

    CO_REF = [None]       # TRANSPORT_COROTATE: azimuth of the lift site; after it is set, heading/rot co-rotate with the pan

    def ik(pos, heading, seed):
        rot = np.asarray(TILT["rot"], float) if TILT else None
        if CO_REF[0] is not None:
            dpan = math.atan2(pos[1], pos[0]) - CO_REF[0]
            heading = heading + dpan
            if rot is not None:
                c_, s_ = math.cos(dpan), math.sin(dpan)
                rot = np.array([[c_, -s_, 0.], [s_, c_, 0.], [0., 0., 1.]]) @ rot
        kw = {"desired_rot": [list(map(float, r)) for r in rot]} if rot is not None else {}
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), heading, seed=list(map(float, seed)), **kw)
        return (np.asarray(q[:5]) if ok else None), ep
    chosen = None
    hs = [yaw + math.pi / 2, yaw - math.pi / 2, yaw, yaw + math.pi]
    if os.environ.get("HEADING_IDX"):
        k=int(os.environ['HEADING_IDX']);hs=[hs[k]]+([v for j,v in enumerate(hs) if j!=k] if os.environ.get('I_SETTLED_SWEEP_HEADING')=='1' else [])
    if TILT:
        hs = [TILT["heading"]]
    if os.environ.get("JAW_PARALLEL") == "1":
        import pick_plan, jaw_geom
        if pick_plan.JAW_TABLE is None:
            pick_plan.JAW_TABLE = jaw_geom.jaw_table(json.loads(ROBOT.read_text()), w, robot, q0)
        if not TILT and not os.environ.get("HEADING_IDX"):
            Dw = pick_plan.dense_points(texts[TARGET]) @ quat_rot(P_set[TARGET][3:]).T + P_set[TARGET][:3]
            def _tilt(h):
                c_, _ = pick_plan.grasp_contact(Dw, h)
                jp = (getattr(pick_plan.grasp_contact, "last", {}) or {}).get("jaw_parallel") if c_ is not None else None
                return abs(jp["face_tilt_deg"]) if jp else 99.0
            tl = {h: _tilt(h) for h in hs}
            hs = sorted(hs, key=lambda h: (tl[h] > pick_plan.JAW_PARALLEL_DEG, hs.index(h)))
            rep["jaw_parallel_heading_tilts_deg"] = [round(tl[h], 2) for h in hs]
    appr = np.asarray(TILT["n"], float) if TILT else np.array([0., 0., 1.])
    compare_jaws=(os.environ.get('GRASP_ONLY')=='1' and not TILT and (os.environ.get('I_SETTLED_SWEEP_HEADING')=='1' or (os.environ.get('I_COMPARE_JAW_OBSTRUCTION')=='1' and not os.environ.get('HEADING_IDX'))))
    if compare_jaws:
        from pick_obstruction import nearby_cloud,finger_volumes,measure
        from i_route_sweep import RouteSweep
        doc=json.loads(ROBOT.read_text());cloud,owners=nearby_cloud(wp,TARGET);vols=finger_volumes(doc);rep['fallback_jaw_obstruction']=[]
        sweep_start=time.perf_counter();route=RouteSweep(doc,P_set,texts,TARGET);rep['settled_route_checks']=[]
    for heading in hs:
        gx = np.array([math.cos(heading), math.sin(heading)])
        import pick_plan
        if TILT:
            contact = np.asarray(TILT["contact"], float)
        else:
            contact, half = pick_plan.grasp_contact(pick_plan.dense_points(texts[TARGET]) @ quat_rot(P_set[TARGET][3:]).T + P_set[TARGET][:3], heading)
            if compare_jaws and 2*half>pick_plan.MAX_GRASP_WIDTH:
                rep['settled_route_checks'].append(dict(heading_deg=math.degrees(heading),clear=False,phase='width',width_mm=2000*half,limit_mm=1000*pick_plan.MAX_GRASP_WIDTH));continue
            if contact is None:
                continue
            rep["grasp_rule"] = dict(getattr(pick_plan.grasp_contact, "last", {}))
        at, e2 = ik(contact, heading, q0)
        print("heading", round(math.degrees(heading), 1), "contact", np.round(contact, 4), "at", at is not None, round(e2, 5), flush=True)
        if at is None:
            continue

        def highest(seed_q, cap=0.05):
            for dz in np.arange(cap, 0.009, -0.0025):
                q_, _ = ik(contact + appr * dz, heading, seed_q)
                if q_ is not None:
                    return q_, float(dz)
            return None, 0.0
        above, dz_above = highest(np.r_[at, q0[5]])
        high, lift = above, above
        if TILT and TILT.get("lift_up") and above is not None:
            # edge pinch: approach horizontally along n, but LIFT straight up from the grasp pose
            for dz_l in np.arange(0.05, 0.0149, -0.005):
                ql, _ = ik(contact + np.array([0., 0., dz_l]), heading, np.r_[at, q0[5]])
                if ql is not None:
                    lift = ql; break
        print("  approach/lift dz", dz_above, flush=True)
        if above is not None and dz_above >= 0.015 - 1e-9:
            option = (heading, contact, at, above, high, lift)
            if not compare_jaws:
                chosen=option;break
            evidence=measure(w,vols,cloud,owners,at,opened,CLOSE)
            rep['fallback_jaw_obstruction'].append(dict(heading_deg=math.degrees(heading),**evidence))
            checked=route.check(w,servo.cmd,above,at,opened,CLOSE);rep['settled_route_checks'].append(dict(heading_deg=math.degrees(heading),**checked))
            if checked['clear']:chosen=option;break
    if compare_jaws:
        rep['fallback_heading_basis']='settled-scene sampled full-arm approach/descend/close sweep, not measured clearance'
        receipt=dict(target_index=TARGET,method='H-e0e478a settled route sweep, all non-target dense clouds, 16/16/8 joint samples',checks=rep['settled_route_checks'],selected_heading_deg=math.degrees(chosen[0]) if chosen else None,decision='completed_clear' if chosen else ('no_width_feasible_checked_route' if rep['settled_route_checks'] and all(x.get('phase')=='width' for x in rep['settled_route_checks']) else 'checked_routes_obstructed' if rep['settled_route_checks'] else 'no_reachable_heading'),settled_selection_wall_s=time.perf_counter()-sweep_start)
        with Path(out).with_name('settled_pickup_route.json').open('x') as f:json.dump(receipt,f,allow_nan=False)
        if chosen is None and rep['settled_route_checks']:
            rep['status']='pickup_routes_obstructed';print(json.dumps(rep));return
    if chosen is None:
        rep["status"] = "ik_unreachable"
        print(json.dumps(rep)); return
    heading, contact, at, above, high, lift = chosen
    rep["heading_deg"] = math.degrees(heading)
    rep["approach_lift_dz_mm"] = dz_above * 1e3
    # Pre-pick reachability of goal + planned held offset along the whole transport/place path (s65: the place target
    # at radius 274 mm was unreachable and the transport path silently stopped 21.6 mm short).
    site_lift = np.asarray(robot.site_pose(w, "grasp", np.r_[lift, CLOSE])[:3])
    if os.environ.get("TRANSPORT_COROTATE", "1") == "1":
        CO_REF[0] = math.atan2(site_lift[1], site_lift[0])
        globals()["_CO_REF"] = CO_REF[0]
    reo = None
    if TILT and os.environ.get("REORIENT", "1") == "1" and os.environ.get("GRASP_ONLY") != "1":
        # Place upright on the part's own up face: after the lift, rotate the gripper about the grasp site so the
        # approach axis n (the part's up axis at pick) becomes vertical; transport/place then use that rotation.
        import pick_plan as _pk
        TILT["rot_pick"] = TILT["rot"]
        rot_v = (_pk._rot_between(np.asarray(TILT["n"], float), np.array([0., 0., 1.])) @ np.asarray(TILT["rot"], float)).tolist()
        TILT["rot"] = rot_v
        reo = None
        # The vertical pose is only reachable fairly low (wrist-flex limit), so the reorientation is combined with the
        # transport: the target pose is the vertical grasp above the GOAL (planned held offset), at the highest
        # reachable height <= the lift height.
        import pick_plan as _pk2
        _goals = [np.asarray(GOAL_XY, float)] + [np.asarray(g_, float) for g_, _c in _pk2.goal_candidates(P_set, texts, GOAL_XY)[:40]]
        for _g in _goals:
            g_site = np.r_[_g + _co_off(_g, contact[:2] - p[:2]), 0.0]
            for z_ in np.arange(site_lift[2], 0.025, -0.005):
                reo_site = g_site + [0, 0, z_]
                qvs, _, _, okv = robot.ik(w, "grasp", list(map(float, reo_site)), heading, seed=list(map(float, np.r_[lift, CLOSE])))
                for seed in (np.r_[np.asarray(qvs)[:5], CLOSE] if okv else None, np.r_[lift, CLOSE]):
                    if seed is None:
                        continue
                    reo, _e = ik(reo_site, heading, seed)
                    if reo is not None:
                        break
                if reo is not None:
                    break
            if reo is not None:
                if np.linalg.norm(_g - GOAL_XY) > 1e-9:   # reorient unreachable above the requested goal: nearest clear goal where it is
                    rep["reorient_goal_moved_mm"] = round(float(np.linalg.norm(_g - GOAL_XY)) * 1e3, 1)
                    globals()["GOAL_XY"] = _g
                break
        if reo is None:
            rep["status"] = "reorient_unreachable"; rep["reorient_err_mm"] = float(np.linalg.norm(_e)) * 1e3
            print(json.dumps(rep)); return
        site_lift = reo_site
        rep["reorient"] = dict(site_mm=np.round(reo_site * 1e3, 1).tolist())
    _GONLY = os.environ.get("GRASP_ONLY") == "1"
    if _GONLY:
        rep["place_checks_skipped"] = "GRASP_ONLY"
    elif reachable_goal(ik, site_lift, contact[:2] - p[:2], float(contact[2]), heading, np.r_[lift if reo is None else reo, CLOSE], P_set, texts, rep,
                      "place_reach_planned") is None:
        rep["status"] = "place_unreachable"
        print(json.dumps(rep)); return
    z_lift = float(P_set[TARGET][2])
    # transport corridor clearance: highest other-part point within 25 mm of the straight xy path target -> goal
    a_, b_ = p[:2], GOAL_XY
    d_ = b_ - a_
    u_ = np.clip(((others[:, :2] - a_) @ d_) / (d_ @ d_), 0, 1)
    near = np.linalg.norm(others[:, :2] - (a_ + u_[:, None] * d_), axis=1) < 0.025
    rep["corridor_max_part_z_mm"] = float(others[near, 2].max() * 1e3) if near.any() else None
    rep["held_brick_bottom_z_mm_at_lift"] = float((me[:, 2].min() + dz_above) * 1e3)

    state["phase"] = "approach"
    servo.move(np.r_[above, opened], sec(2.5))
    state["phase"] = "descend"
    servo.move(np.r_[at, opened], sec(1.5))
    state["phase"] = "close"
    _L4 = np.asarray(w.arm_poses()[4], float)
    rep["_R_close"] = (quat_rot(_L4[3:]).T @ quat_rot(np.asarray(w.poses()[TARGET], float)[3:])).tolist()
    if os.environ.get("SAVE_AT_CLOSE"):
        open(os.environ["SAVE_AT_CLOSE"], "wb").write(bytes(w.save()))
        np.save(os.environ["SAVE_AT_CLOSE"] + ".cmd.npy", servo.cmd)
    servo.move(np.r_[at, CLOSE], sec(1.0))
    servo.hold(sec(0.3))
    state["phase"] = "lift"
    servo.move(np.r_[lift, CLOSE], sec(1.5))
    servo.hold(sec(0.3))
    rep["lift_mm"] = float((w.poses()[TARGET][2] - z_lift) * 1e3)
    rep["picked"] = bool(rep["lift_mm"] >= (15.0 if (TILT and TILT.get("lift_up")) else 0.6 * dz_above * 1e3))
    # in-jaw pose of the part (gripper link 4 frame) for drift / pivot-in-grip checks
    def _in_jaw():
        L4 = np.asarray(w.arm_poses()[4], float); R4 = quat_rot(L4[3:])
        P = np.asarray(w.poses()[TARGET], float)
        return R4.T @ (P[:3] - L4[:3]), R4.T @ quat_rot(P[3:])
    _pj0, _Rj0 = _in_jaw()
    if os.environ.get("GRASP_ONLY") == "1" and rep["picked"]:
        # GRASP command: hold 1 s lifted, measure in-jaw drift, end holding (no place)
        state["phase"] = "hold"
        def _clear():
            Pn = np.asarray(w.poses())
            tw = locs[TARGET] @ quat_rot(Pn[TARGET][3:]).T + Pn[TARGET][:3]
            bot_ = float(tw[:, 2].min()); lo_, hi_ = tw[:, :2].min(0) - 0.015, tw[:, :2].max(0) + 0.015
            zt = TABLE_Z
            for i_, P_ in enumerate(Pn):
                if i_ == TARGET:
                    continue
                ow = locs[i_] @ quat_rot(P_[3:]).T + P_[:3]
                m_ = np.all((ow[:, :2] >= lo_) & (ow[:, :2] <= hi_), axis=1)
                if m_.any():
                    zt = max(zt, float(ow[m_, 2].max()))
            return bot_ - zt
        c0 = _clear()
        if c0 < 0.035:
            # raise the hold until the part is >= 35 mm clear of the pile beneath it (vertical, same orientation)
            s_ = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
            qh, _ = ik(s_ + [0, 0, 0.035 - c0], heading, np.r_[lift, CLOSE])
            if qh is not None:
                state["phase"] = "lift"
                servo.move(np.r_[qh, CLOSE], sec(1.2))
                servo.hold(sec(0.3))
                state["phase"] = "hold"
            else:
                rep["hold_raise_ik_failed"] = True
        _pj0, _Rj0 = _in_jaw()
        zmax = []
        servo.hold(sec(1.0))
        _pj1, _Rj1 = _in_jaw()
        rep["grasp_hold"] = dict(
            drift_mm=float(np.linalg.norm(_pj1 - _pj0) * 1e3),
            rot_drift_deg=float(np.degrees(np.arccos(np.clip((np.trace(_Rj0.T @ _Rj1) - 1) / 2, -1, 1)))),
            clear_above_pile_mm=float(_clear() * 1e3),
            target_speed_m_s=float(np.linalg.norm(w.velocities()[TARGET][:3])))
        g = rep["grasp_hold"]
        rep["grasp_pass"] = bool(rep["picked"] and g["drift_mm"] <= 2)   # Matt 2026-12-18: held off its support, no slip; clearance reported, not gated
    _PIV = float(os.environ.get("PIVOT_ABORT_DEG", "25"))   # 10 rejected 3010pyc (15.6 deg seating, placed fine); 3298 pivots 53
    if rep.get("grasp_hold"):
        pass
    elif rep["picked"] and reo is not None and _PIV > 0:
        # (a) pivot in grip (coordinator): compare the in-jaw orientation after lift with the one at closing
        _Rc = rep.pop("_R_close", None)
        if _Rc is not None:
            piv = float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(_Rc).T @ _Rj0) - 1) / 2, -1, 1))))
            rep["pivot_in_grip_deg"] = piv
            if piv > _PIV:
                rep["picked"] = False; rep["pivot_abort"] = True
    if DIAG_JAW:
        both = [e for e in jaw_log if sum(1 for k, v in e["links"].items() if v[0] > 1e-3) >= 2]
        first = both[0] if both else None
        rep["jaw_diag"] = dict(
            links_seen=sorted({k for e in jaw_log for k in e["links"]}),
            both_jaws_loaded_ticks=len(both), ticks=len(jaw_log),
            first_two_jaw=None if first is None else dict(t=first["t"], phase=first["phase"], grip=first["grip"],
                force_N={k: round(v[0], 3) for k, v in first["links"].items()},
                contact_z_mm={k: (round(v[1] * 1e3, 2), round(v[2] * 1e3, 2)) for k, v in first["links"].items()},
                part_z_mm=(round(first["zlo"] * 1e3, 2), round(first["zc"] * 1e3, 2), round(first["zhi"] * 1e3, 2))),
            max_force_N={str(k): round(max((e["links"].get(k, (0,))[0] for e in jaw_log), default=0), 3)
                         for k in sorted({k for e in jaw_log for k in e["links"]})},
            last_both_t=None if not both else both[-1]["t"],
            grip_end=jaw_log[-1]["grip"] if jaw_log else None)
        np.save(str(out) + ".jaw.npy", np.array(jaw_log, dtype=object), allow_pickle=True)
    if rep.get("grasp_hold"):
        pass                                          # GRASP command ends holding the part
    elif not rep["picked"] and os.environ.get("ABORT_ON_FAILED_PICK", "1") == "1":
        # abort: open the jaws in place, back out vertically, go home (no transport/place with an empty or bad hold)
        rep["aborted"] = True
        if rep.get("pivot_abort"):
            # set the part back down where it was grasped (lower slowly to the grasp pose) before opening
            state["phase"] = "place"
            servo.move(np.r_[above, CLOSE], sec(1.2))
            servo.move(np.r_[at, CLOSE], sec(1.2))
            servo.hold(sec(0.2))
        state["phase"] = "release"
        servo.move(np.r_[servo.cmd[:5], opened], sec(0.8))
        state["phase"] = "retract"
        servo.move(np.r_[above, opened], sec(1.2))
        servo.move(np.r_[q0[:5], opened], sec(2.0))
    else:
        if reo is not None:
            state["phase"] = "reorient"
            _zb = float(w.poses()[TARGET][2]) - float(robot.site_pose(w, "grasp", w.joints())[2])
            servo.move(np.r_[reo, CLOSE], sec(float(os.environ.get("REORIENT_S", "2.0"))))
            servo.hold(sec(0.3))
            lift = reo
            _za = float(w.poses()[TARGET][2]) - float(robot.site_pose(w, "grasp", w.joints())[2])
            rep["reorient_part_site_dz_change_mm"] = (_za - _zb) * 1e3
            if abs(_za - _zb) > 0.015:          # part left the jaws during the reorientation (s01715 3004p51)
                rep["dropped_during"] = "reorient"
        if rep.get("dropped_during"):
            state["phase"] = "retract"
            servo.move(np.r_[q0[:5], opened], sec(2.0))
        else:
            _place(w, robot, servo, state, rep, locs, lift, heading, opened, q0, sec, ik)
    state["phase"] = "rest"
    if os.environ.get("SAVE_AT_REST"):
        open(os.environ["SAVE_AT_REST"], "wb").write(bytes(w.save()))
    servo.hold(sec(1.0))
    Rb = quat_rot(w.poses()[TARGET][3:])
    Pf = np.asarray(w.poses())
    fp = Pf[TARGET]
    zax = quat_rot(fp[3:])[:, 2]
    # Tilt = change of the part's world-up direction vs its settled pre-pick pose (catalog body +Z is often
    # horizontal, so the absolute body-Z tilt mislabels upright placements as 90 deg). Absolute kept for reference.
    up0 = quat_rot(P_set[TARGET][3:]).T @ np.array([0., 0., 1.]); up1 = quat_rot(fp[3:]).T @ np.array([0., 0., 1.])
    rest_z = TABLE_Z - float((locs[TARGET] @ quat_rot(fp[3:]).T)[:, 2].min())
    rep.update(final_xy_error_mm=float(np.linalg.norm(fp[:2] - GOAL_XY) * 1e3), final_z_above_rest_mm=float((fp[2] - rest_z) * 1e3),
               final_tilt_deg=math.degrees(math.acos(float(np.clip(up0 @ up1, -1., 1.)))),
               final_body_z_tilt_deg=math.degrees(math.acos(min(1., abs(zax[2])))),
               final_speed_m_s=float(np.linalg.norm(w.velocities()[TARGET][:3])))
    # resting face: the part's body axis that was nearest world-up before the pick (its "up face"); with REORIENT the
    # part is placed on that face, so its tilt vs world-up is the upright measure
    _R0 = quat_rot(P_set[TARGET][3:]); _k = int(np.argmax(np.abs(_R0[2, :]))); _s = float(np.sign(_R0[2, _k]))
    rep["final_up_face_tilt_deg"] = math.degrees(math.acos(float(np.clip(_s * quat_rot(fp[3:])[2, _k], -1., 1.))))
    rep["pre_pick_up_face_tilt_deg"] = math.degrees(math.acos(float(np.clip(abs(_R0[2, _k]), -1., 1.))))
    _tilt_ok = rep["final_tilt_deg"] <= 5 or ((rep.get("reorient") is not None or rep["pre_pick_up_face_tilt_deg"] < 10)
                                               and rep["final_up_face_tilt_deg"] <= 5)   # resting on its up face
    rep["placed"] = bool(rep["final_xy_error_mm"] <= 10 and abs(rep["final_z_above_rest_mm"]) <= 1.0 and _tilt_ok)
    if DIAG_JAW:
        tr = {}
        for phn in ("lift", "transport", "place"):
            es = [e for e in jaw_log if e["phase"] == phn]
            if not es:
                continue
            f4 = np.array([e["links"].get(4, (0, 0, 0, 0))[0] for e in es]); f5 = np.array([e["links"].get(5, (0, 0, 0, 0))[0] for e in es])
            n4 = np.array([e["links"].get(4, (0, 0, 0, 0))[3] for e in es]); n5 = np.array([e["links"].get(5, (0, 0, 0, 0))[3] for e in es])
            both = (f4 > 1e-3) & (f5 > 1e-3)
            tr[phn] = dict(ticks=len(es), both_frac=round(float(both.mean()), 3),
                           f4_N_min_med=(round(float(f4.min()), 3), round(float(np.median(f4)), 3)),
                           f5_N_min_med=(round(float(f5.min()), 3), round(float(np.median(f5)), 3)),
                           rows4_min_med=(int(n4.min()), float(np.median(n4))), rows5_min_med=(int(n5.min()), float(np.median(n5))),
                           first_loss_t=next((e["t"] for e, b in zip(es, both) if not b), None))
        rep["jaw_transport"] = tr
    # disturbance of every other part vs the settled pre-pick pose
    B = np.stack(rec["bodies"])
    mask = np.arange(n) != TARGET
    s0 = np.searchsorted(rec["t"], 0.5 - 1e-9)
    maxd = np.linalg.norm(B[s0:, :, :3] - P_set[None, :, :3], axis=2).max(0)[mask] * 1e3
    fin = np.linalg.norm(Pf[:, :3] - P_set[:, :3], axis=1)[mask] * 1e3
    ids = np.arange(n)[mask]
    rep["neighbours"] = {"final_disp_mm_max": float(fin.max()), "final_disp_mm_p90": float(np.percentile(fin, 90)),
                         "n_final_gt_1mm": int((fin > 1).sum()), "n_final_gt_5mm": int((fin > 5).sum()),
                         "n_transient_gt_1mm": int((maxd > 1).sum()), "transient_max_mm": float(maxd.max()),
                         "worst": [[int(ids[i]), pile["plan"][ids[i]]["part_id"], round(float(fin[i]), 2), round(float(maxd[i]), 2)]
                                   for i in np.argsort(-maxd)[:6]]}
    jm, jt = jerk_stats(np.stack(servo.cmd_log), w.dt, 20)
    rep.update(arm_depth_max_mm=depth_max[0] * 1e3, cmd_peak_jerk_rad_s3=jm.tolist(), sim_s=w.time, wall_s=time.time() - t_wall,
               engine=f"legophys {legophys.__version__}", pile=str(os.environ.get("PILE")), offset_m=_pp.OFFSET[:2].tolist())
    import hashlib
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:12]
    rep["native"] = nat
    rep["dt"] = w.dt
    if hasattr(servo,'native_step_wall_s'):
        rep['native_step_wall_s']=servo.native_step_wall_s;rep['private_contact_ticks_by_phase']=actual_contacts
    rep["query_wall_s"] = qtime[0]
    rep["legophys_config"] = getattr(legophys, "CONFIG", None)
    rep["env"] = {k: os.environ.get(k) for k in ("LEGOPHYS_PROFILE", "LEGOPHYS_NO_ARM_COUPLED_STABILIZATION", "JAW_BAND_RULE", "ARM_DT",
                                                 "OPEN_FRAC", "JAW_PARALLEL", "REORIENT", "REORIENT_S", "TRANSPORT_COROTATE", "GOAL_ANG_MAX", "RELEASE_JAW", "GRASP_ONLY", "PIVOT_ABORT_DEG", "OFFX", "OFFY", "PILE_YAW_DEG", "START_POSES", "START_POSES_PILE",
                                                 "LEGOPHYS_STICK_R1", "ROBOT_FILE", "TILT_JSON", "HEADING_IDX", "GOAL")}
    rep["env"].update({k: v for k, v in os.environ.items() if k.startswith("LEGOPHYS_")})
    _rf = os.environ.get("ROBOT_FILE", "")
    rep["robot_file"] = _rf
    rep["robot_sha256"] = __import__("hashlib").sha256(open(_rf, "rb").read()).hexdigest() if _rf else None
    goal = np.r_[GOAL_XY, rest_z, fp[3:]] if rep["placed"] else np.r_[GOAL_XY, TABLE_Z - float((locs[TARGET] @ Rb.T)[:, 2].min()), w.poses()[TARGET][3:]]
    np.savez(out, t=np.array(rec["t"]), q=np.stack(rec["q"]), links=np.stack(rec["links"]), bodies=B,
             phase=np.array(rec["phase"]), touch=json.dumps(rec["touch"]), texts=json.dumps(texts),
             cmd=np.stack(servo.cmd_log), tick_phase=np.array(rec["tick_phase"][1:]), target=TARGET, goal=goal, rim=json.dumps(rim),
             result=json.dumps(rep), version=f"legophys {legophys.__version__} (native {nat})")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
