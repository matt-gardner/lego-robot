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


def _arc(a, b, s):
    """Transport waypoint: interpolate in base polar coordinates (radius, azimuth) + z, so the path from a pile part to
    a goal on the other side of the base stays inside the arm's reach annulus (a straight xy line can pass within the
    minimum reach of the base: classB s46 failed IK at transport step 21/63)."""
    ra, rb = float(np.hypot(*a[:2])), float(np.hypot(*b[:2]))
    pa, pb = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
    d = (pb - pa + math.pi) % (2 * math.pi) - math.pi
    r, p = ra + (rb - ra) * s, pa + d * s
    return np.array([r * math.cos(p), r * math.sin(p), a[2] + (b[2] - a[2]) * s])


def _arc_len(a, b):
    return sum(float(np.linalg.norm(_arc(a, b, (j + 1) / 32) - _arc(a, b, j / 32))) for j in range(32))


def _corot(site0, off, goal_xy):
    """TRANSPORT_COROTATE=1: the gripper yaw turns with the base azimuth during transport (a 5-DOF arm holding a
    fixed world yaw across a large azimuth change runs out of wrist roll: classB s53/s71 failed IK at mid-transport
    with zero position error). Returns (dst site, yaw change d); the held offset is rotated by d."""
    if os.environ.get("TRANSPORT_COROTATE", "1") != "1":
        return np.r_[np.asarray(goal_xy) + off, site0[2]], 0.0
    b0 = site0[:2] - off
    d = (math.atan2(goal_xy[1], goal_xy[0]) - math.atan2(b0[1], b0[0]) + math.pi) % (2 * math.pi) - math.pi
    c, s = math.cos(d), math.sin(d)
    return np.r_[np.asarray(goal_xy) + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]]), site0[2]], d


def place_path(ik, site0, off, goal_xy, z_place, heading, seed):
    """Joint path for transport (site0 -> goal+off at site0 height, 5 mm steps) and place descent (to z_place, 2 mm
    steps). Returns (transport qs, descent qs, failures); a failure is recorded, never skipped silently."""
    dst, dyaw = _corot(site0, off, goal_xy)
    k = max(1, int(_arc_len(site0, dst) / 0.005))
    qt, qd, fails = [], [], []
    for i in range(1, k + 1):
        pos = _arc(site0, dst, i / k)
        q, ep = ik(pos, heading + dyaw * i / k, seed)
        if q is None:
            fails.append(dict(phase="transport", step=i, of=k, pos_mm=np.round(pos * 1e3, 2).tolist(), err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            return qt, qd, fails
        seed = np.r_[q, CLOSE]; qt.append(seed.copy())
    drop = max(0.0, float(dst[2] - z_place)); m = max(1, int(drop / 0.002))
    for i in range(1, m + 1):
        pos = dst - [0, 0, drop * i / m]
        q, ep = ik(pos, heading + dyaw, seed)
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
    zb = float(brick[2]); Rb = quat_rot(w.poses()[TARGET][3:])
    bottom_rel = float((locs[TARGET] @ Rb.T)[:, 2].min()) + zb - site[2]
    reachable_goal(ik, site, off, TABLE_Z - 0.0005 - bottom_rel, heading, np.r_[lift, CLOSE], np.asarray(w.poses()),
                   _TEXTS, rep, "place_reach_held")
    dst, dyaw = _corot(site, off, GOAL_XY)
    k = max(1, int(_arc_len(site, dst) / 0.005))
    qs, seed = [], np.r_[lift, CLOSE]
    ikf = rep.setdefault("ik_failures", [])
    rep["transport_yaw_change_deg"] = math.degrees(dyaw)
    for i in range(1, k + 1):
        q, ep = ik(_arc(site, dst, i / k), heading + dyaw * i / k, seed)
        if q is None:
            ikf.append(dict(phase="transport", step=i, of=k, err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            break
        seed = np.r_[q, CLOSE]; qs.append(seed.copy())
    state["phase"] = "transport"
    servo.path(qs, sec(3.0))
    heading = heading + dyaw                    # TRANSPORT_COROTATE: descent/release/retract at the turned yaw
    servo.hold(sec(0.3))
    zb = float(w.poses()[TARGET][2]); Rb = quat_rot(w.poses()[TARGET][3:])
    bottom = float((locs[TARGET] @ Rb.T)[:, 2].min()) + zb
    drop = bottom - TABLE_Z + 0.0005
    site = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
    qs, seed = [], np.r_[qs[-1][:5] if qs else lift, CLOSE]
    m = max(1, int(drop / 0.002))
    for i in range(1, m + 1):
        q, ep = ik(site - [0, 0, drop * i / m], heading, seed)
        if q is None:
            ikf.append(dict(phase="place", step=i, of=m, err_mm=round(float(np.linalg.norm(ep)) * 1e3, 3)))
            break
        seed = np.r_[q, CLOSE]; qs.append(seed.copy())
    touched = lambda w_: any(0 in (a, b) and (TARGET + 1) in (a, b) and g <= 1e-5 for a, b, g in w_.current_contacts())
    state["phase"] = "place"
    stop = servo.path(qs, sec(2.0), stop=touched)
    rep["place_contact_stop"] = stop is not None
    servo.cmd = np.r_[np.asarray(w.joints())[:5], CLOSE] if stop is not None else servo.cmd
    servo.hold(sec(0.3))
    state["phase"] = "release"
    servo.move(np.r_[servo.cmd[:5], opened], sec(0.8))
    # Post-release check (coordinator; s73: a released part stayed wedged on the fixed finger and rode home).
    import release_check

    def _mv(q6, s):
        servo.move(np.asarray(q6, float), sec(s))

    def _ik6(pos, seed6):
        q_, _ = ik(np.asarray(pos, float), heading, np.asarray(seed6, float))
        return q_
    rc, after = release_check.release_clear(
        w, TARGET, _mv, _ik6, lambda: np.asarray(robot.site_pose(w, "grasp", w.joints())[:3]), servo.cmd.copy(),
        float(np.asarray(w.arm_limits())[5, 1]))
    rep["release_check"] = rc
    up, _ = ik(site, heading, servo.cmd)
    if up is None:
        rep.setdefault("ik_failures", []).append(dict(phase="retract", err_mm=round(float(np.linalg.norm(_)) * 1e3, 3)))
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
        for c in w.current_arm_contacts():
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

    def ik(pos, heading, seed):
        kw = {"desired_rot": [list(map(float, r)) for r in TILT["rot"]]} if TILT else {}
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), heading, seed=list(map(float, seed)), **kw)
        return (np.asarray(q[:5]) if ok else None), ep
    chosen = None
    import pick_plan as _pp_h
    hs = _pp_h.headings(P_set[TARGET], wp[TARGET])   # default = [yaw+90, yaw-90, yaw, yaw+180]; HEADINGS=faces: side faces
    if os.environ.get("HEADING_IDX"):
        hs = [hs[int(os.environ["HEADING_IDX"])]]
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
    for heading in hs:
        gx = np.array([math.cos(heading), math.sin(heading)])
        import pick_plan
        if TILT:
            contact = np.asarray(TILT["contact"], float)
        else:
            contact, half = pick_plan.grasp_contact(pick_plan.dense_points(texts[TARGET]) @ quat_rot(P_set[TARGET][3:]).T + P_set[TARGET][:3], heading)
            if contact is None:
                continue
            rep["grasp_rule"] = dict(getattr(pick_plan.grasp_contact, "last", {}))
        def highest(c_, seed_q, cap=0.05):
            for dz in np.arange(cap, 0.009, -0.0025):
                q_, _ = ik(c_ + appr * dz, heading, seed_q)
                if q_ is not None:
                    return q_, float(dz)
            return None, 0.0
        # Candidate grasp heights: the rule's height first; then (s55 fallback, tall parts) other heights inside the
        # full-width side band, NEAREST the rule height first (s55: a 6 mm grasp on a 61 mm part toppled it at place),
        # keeping the grip centre >= TOP_MARGIN below the band top and the pad >=
        # PAD_TABLE_CLEAR above the table. A candidate needs both the grasp IK and an approach >= 15 mm.
        cands = [contact]
        gr = rep.get("grasp_rule") or {}
        if not TILT and os.environ.get("GRASP_Z_FALLBACK", "1") == "1" and gr.get("band_mm"):
            b_lo, b_hi = gr["band_mm"][0] * 1e-3, gr["band_mm"][1] * 1e-3
            lift_pad = (pick_plan.PAD_BELOW_SITE - pick_plan.PAD_ABOVE_SITE) / 2
            z_min = max(b_lo + lift_pad, TABLE_Z + pick_plan.PAD_TABLE_CLEAR + pick_plan.PAD_BELOW_SITE)
            z_max = b_hi - pick_plan.TOP_MARGIN + lift_pad
            cands += sorted((np.r_[contact[:2], zs] for zs in np.arange(z_min, z_max + 1e-9, 0.003) if abs(zs - contact[2]) > 1e-4),
                            key=lambda c: abs(c[2] - contact[2]))
        found = None; tried = []
        for ci, c_ in enumerate(cands):
            at, e2 = ik(c_, heading, q0)
            above, dz_above = highest(c_, np.r_[at, q0[5]]) if at is not None else (None, 0.0)
            tried.append(dict(site_mm=round(float(c_[2]) * 1e3, 1), at=at is not None, approach_dz_mm=round(dz_above * 1e3, 1)))
            if above is not None and dz_above >= 0.015 - 1e-9:
                found = (c_, at, above, dz_above, ci); break
        print("heading", round(math.degrees(heading), 1), "contact", np.round(contact, 4), "tried", tried[:3], "found", found is not None, flush=True)
        if found is None:
            if len(cands) > 1:
                rep.setdefault("grasp_z_fallback_failed", []).append(dict(heading_deg=round(math.degrees(heading), 1), tried=tried))
            continue
        c_, at, above, dz_above, ci = found
        if ci > 0:
            rep.setdefault("grasp_z_fallback", []).append(dict(heading_deg=round(math.degrees(heading), 1),
                                                              from_site_mm=round(float(contact[2]) * 1e3, 1), to_site_mm=round(float(c_[2]) * 1e3, 1)))
        contact = c_
        high, lift = above, above
        print("  approach/lift dz", dz_above, flush=True)
        if True:
            chosen = (heading, contact, at, above, high, lift)
            break
    if chosen is None:
        rep["status"] = "ik_unreachable"
        print(json.dumps(rep)); return
    heading, contact, at, above, high, lift = chosen
    rep["heading_deg"] = math.degrees(heading)
    rep["approach_lift_dz_mm"] = dz_above * 1e3
    # Pre-pick reachability of goal + planned held offset along the whole transport/place path (s65: the place target
    # at radius 274 mm was unreachable and the transport path silently stopped 21.6 mm short).
    site_lift = np.asarray(robot.site_pose(w, "grasp", np.r_[lift, CLOSE])[:3])
    if reachable_goal(ik, site_lift, contact[:2] - p[:2], float(contact[2]), heading, np.r_[lift, CLOSE], P_set, texts, rep,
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
    if os.environ.get("SAVE_AT_CLOSE"):
        open(os.environ["SAVE_AT_CLOSE"], "wb").write(bytes(w.save()))
        np.save(os.environ["SAVE_AT_CLOSE"] + ".cmd.npy", servo.cmd)
    servo.move(np.r_[at, CLOSE], sec(1.0))
    servo.hold(sec(0.3))
    state["phase"] = "lift"
    servo.move(np.r_[lift, CLOSE], sec(1.5))
    servo.hold(sec(0.3))
    rep["lift_mm"] = float((w.poses()[TARGET][2] - z_lift) * 1e3)
    rep["picked"] = bool(rep["lift_mm"] >= 0.6 * dz_above * 1e3)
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
    if not rep["picked"] and os.environ.get("ABORT_ON_FAILED_PICK", "1") == "1":
        # abort: open the jaws in place, back out vertically, go home (no transport/place with an empty or bad hold)
        rep["aborted"] = True
        state["phase"] = "release"
        servo.move(np.r_[servo.cmd[:5], opened], sec(0.8))
        state["phase"] = "retract"
        servo.move(np.r_[above, opened], sec(1.2))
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
    rep["placed"] = bool(rep["final_xy_error_mm"] <= 10 and abs(rep["final_z_above_rest_mm"]) <= 1.0 and rep["final_tilt_deg"] <= 5)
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
               engine=f"legophys {legophys.__version__}", pile=str(os.environ.get("PILE")), offset_m=[0.22, 0.0])
    import hashlib
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:12]
    rep["native"] = nat
    rep["dt"] = w.dt
    rep["query_wall_s"] = qtime[0]
    rep["legophys_config"] = getattr(legophys, "CONFIG", None)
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
