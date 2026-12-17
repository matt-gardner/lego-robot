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
from pile_pick import build, quat_rot, shape_points, world_points, exposure, TABLE_Z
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
DIAG_RELEASE = os.environ.get("DIAG_RELEASE") == "1"


def _place(w, robot, servo, state, rep, locs, lift, heading, opened, q0, sec, ik):
    """Transport at lift height to above the goal (IK every 5 mm, one quintic phase), then place (descend until the
    brick bottom is 0.5 mm below its table rest height, stop on table contact), release, retract, go home."""
    site = np.asarray(robot.site_pose(w, "grasp", w.joints())[:3])
    brick = np.asarray(w.poses()[TARGET][:3])
    off = site[:2] - brick[:2]                                  # site-to-brick offset as actually held
    dst = np.r_[GOAL_XY + off, site[2]]
    k = max(1, int(np.linalg.norm(dst[:2] - site[:2]) / 0.005))
    qs, seed = [], np.r_[lift, CLOSE]
    for i in range(1, k + 1):
        q, ep = ik(site + (dst - site) * i / k, heading, seed)
        if q is None:
            break
        seed = np.r_[q, CLOSE]; qs.append(seed.copy())
    state["phase"] = "transport"
    servo.path(qs, sec(3.0))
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
    state["phase"] = "release_check"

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
    state["phase"] = "retract"
    g_open = float(servo.cmd[5])                  # keep the post-release-check opening (do not re-close onto the part)
    servo.move(np.r_[up, g_open] if up is not None else servo.cmd, sec(1.2))
    servo.move(np.r_[q0[:5], g_open], sec(2.0))


def main(out):
    t_wall = time.time()
    w, robot, pile, texts, rim = build()
    n = len(texts)
    lim = np.asarray(w.arm_limits())
    opened = lim[5, 0] + float(os.environ.get("OPEN_FRAC", .55)) * (lim[5, 1] - lim[5, 0])
    rec = dict(t=[], q=[], links=[], bodies=[], phase=[])
    state = {"phase": "settle", "next": 0.0}
    depth_max = [0.0]; qtime = [0.0]
    if DIAG_JAW or DIAG_RELEASE:
        w.configure_impulse_ledger()
    jaw_log = []
    rel_log = []

    def release_probe(tag=None):
        """DIAG_RELEASE=1: arm<->target ledger rows (point, normal on target, |Jn|/dt, gap) and the target pose,
        all expressed in the frame of arm link 4 (fixed jaw) as well as world."""
        led = w.impulse_ledger(body_id=TARGET + 1)
        L = led["last_native_interval"] or {}
        F = np.asarray(w.arm_poses()[4], float); RF = quat_rot(F[3:]); pF = F[:3]
        P_ = np.asarray(w.poses()[TARGET], float); RT = quat_rot(P_[3:])
        rows = []
        for pp in L.get("pairs", []):
            ea, eb = pp["a"], pp["b"]
            arm_ep = ea if ea.get("kind") == "arm" else (eb if eb.get("kind") == "arm" else None)
            if arm_ep is None:
                continue
            x = np.asarray(pp["application_point_world_m"], float)
            nrm = np.asarray(pp["normal_world"], float)
            if eb is arm_ep:                       # orient the normal as "on the target" (pointing into it)
                nrm = -nrm
            jn = float(np.linalg.norm(pp["normal_impulse_on_b_world_ns"])) / w.dt
            jt = float(np.linalg.norm(pp["tangent_impulse_on_b_world_ns"])) / w.dt
            rows.append(dict(link=int(arm_ep.get("link_id") if arm_ep.get("link_id") is not None else -1),
                             p_world=x.tolist(), n_world=nrm.tolist(), force_n=jn, tangent_n=jt,
                             producer=pp.get("producer"), speculative=bool(pp.get("speculative")),
                             couple_nm=pp.get("pure_couple_on_b_world_nms"), impulse_ns=pp.get("impulse_on_b_world_ns"),
                             ref_b=pp.get("moment_reference_b_world_m"), mom_b=pp.get("moment_on_b_about_reference_world_nms"),
                             gap_mm=float(pp.get("signed_gap_m", 0.0)) * 1e3,
                             p_finger_mm=((x - pF) @ RF * 1e3).tolist(), n_finger=(nrm @ RF).tolist(),
                             p_part_mm=((x - P_[:3]) @ RT * 1e3).tolist(), n_part=(nrm @ RT).tolist()))
        rel_log.append(dict(t=w.time, phase=tag or state["phase"], grip=float(w.joints()[5]),
                            arm_contacts=[[int(a), int(b), float(d)] for a, b, d in w.current_arm_contacts()
                                          if int(b) == TARGET + 1],
                            part_in_finger_pos_mm=((P_[:3] - pF) @ RF * 1e3).tolist(),
                            part_in_finger_R=(RF.T @ RT).tolist(), part_world=P_.tolist(), finger_world=F.tolist(),
                            part_up_tilt_deg=float(np.degrees(np.arccos(np.clip(RT[2, 2], -1, 1)))),
                            rows=rows, link_names=led.get("link_names")))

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
            d = per.setdefault(int(arm_ep.get("link_id") or -1), [0.0, []]); d[0] += jn; d[1].append(z)
        P_ = w.poses()[TARGET]; R_ = quat_rot(P_[3:]); pts = locs[TARGET] @ R_.T + np.asarray(P_[:3])
        jaw_log.append(dict(t=w.time, phase=state["phase"], grip=float(w.joints()[5]),
                            links={k: (v[0], min(v[1]), max(v[1])) for k, v in per.items()},
                            zlo=float(pts[:, 2].min()), zhi=float(pts[:, 2].max()), zc=float(P_[2])))

    def sample():
        _t = time.perf_counter()
        rec.setdefault("tick_phase", []).append(state["phase"])
        depth_max[0] = max(depth_max[0], float(w.arm_depth()))
        for c in w.current_arm_contacts():
            state.setdefault("acc", set()).add((int(c[0]), int(c[1])))
        if DIAG_JAW and state["phase"] in ("close", "lift"):
            jaw_probe()
        if DIAG_RELEASE and (state["phase"] in ("release", "release_check")
                             or (state["phase"] in ("retract", "rest") and w.time >= state["next"] - 1e-9)):
            release_probe()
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
    hs = [yaw + math.pi / 2, yaw - math.pi / 2, yaw, yaw + math.pi]
    if os.environ.get("HEADING_IDX"):
        hs = [hs[int(os.environ["HEADING_IDX"])]]
    if TILT:
        hs = [TILT["heading"]]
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
        print("  approach/lift dz", dz_above, flush=True)
        if above is not None and dz_above >= 0.015:
            chosen = (heading, contact, at, above, high, lift)
            break
    if chosen is None:
        rep["status"] = "ik_unreachable"
        print(json.dumps(rep)); return
    heading, contact, at, above, high, lift = chosen
    rep["heading_deg"] = math.degrees(heading)
    rep["approach_lift_dz_mm"] = dz_above * 1e3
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
    if DIAG_RELEASE:
        release_probe("final")
        json.dump(rel_log, open(str(out) + ".release.json", "w"))
    np.savez(out, t=np.array(rec["t"]), q=np.stack(rec["q"]), links=np.stack(rec["links"]), bodies=B,
             phase=np.array(rec["phase"]), touch=json.dumps(rec["touch"]), texts=json.dumps(texts),
             cmd=np.stack(servo.cmd_log), tick_phase=np.array(rec["tick_phase"][1:]), target=TARGET, goal=goal, rim=json.dumps(rim),
             result=json.dumps(rep), version=f"legophys {legophys.__version__} (native {nat})")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
