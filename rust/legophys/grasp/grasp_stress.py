"""Grasp-and-hold stress: native legophys SO-101 (robot file) + catalog brick. ENGINE PROBE, not a demonstration.

No MuJoCo: the arm is loaded from rust/legophys/robot/so101.legophys-robot.json and planned with the
native IK (World.arm_ik, the robot_sim.ik algorithm). Slip uses so101.grasp_slip (original coupled.rs metric).

    PYTHONPATH=src python rust/legophys/grasp/grasp_stress.py --part 3003 --xy 0.2 0.05 [--yaw-deg 0]
        [--close -0.17453] [--lift-s 0] [--hold-s 10] [--out report.json]

--close: gripper goal (rad); the range minimum squeezes at the saturated servo torque.
--lift-s: 0 = step goal to the lift pose (servo-limited acceleration); >0 = linear joint ramp over lift_s.
Reports slip (link-4 frame, anchored 1 s after close) total/per phase, hold slip (re-anchored at hold start),
lift slip vectors, lift, max arm penetration, jaw loads, gripper angle after close.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "src")]
import legophys  # noqa: E402
from legophys import robot_file  # noqa: E402
from so101 import grasp_slip  # noqa: E402

ROBOT = REPO / "rust/legophys/robot/so101.legophys-robot.json"
MANIFESTS = Path(__import__("os").environ.get(
    "GRASP_MANIFESTS", "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/manifests"))
TABLE_Z = -0.003


def yaw_q(deg):
    h = math.radians(deg) / 2
    return [math.cos(h), 0., 0., math.sin(h)]


def rel(f, b):
    return grasp_slip._inv_mul(grasp_slip._pose(f), grasp_slip._pose(b))


def run(a):
    w, robot = robot_file.load(a.robot)
    rep = {"record_kind": "ENGINE_PROBE_NOT_DEMONSTRATION", "engine": legophys.__version__,
           "robot_file_sha256": robot.sha256, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}}

    def ff(goal):
        """Command for a desired joint vector. --gravity-ff ("aim high", what a real P-servo teacher/policy does):
        q_cmd = q* + G(q*)/kp on the five arm joints, with G the arm model's own gravity torque at q* and kp the
        servo gain (World.arm_gravity_torque). The gripper (grip force) is commanded as is."""
        g = np.asarray(list(goal), float)
        if a.gravity_ff:
            G, kp = w.arm_gravity_torque([float(x) for x in g])
            g[:5] += np.asarray(G[:5]) / kp
        return [float(x) for x in g]
    lim = np.asarray(w.arm_limits())
    text = (MANIFESTS / f"{a.part}.json").read_text()
    props = legophys.World.from_catalog_part(text, xyz=[0, 0, 1], wxyz=[1, 0, 0, 0]).body_mass_properties()[0]
    lo, hi = (np.asarray(v) for v in props["collision_bounds_m"])
    rep["mass_kg"], rep["bounds_m"] = props["mass_kg"], props["collision_bounds_m"]
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def rotm(q):
        w_, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                         [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                         [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
    h = math.radians(a.tilt_deg) / 2
    if a.lean_box:
        # Tilt about y (top toward +x) and lean on a static box placed on +x.
        q_spawn = grasp_slip._qmul(tuple(yaw_q(a.yaw_deg)), (math.cos(h), 0., math.sin(h), 0.))
    else:
        q_spawn = grasp_slip._qmul(tuple(yaw_q(a.yaw_deg)), (math.cos(h), math.sin(h), 0., 0.))
    zmin = float((corners @ rotm(q_spawn).T)[:, 2].min())
    target = w.add_catalog_part(text, [a.xy[0], a.xy[1], TABLE_Z - zmin + 1e-5 + a.spawn_lift_mm * 1e-3], list(q_spawn)) - 1
    if a.lean_box:
        rc = corners @ rotm(q_spawn).T + [a.xy[0], a.xy[1], TABLE_Z - zmin + 1e-5]
        face_x = float(rc[:, 0].max()) + 1e-4
        bh = np.array([.01, .03, .02])
        rep["lean_box"] = {"center_m": [face_x + bh[0], a.xy[1], TABLE_Z + bh[2]], "half_m": bh.tolist(),
                           "id": w.add_static_box([face_x + float(bh[0]), a.xy[1], TABLE_Z + float(bh[2])], bh.tolist(), [1., 0., 0., 0.], None)}
    if a.pile:
        pile = json.loads((Path(a.pile) / "pile.json").read_text())
        pieces = Path(a.pile).parent / "pieces"
        w, robot = robot_file.load(a.robot)
        pids = []
        for row, pose in list(zip(pile["plan"], pile["final_poses_xyzwxyz"]))[:a.pile_parts]:
            t_ = (pieces / f"{row['part_id']}.json").read_text()
            pids.append((w.add_catalog_part(t_, (np.asarray(pose[:3]) + [a.xy[0], a.xy[1], 0.]).tolist(), pose[3:]) - 1, t_))
        w.control(ff(w.joints()))
        w.step(round(a.pile_settle_s / w.dt))
        P = np.asarray(w.poses())
        target, text = max(pids, key=lambda it: P[it[0]][2])
        props = legophys.World.from_catalog_part(text, xyz=[0, 0, 1], wxyz=[1, 0, 0, 0]).body_mass_properties()[0]
        lo, hi = (np.asarray(v) for v in props["collision_bounds_m"])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        rep["pile_target"] = {"body_index": target, "part": json.loads(text).get("part_id", ""), "mass_kg": props["mass_kg"]}
    support = None
    if a.stack:
        sx, sy = a.xy[0], a.xy[1] + a.transport_mm * 1e-3
        support = w.add_catalog_part(text, [sx, sy, TABLE_Z - lo[2] + 1e-5], yaw_q(a.yaw_deg)) - 1
    q0 = np.asarray(w.joints())
    w.control(ff(q0))
    w.step(round(a.settle_s / w.dt))
    pose_t = np.asarray(w.poses()[target])
    wc = corners @ rotm(pose_t[3:]).T + pose_t[:3]
    rep["target_settled"] = {"xyz_m": pose_t[:3].tolist(), "wxyz": pose_t[3:].tolist(),
                             "world_aabb_m": [wc.min(0).tolist(), wc.max(0).tolist()]}
    p = np.r_[(wc.min(0) + wc.max(0))[:2] / 2, pose_t[2]]
    top = float(wc.max(0)[2])
    wlo, whi = wc.min(0) - np.r_[p[:2], 0], wc.max(0) - np.r_[p[:2], 0]
    opened = lim[5, 0] + .55 * (lim[5, 1] - lim[5, 0])

    def ik(pos, heading, seed):
        q, ep, er, ok = robot.ik(w, "grasp", pos, heading, seed=list(seed))
        return (np.asarray(q[:5]) if ok else None), ep
    for heading in (math.radians(a.yaw_deg) + math.pi / 2 + a.heading_offset,
                    math.radians(a.yaw_deg) - math.pi / 2 + a.heading_offset):
        # Fixed jaw tip spheres reach gripper x = -0.00735 from the grasp site: shift the site so the
        # open fixed jaw clears the brick's -x face by --clearance.
        gx = np.array([math.cos(heading), math.sin(heading), 0.])
        half = float(np.abs(gx[:2]) @ np.maximum(np.abs(wlo[:2]), np.abs(whi[:2])))
        contact = np.r_[p[:2] - gx[:2] * (half + a.clearance - 0.00735), top + .0024 + a.grip_dz]
        at, e2 = ik(contact, heading, q0)
        seed = q0 if at is None else np.r_[at, q0[5]]
        above, e1 = ik(contact + [0, 0, .05], heading, seed)
        lift, e3 = ik(contact + [0, 0, a.lift_dz], heading, seed)
        if at is not None and above is not None and lift is not None:
            break
    rep["ik_residual_m"], rep["heading_rad"] = [e1, e2, e3], heading
    if at is None or above is None or lift is None:
        rep["status"] = "ik_unreachable"
        return rep
    times, link4, body, depth, phase = [], [], [], [], []
    trace = []
    place_goal_xy = []
    rep["jaw_trace"] = trace
    ledger = bool(int(__import__("os").environ.get("GRASP_LEDGER", "0")))
    if ledger:
        w.configure_impulse_ledger(True)

    def go(goal, seconds, name, sample=True):
        w.control(ff(goal))
        if support is not None and name in ("transport_settle", "place", "release", "retract"):
            rep.setdefault("support_track", []).append(
                {"phase_start": name, "t": w.time, "support_xyz_mm": [x * 1e3 for x in w.poses()[support][:3]],
                 "target_xyz_mm": [x * 1e3 for x in w.poses()[target][:3]]})
        for _ in range(int(round(seconds / w.dt))):
            w.step(1)
            depth.append(float(w.arm_depth()))
            if sample:
                times.append(w.time); link4.append(w.arm_poses()[4]); body.append(w.poses()[target]); phase.append(name)
                if name == "place" and place_goal_xy:
                    exc = float(np.linalg.norm(np.asarray(w.poses()[target][:2]) - place_goal_xy[0]) * 1e3)
                    rep["place_max_lateral_excursion_mm"] = max(rep.get("place_max_lateral_excursion_mm", 0.), exc)
                if name == "lift" and len(trace) < 600:
                    led = w.impulse_ledger(target + 1) if ledger else None
                    corr = {}
                    for c in ((led or {}).get("last_native_interval") or {}).get("pose_corrections", []):
                        v = corr.setdefault(c["producer"], [0., 0., 0.])
                        for k in range(3):
                            v[k] += c["com_translation_world_m"][k]
                    l4 = grasp_slip._pose(link4[-1])
                    rows = []
                    for p in ((led or {}).get("last_native_interval") or {}).get("pairs", []):
                        ends = (p["a"], p["b"])
                        links = [e.get("link_id") for e in ends if e.get("link_id") is not None]
                        if links and any(e.get("body_id") == target + 1 for e in ends) and p.get("phase") == "solver_final":
                            nrm = sum(x * x for x in p["normal_impulse_on_b_world_ns"]) ** .5
                            tan = sum(x * x for x in p["tangent_impulse_on_b_world_ns"]) ** .5
                            rows.append([links[0], bool(p["speculative"]), p["signed_gap_m"], nrm, tan, p.get("producer")])
                    corr_l4 = {k: [float(x) for x in grasp_slip._rotate(grasp_slip._qconj(l4[1]), v)] for k, v in corr.items()}
                    trace.append({"t": round(w.time, 4), "phase": name, "q5": w.joints()[5], "dq5": w.joint_velocities()[5],
                                  "arm_contacts": [list(c) for c in w.current_arm_contacts()],
                                  "jaw_loads": list(w.jaw_loads(target + 1)),
                                  "pose_corrections_link4_m": corr_l4, "jaw_rows": rows,
                                  "brick_in_link4_m": [float(x) for x in rel(link4[-1], body[-1])[0]]})
    high, _ = ik(contact + [0, 0, .12], heading, np.r_[above, q0[5]])
    if high is not None:
        go(np.r_[high, opened], 1.5, "raise", False)
    go(np.r_[above, opened], 1.5, "approach", False)
    go(np.r_[at, opened], 1.5, "descend", False)
    site = robot.site_pose(w, "grasp", w.joints())
    rep["after_descend"] = {"joint_err_rad": (np.asarray(w.joints())[:5] - at).tolist(), "site_fk_m": site[:3],
                            "contact_goal_m": contact.tolist(), "brick_xyz": list(w.poses()[target][:3]),
                            "arm_contacts": len(w.current_arm_contacts())}
    go(np.r_[at, a.close], 1.0, "close", False)
    z0 = float(w.poses()[target][2])
    rep["gripper_q_after_close"] = float(w.joints()[5])
    rep["arm_contacts_after_close"] = [list(c) for c in w.current_arm_contacts()][:12]
    if __import__("os").environ.get("GRASP_DUMP_CLOSE"):
        Path(__import__("os").environ["GRASP_DUMP_CLOSE"]).write_text(json.dumps({
            "q": list(map(float, w.joints())), "brick_pose": list(map(float, w.poses()[target])),
            "arm_poses": [list(map(float, p)) for p in w.arm_poses()], "part": a.part}))
    anchor = w.time
    go(np.r_[at, a.close], .5, "settle_grip")
    if a.lift_s > 0:
        n = max(1, int(round(a.lift_s / w.dt / 10)))
        for k in range(1, n + 1):
            go(np.r_[at + (lift - at) * k / n, a.close], a.lift_s / n, "lift")
        go(np.r_[lift, a.close], 0.5, "lift")
    else:
        go(np.r_[lift, a.close], 2.0, "lift")
    try:
        rep["jaw_loads_after_lift"] = w.jaw_loads(target + 1)
    except Exception as e:
        rep["jaw_loads_after_lift"] = repr(e)[:160]
    go(np.r_[lift, a.close], a.hold_s, "hold")
    if a.transport_mm != 0:
        dst = contact + [0., a.transport_mm * 1e-3, a.lift_dz]
        src = contact + [0., 0., a.lift_dz]
        n = max(1, int(abs(a.transport_mm) / 5))
        seed_t, qs = np.r_[lift, a.close], []
        for k in range(1, n + 1):
            q, ep, er, ok = robot.ik(w, "grasp", (src + (dst - src) * k / n).tolist(), heading, seed=list(seed_t))
            if not ok:
                rep["transport_status"] = "ik_unreachable"
                break
            seed_t = np.r_[q[:5], a.close]
            qs.append(seed_t.copy())
        seg = 5e-3 / (a.transport_speed_mm_s * 1e-3)
        for q in qs:
            go(q, seg, "transport")
        go(qs[-1] if qs else np.r_[lift, a.close], 0.5, "transport_settle")
        place_dz = -lo[2] + a.place_extra_mm * 1e-3 if a.stack else 0.
        if support is not None and a.place_correct:
            err_xy = np.asarray(w.poses()[target][:2]) - np.asarray(w.poses()[support][:2])
            rep["place_correction_mm"] = (err_xy * 1e3).tolist()   # origin error (what fixture replays re-measure)
            if getattr(a, "place_correct_pose", not getattr(a, "place_correct_origin", False)):
                # Full held pose (coordinator): the part seats by its BOTTOM (tube/wall frame), so align the
                # bottom-centre of the held part - origin + R_held (0, 0, lo_z), which moves with the tilt in the
                # grip - over the support's top-centre, and turn the wrist heading by the held-vs-support yaw.
                tp, sp = np.asarray(w.poses()[target]), np.asarray(w.poses()[support])
                bottom = tp[:3] + np.asarray(grasp_slip._rotate(grasp_slip._qnorm(tuple(tp[3:])), (0., 0., float(lo[2]))))
                err_xy = bottom[:2] - sp[:2]
                def yaw(q):
                    x = grasp_slip._rotate(grasp_slip._qnorm(tuple(q)), (1., 0., 0.)); return math.atan2(x[1], x[0])
                dyaw = (yaw(tp[3:]) - yaw(sp[3:]) + math.pi / 4) % (math.pi / 2) - math.pi / 4   # 2x2: 90 deg symmetric
                heading = heading - dyaw
                rep["place_correction_yaw_deg"] = math.degrees(dyaw)
                rep["place_correction_pose_mm"] = (err_xy * 1e3).tolist()
            dst = dst - np.r_[err_xy, 0.]
        place_pos = dst - [0, 0, a.lift_dz - place_dz]
        place_goal_xy.append(np.asarray(w.poses()[target][:2]) + (place_pos[:2] - (np.asarray(robot.site_pose(w, "grasp", w.joints())[:2]))))
        # Cartesian descent: IK every 2 mm, 50 mm/s, then the last 10 mm at 20 mm/s (>= 0.5 s).
        seed_p, total = np.r_[seed_t[:5], a.close], float(dst[2] - place_pos[2])
        zs = [z for z in np.arange(dst[2] - .002, place_pos[2] + .010, -.002)] + \
             list(np.arange(min(dst[2] - .002, place_pos[2] + .010), place_pos[2], -.0005)) + [place_pos[2]]
        zprev = float(dst[2])
        rep["place_stop"] = None
        checks = sorted((place_pos[2] + h for h in (0.006, 0.004, 0.0025)), reverse=True) if a.descent_correct else []
        rep["descent_correct"] = []

        def held_err():
            # Held part's bottom-centre vs the support's top-centre (as --place-correct-pose measures it).
            tp, sp = np.asarray(w.poses()[target]), np.asarray(w.poses()[support])
            bottom = tp[:3] + np.asarray(grasp_slip._rotate(grasp_slip._qnorm(tuple(tp[3:])), (0., 0., float(lo[2]))))
            return bottom[:2] - sp[:2]
        for zc in zs:
            q, ep, er, ok = robot.ik(w, "grasp", [float(place_pos[0]), float(place_pos[1]), float(zc)], heading, seed=list(seed_p))
            seed_p = np.r_[q[:5], a.close]
            go(seed_p, max(zprev - float(zc), 1e-4) / (0.02 if zc - place_pos[2] < .010 else 0.05), "place")
            zprev = float(zc)
            if checks and support is not None and zc <= checks[0]:
                # Closed-loop descent (coordinator, measured servo): the joints rest anywhere in their +-f/kp
                # static-friction band (~2 mm at the wrist), so re-measure at 6/4/2.5 mm above the seat and re-command
                # until the held part is inside the stud lead-in (0.15 mm). Corrections accumulate (integral action:
                # a stuck joint moves once kp x the accumulated command offset exceeds its dry friction).
                checks.pop(0)
                for it in range(8):
                    go(seed_p, 0.2, "place")
                    # Correct only while clear of the studs: the friction band can leave the held brick ~1 mm below
                    # the commanded checkpoint, i.e. resting on the stud tops, and a lateral re-command then drags the
                    # support through brick-on-stud friction (0.4 mm push, stack_push_probe.py segs 75-77). Raise
                    # the command (integral) until the measured clearance above the stud tops is >= 0.5 mm.
                    for _ in range(10):
                        tp, sp = np.asarray(w.poses()[target]), np.asarray(w.poses()[support])
                        clear = float(tp[2] - sp[2]) - (-float(lo[2]) + 0.0016)
                        if clear >= 5e-4:
                            break
                        zc = float(zc) + 5e-4
                        q, ep, er, ok = robot.ik(w, "grasp", [float(place_pos[0]), float(place_pos[1]), zc], heading,
                                                 seed=list(seed_p))
                        seed_p = np.r_[q[:5], a.close]
                        go(seed_p, 0.2, "place")
                    e = held_err()
                    rep["descent_correct"].append({"z_above_seat_mm": float((zc - place_pos[2]) * 1e3), "iter": it,
                                                   "clear_mm": clear * 1e3, "err_mm": (e * 1e3).tolist()})
                    if float(np.linalg.norm(e)) <= 1.5e-4:
                        break
                    place_pos = place_pos - np.r_[e, 0.]
                    q, ep, er, ok = robot.ik(w, "grasp", [float(place_pos[0]), float(place_pos[1]), float(zc)], heading,
                                             seed=list(seed_p))
                    seed_p = np.r_[q[:5], a.close]
                if a.place_release and not checks:
                    # (a) release-then-settle (coordinator): open over the studs once the last checkpoint is inside the
                    # lead-in; the free brick self-centres and seats (A2). Judged after the settle below.
                    rep["place_release"] = {"z_above_seat_mm": float((zc - place_pos[2]) * 1e3),
                                            "err_mm": (held_err() * 1e3).tolist()}
                    break
            touch = support is not None and any({x, y} == {target + 1, support + 1} and g <= 1e-5 for x, y, g in w.current_contacts())
            if touch and not a.place_press:
                # Contact-stop (a real controller): hold the measured arm pose instead of pressing to seat depth.
                seed_p = np.r_[np.asarray(w.joints())[:5], a.close]
                rep["place_stop"] = {"t": w.time, "commanded_z_m": float(zc), "remaining_mm": float((zc - place_pos[2]) * 1e3)}
                break
        go(seed_p, 0.5, "place")
        if a.press_force > 0 and support is not None and not a.place_release:
            # (b) z-integral press (coordinator): lower the commanded seat height 0.1 mm per 20 ms until the vertical
            # force the held brick exerts on the support (impulse ledger: summed normal impulses held<->support over
            # one tick / dt) reaches --press-force, or --press-time-s runs out. Force trace recorded.
            w.configure_impulse_ledger(True)
            zc, t_end, trace_f, reached = float(place_pos[2]), w.time + a.press_time_s, [], None
            while w.time < t_end:
                go(seed_p, 0.02, "place")
                led = (w.impulse_ledger(support + 1) or {}).get("last_native_interval") or {}
                fz = 0.0
                for r in led.get("pairs", []):
                    ids = {r["a"].get("body_id"), r["b"].get("body_id")}
                    if ids == {target + 1, support + 1}:
                        s = 1. if r["b"].get("body_id") == support + 1 else -1.
                        fz += -s * r["impulse_on_b_world_ns"][2] / led["dt_s"]     # downward push on the support
                trace_f.append([round(w.time, 3), round(float(zc - place_pos[2]) * 1e3, 2), round(fz, 3)])
                if fz >= a.press_force:
                    reached = w.time
                    break
                zc -= 1e-4
                q, ep, er, ok = robot.ik(w, "grasp", [float(place_pos[0]), float(place_pos[1]), zc], heading, seed=list(seed_p))
                seed_p = np.r_[q[:5], a.close]
            w.configure_impulse_ledger(False)
            rep["press"] = {"target_N": a.press_force, "time_limit_s": a.press_time_s, "reached_at_s": reached,
                            "final_command_below_seat_mm": float((place_pos[2] - zc) * 1e3), "trace_t_dz_mm_F_N": trace_f[::5]}
            go(seed_p, 0.3, "place")
        down = seed_p
        go(np.r_[down[:5], opened], 1.0, "release")
        # Post-release check (coordinator / impacts s73): the part must have left the arm before the retract.
        import release_check

        def _ik_site(pos, seed6):
            q_, ep_, er_, ok_ = robot.ik(w, "grasp", [float(x) for x in pos], heading, seed=list(map(float, seed6)))
            return np.asarray(q_[:5]) if ok_ else None
        rc, after = release_check.release_clear(
            w, target, lambda q6, s: go(q6, s, "release"), _ik_site,
            lambda: robot.site_pose(w, "grasp", w.joints())[:3], np.r_[down[:5], opened], float(lim[5, 1]))
        rep["release_check"] = rc
        down = np.r_[after[:5], down[5]] if rc["outcome"] != "clear" else down
        up, *_ = robot.ik(w, "grasp", dst.tolist(), heading, seed=list(np.r_[down[:5], opened]))
        go(np.r_[up[:5], opened], 1.0, "retract")
        w.step(round(1. / w.dt))
        fp = np.asarray(w.poses()[target])
        want = np.r_[p[:2] + [0., a.transport_mm * 1e-3]]
        zax = grasp_slip._rotate(grasp_slip._qnorm(tuple(fp[3:])), (0., 0., 1.))
        rep["place"] = {"xy_error_mm": float(np.linalg.norm(fp[:2] - want) * 1e3), "z_mm": float(fp[2] * 1e3),
                        "tilt_deg": math.degrees(math.acos(max(-1., min(1., zax[2])))),
                        "speed_after_m_s": float(np.linalg.norm(w.velocities()[target][:3]))}
        if support is not None:
            sp_ = np.asarray(w.poses()[support])
            rel_s = grasp_slip._inv_mul(grasp_slip._pose(sp_), grasp_slip._pose(fp))
            rep["stack"] = {"rel_xyz_mm": [x * 1e3 for x in rel_s[0]], "expected_rel_z_mm": -lo[2] * 1e3,
                            "seat_z_error_mm": (rel_s[0][2] + lo[2]) * 1e3,
                            "xy_offset_mm": math.hypot(rel_s[0][0], rel_s[0][1]) * 1e3,
                            "rel_tilt_deg": math.degrees(2 * math.acos(min(1., math.sqrt(rel_s[1][0] ** 2 + rel_s[1][3] ** 2)))),
                            "support_drift_mm": float(np.linalg.norm(sp_[:3] - np.array([a.xy[0], a.xy[1] + a.transport_mm * 1e-3, sp_[2]])) * 1e3)}
            # release stability: 2 s more, top must not move
            f0 = np.asarray(w.poses()[target][:3]); w.step(round(2. / w.dt))
            rep["stack"]["post_release_2s_drift_mm"] = float(np.linalg.norm(np.asarray(w.poses()[target][:3]) - f0) * 1e3)
    slip = grasp_slip.grasp_slip_m(times, link4, body, anchor_time_s=anchor)
    if __import__("os").environ.get("GRASP_TRAJ_OUT"):
        json.dump({"dt": w.dt, "table_z": TABLE_Z, "bounds_m": rep["bounds_m"], "mass_kg": rep["mass_kg"],
                   "support_spawn": [a.xy[0], a.xy[1] + a.transport_mm * 1e-3, TABLE_Z - float(lo[2]) + 1e-5] if support is not None else None,
                   "yaw_deg": a.yaw_deg, "t": times, "phase": phase, "target_pose": [list(map(float, b)) for b in body]},
                  open(__import__("os").environ["GRASP_TRAJ_OUT"], "w"))
    held, hold0, curve, lift_vec, h0 = None, None, [], [], None
    for t, f, b, ph in zip(times, link4, body, phase):
        r = rel(f, b)
        held = held or r
        if ph == "hold" and hold0 is None:
            hold0 = r
        curve.append((t, ph, float(np.linalg.norm(grasp_slip._inv_mul(held, r)[0])),
                      float(np.linalg.norm(grasp_slip._inv_mul(hold0, r)[0])) if hold0 else 0.))
        if ph in ("settle_grip", "lift"):
            h0 = h0 or r
            d = grasp_slip._inv_mul(h0, r)
            lift_vec.append((round(t, 4), ph, [float(x) for x in d[0]], 2 * math.acos(min(1., abs(d[1][0])))))
    hold = [c for c in curve if c[1] == "hold"]
    lift_m = float(w.poses()[target][2]) - z0
    rep.update(status="ran", lift_m=lift_m, slip_total_m=slip,
               slip_per_phase_max_m={ph: max(c[2] for c in curve if c[1] == ph) for ph in dict.fromkeys(phase)},
               hold_slip_m=max(c[3] for c in hold),
               hold_slip_rate_m_per_s=(hold[-1][3] - hold[0][3]) / max(1e-9, hold[-1][0] - hold[0][0]),
               hold_curve_1hz=[(round(c[0], 3), c[3]) for c in hold[::max(1, round(1 / w.dt))]],
               lift_slip_vec_50hz_link4_m=lift_vec[::10],
               arm_depth_max_m=max(depth), grade=grasp_slip.grade(lift_m, slip, max(depth)))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", type=Path, default=ROBOT)
    ap.add_argument("--part", default="3003")
    ap.add_argument("--yaw-deg", type=float, default=0.)
    ap.add_argument("--close", type=float, default=-0.17453)
    ap.add_argument("--grip-dz", type=float, default=0.0)
    ap.add_argument("--lift-dz", type=float, default=0.06)
    ap.add_argument("--pile", help="pile dir (pile.json + ../pieces): grasp its highest part instead of a spawned brick")
    ap.add_argument("--pile-parts", type=int, default=30)
    ap.add_argument("--pile-settle-s", type=float, default=1.0)
    ap.add_argument("--lean-box", action="store_true", help="tilt about y and lean on a static box (needs add_static_box)")
    ap.add_argument("--tilt-deg", type=float, default=0.)
    ap.add_argument("--spawn-lift-mm", type=float, default=0.)
    ap.add_argument("--settle-s", type=float, default=0.5)
    ap.add_argument("--place-press", action="store_true", help="stress: keep commanding seat depth after held-support contact (~50 N servo press)")
    ap.add_argument("--stack", action="store_true", help="place onto a second identical part at the transport destination")
    ap.add_argument("--place-correct", action="store_true", help="shift the place goal by the measured brick-vs-support xy error")
    ap.add_argument("--place-correct-pose", action="store_true", help="(default with --place-correct; kept for old command lines)")
    ap.add_argument("--place-correct-origin", action="store_true", help="legacy: correct by the held part's ORIGIN xy only (ignores its tilt and yaw in the grip)")
    ap.add_argument("--place-extra-mm", type=float, default=0.)
    ap.add_argument("--gravity-ff", action="store_true",
                    help="controller gravity feedforward: command q* + G(q*)/kp (measured P-servo sags G/kp otherwise)")
    ap.add_argument("--descent-correct", action="store_true",
                    help="closed-loop place descent: re-measure held-vs-support at 6/4/2.5 mm above the seat and "
                         "re-command (integral) until inside the 0.15 mm stud lead-in")
    ap.add_argument("--place-release", action="store_true",
                    help="with --descent-correct: open the jaws over the studs after the last checkpoint (release-then-settle)")
    ap.add_argument("--press-force", type=float, default=0.,
                    help="z-integral press to this vertical held->support force (N, from contact impulses); 0 = off")
    ap.add_argument("--press-time-s", type=float, default=3.0)
    ap.add_argument("--transport-mm", type=float, default=0.)
    ap.add_argument("--transport-speed-mm-s", type=float, default=300.)
    ap.add_argument("--lift-s", type=float, default=0.)
    ap.add_argument("--clearance", type=float, default=0.001)
    ap.add_argument("--heading-offset", type=float, default=0.)
    ap.add_argument("--hold-s", type=float, default=10.)
    ap.add_argument("--xy", type=float, nargs=2, default=[.2, .05])
    ap.add_argument("--out")
    a = ap.parse_args()
    # Full-pose place correction is the default (coordinator): the held part seats by its bottom, which moves with
    # its tilt and yaw in the grip; --place-correct-origin restores the origin-only correction.
    a.place_correct_pose = not a.place_correct_origin
    t0 = time.time()
    r = run(a)
    r["wall_s"] = time.time() - t0
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("hold_curve_1hz", "lift_slip_vec_50hz_link4_m")}, indent=1))
