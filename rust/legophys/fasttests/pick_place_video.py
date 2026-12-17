"""Pick-and-place video: fasttests scene stack_place_3003_on_3003 (scenes._stack_place, stop_on_contact=True) replayed on
the installed legophys, recording the arm joints + link poses and every body pose every 1/30 s of sim time.
MuJoCo is used ONLY as a kinematics/raster utility (mj_kinematics + offscreen render of the fixture's compiled MJCF arm
with the engine's joint angles; bricks as mocap bodies from their manifest collision shapes). No MuJoCo dynamics.
usage (fasttests dir):
  pick_place_video.py record OUT.npz          (legophys on PYTHONPATH)
  MUJOCO_GL=egl pick_place_video.py render OUT.npz RAW_DIR [--size 640x480]
then: python3 pick_place_apng.py RAW_DIR OUT.png
Magenta box: oriented bounding box of the TARGET brick (the picked 3003). Green box: the TARGET LOCATION (the picked
brick resting on the support 3003's studs, rel z 11.2 mm, from the support's initial pose)."""
import json, math, os, sys
sys.path.insert(0, ".")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FX = os.path.join(HERE, "fixtures", "stack_place_3003_press.json")
SEAT_Z = 0.0096
STOP_BLEND = 40   # ticks (20 ms at 0.5 ms): quintic Hermite from the descent command (pos/vel/acc) to the measured
                  # pose on contact; short so the carried-over approach velocity overshoots by < ~1e-3 rad
sys.path.insert(0, os.path.join(HERE, "..", "grasp"))
from smooth_servo import SmoothServo, phases, jerk_stats
GOAL_Z = 0.0112   # drawn target: the 3003 resting on the support's studs (no press; the scene's accepted rest pose)


def quat_rot(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])


def record(out, smooth=False):
    """scenes._stack_place(stop_on_contact=True) control logic; run() steps one tick at a time to sample.
    smooth=True plays the same logic through grasp/smooth_servo.py (min-jerk phases, no goal steps)."""
    import legophys
    fx = json.load(open(FX))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
    top, sup = ids
    s0 = np.asarray(fx["parts"][1]["xyz"])
    P_init = np.asarray(w.poses())
    drift = 0.0
    sch = fx["schedule"]
    rel_idx = next(i for i in range(len(sch) - 1, 0, -1) if sch[i][0][5] < -0.17)
    hold_i = rel_idx
    pause_i = max(i for i in range(hold_i) if sch[i][1] >= 1000)
    stop_at = None
    calls = {c["segment"]: c for c in fx.get("ik_calls", []) if c["segment"] > pause_i}
    live_ik = hasattr(w, "arm_ik") and bool(calls) and fx.get("place_correction_mm") is not None
    delta, seed = np.zeros(2), None
    rec = dict(t=[], q=[], links=[], bodies=[])
    next_t = [0.0]

    def sample():
        rec["t"].append(w.time); rec["q"].append(np.asarray(w.joints(), float))
        rec["links"].append(np.asarray(w.arm_poses(), float)); rec["bodies"].append(np.asarray(w.poses(), float))

    sample(); next_t[0] = 1 / 30

    def goal_for(i, g):
        nonlocal seed
        if not (live_ik and i in calls):
            return g
        c = calls[i]
        pos = list(c["args"][0]); pos[0] -= delta[0]; pos[1] -= delta[1]
        sd = seed if seed is not None else c["args"][2]
        q = w.arm_ik(pos, c["args"][1], list(map(float, sd)), *c["args"][3:], **c["kw"])[0]
        seed = list(q[:5]) + [g[5]]
        return seed

    cmd_log, joint_log = [], []
    cur_cmd = [np.asarray(sch[0][0], float)]

    def after_tick(k=None, ticks=None):
        nonlocal drift
        cmd_log.append(cur_cmd[0].copy()); joint_log.append(np.asarray(w.joints(), float))
        if w.time >= next_t[0] - 1e-9:
            sample(); next_t[0] += 1 / 30
        if len(cmd_log) % 20 == 0:
            drift = max(drift, float(np.linalg.norm(np.asarray(w.poses()[sup][:3]) - s0)))

    def run(g, ticks):
        cur_cmd[0] = np.asarray(g, float)
        w.control(list(map(float, g)))
        for _k in range(ticks):
            w.step(1)
            after_tick()

    def touching(_w=None):
        return any({a, b} == {top + 1, sup + 1} and gap <= 1e-5 for a, b, gap in w.current_contacts())
    stop_pose = None
    if not smooth:
        for i, (g, ticks) in enumerate(sch):
            if stop_at is not None and i <= hold_i:
                continue
            if i == pause_i + 1 and live_ik:
                P_ = np.asarray(w.poses())
                corr_live = (P_[top][:2] - P_[sup][:2])
                delta = corr_live - np.asarray(fx["place_correction_mm"]) * 1e-3
            if stop_at is not None and i == hold_i + 1:
                g = list(stop_pose[:5]) + [g[5]]
            elif i > pause_i:
                g = goal_for(i, g)
                if live_ik and i not in calls and seed is not None and i in (hold_i, hold_i + 1):
                    g = list(seed[:5]) + [sch[i][0][5]]
            run(g, ticks)
            if stop_at is None and pause_i < i < hold_i:
                if touching():
                    stop_at = i
                    stop_pose = list(w.joints()[:5]) + [g[5]]
                    run(stop_pose, sch[hold_i][1])
    else:
        # Same control semantics, every goal change is a min-jerk phase (grasp/smooth_servo.py). Waypoint chains with a
        # continuing direction are one phase; contact is checked every tick during the place descent; on contact the
        # command blends (quintic, STOP_BLEND ticks) to the measured pose instead of stepping to it.
        servo = SmoothServo(w, q0=sch[0][0])
        servo.on_tick = lambda: (cur_cmd.__setitem__(0, servo.cmd), after_tick())
        for ph in phases(sch):
            seg = ph[-1] if ph[0] in ("start", "hold") else ph[3]
            if stop_at is not None and seg[-1] <= hold_i:
                continue
            if seg[0] == pause_i + 1 and live_ik:
                P_ = np.asarray(w.poses())
                corr_live = (P_[top][:2] - P_[sup][:2])
                delta = corr_live - np.asarray(fx["place_correction_mm"]) * 1e-3
            if ph[0] == "start":
                servo.hold(ph[2]); continue
            if ph[0] == "hold":
                servo.hold(ph[1]); continue
            goals = []
            for i in seg:
                g = sch[i][0]
                if stop_at is not None and i == hold_i + 1:
                    g = list(stop_pose[:5]) + [g[5]]
                elif i > pause_i:
                    g = goal_for(i, g)
                goals.append(g)
            descent = pause_i < seg[0] < hold_i
            k = servo.path(goals, ph[2], stop=touching if (descent and stop_at is None) else None)
            if k is not None:
                stop_at = seg[0]
                stop_pose = list(w.joints()[:5]) + [goals[-1][5]]
                servo.stop_to(stop_pose, STOP_BLEND)
                servo.hold(sch[hold_i][1] - STOP_BLEND)
    P = np.asarray(w.poses())
    final_xy = float(np.linalg.norm(P[sup][:2] - s0[:2]))
    Rs = quat_rot(P[sup][3:])
    rel = Rs.T @ (P[top][:3] - P[sup][:3])
    tilt = math.degrees(math.acos(min(1.0, abs(float(quat_rot(P[top][3:])[:, 2] @ Rs[:, 2])))))
    seated = bool(min(abs(rel[2] - 0.0096), abs(rel[2] - 0.0112)) <= 5e-4 and float(np.hypot(rel[0], rel[1])) <= 2e-3 and tilt <= 1.0)
    lifted = float(max(b[top][2] for b in rec["bodies"]) - P_init[top][2])
    res = dict(passed=bool(final_xy * 1e3 <= 0.1 and seated), support_final_xy_mm=final_xy * 1e3, support_max_3d_transient_mm=drift * 1e3,
               rel_xyz_mm=(rel * 1e3).round(3).tolist(), tilt_deg=tilt, top_seated=seated, stopped_at_segment=stop_at,
               live_place_correct=live_ik, max_lift_mm=lifted * 1e3, sim_s=w.time)
    C, Q = np.stack(cmd_log), np.stack(joint_log)
    jc, tc = jerk_stats(C, w.dt, 1)
    jq1, tq1 = jerk_stats(Q, w.dt, 1)
    jq10, tq10 = jerk_stats(Q, w.dt, 10)
    jq60, tq60 = jerk_stats(Q, w.dt, 60)
    res.update(mode="smooth" if smooth else "captured",
               max_goal_step_rad=float(np.abs(np.diff(C, axis=0)).max()),
               peak_cmd_jerk_rad_s3=[float(x) for x in jc], peak_cmd_jerk_tick=tc,
               peak_joint_jerk_rad_s3_dt=[float(x) for x in jq1], peak_joint_jerk_tick_dt=tq1,
               peak_joint_jerk_rad_s3_5ms=[float(x) for x in jq10], peak_joint_jerk_tick_5ms=tq10,
               peak_joint_jerk_rad_s3_30ms=[float(x) for x in jq60], peak_joint_jerk_tick_30ms=tq60)
    import hashlib
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    ver = getattr(legophys, "__version__", "?")
    # target location: top brick seated on the support's INITIAL pose (rel z 9.6 mm), support's orientation
    goal = np.r_[P_init[sup][:3] + quat_rot(P_init[sup][3:]) @ np.array([0, 0, SEAT_Z]), P_init[sup][3:]]
    np.savez(out, t=np.array(rec["t"]), q=np.stack(rec["q"]), links=np.stack(rec["links"]), bodies=np.stack(rec["bodies"]),
             manifests=json.dumps([p["manifest"] for p in fx["parts"]]), top=top, sup=sup, goal=goal,
             result=json.dumps(res), version=f"legophys {ver} (native {nat})", mode=res["mode"],
             cmd=C.astype(np.float32), joints=Q.astype(np.float32))
    print("version", ver, "native", nat, "frames", len(rec["t"]), json.dumps(res))


def render(npz, raw, size):
    import mujoco
    d = np.load(npz, allow_pickle=True)
    fx = json.load(open(FX))
    W, H = map(int, size.split("x"))
    mans = json.loads(str(d["manifests"])); top, sup = int(d["top"]), int(d["sup"])

    def q(v):
        return " ".join(f"{x:.9g}" for x in np.ravel(v))
    assets, bodies, lo, hi = [], [], {}, {}
    for i, man in enumerate(mans):
        rgba = "0.85 0.15 0.15 1" if i == top else "0.25 0.45 0.85 1"
        geoms, pts = [], []
        for k, s in enumerate(man["shapes"]):
            pos, quat = np.asarray(s["pose"]["xyz"], float), np.asarray(s["pose"]["quat"], float)
            Rk = quat_rot(quat)
            if s["kind"] == "box":
                he = np.asarray(s["half_extents_m"], float)
                geoms.append(f'<geom type="box" size="{q(he)}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ (he * np.array(c)) for c in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)]
            elif s["kind"] in ("cylinder", "annular_tube"):
                rr = s["radius_m"] if s["kind"] == "cylinder" else s["outer_radius_m"]; hl = s["half_length_m"]
                geoms.append(f'<geom type="cylinder" size="{rr} {hl}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ np.array([x, y, z]) for x in (-rr, rr) for y in (-rr, rr) for z in (-hl, hl)]
            elif s["kind"] == "convex_hull":
                name = f"m{i}_{k}"
                V = np.asarray(s["vertices_m"], float).reshape(-1, 3)
                assets.append(f'<mesh name="{name}" vertex="{q(V)}"/>')
                geoms.append(f'<geom type="mesh" mesh="{name}" pos="{q(pos)}" quat="{q(quat)}" rgba="{rgba}" contype="0" conaffinity="0"/>')
                pts += [pos + Rk @ v for v in V]
        pts = np.asarray(pts); lo[i], hi[i] = pts.min(0), pts.max(0)
        bodies.append(f'<body name="brick{i}" mocap="true">{"".join(geoms)}</body>')
    xml = fx["compiled"]["xml"]
    k = xml.rfind("</worldbody>")
    xml = xml[:k] + '<light pos="0.2 0 0.6" dir="0 0 -1" diffuse="0.6 0.6 0.6"/>' + "".join(bodies) + xml[k:]
    if assets:
        k = xml.find("</asset>")
        xml = xml[:k] + "".join(assets) + xml[k:]
    m = mujoco.MjModel.from_xml_string(xml)
    for nm in ("goal_left", "goal_right", "obstacle_box"):        # fixture markers unrelated to this task: hide
        bid = m.body(nm).id
        for gi in range(m.ngeom):
            if m.geom_bodyid[gi] == bid:
                m.geom_rgba[gi][3] = 0.0
    m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
    data = mujoco.MjData(m)
    r = mujoco.Renderer(m, H, W)
    jid = [m.joint(n).qposadr[0] for n in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]]
    link_names = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]
    mocap = [m.body(f"brick{i}").mocapid[0] for i in range(len(mans))]
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0.2, 0.02, 0.03]; cam.distance = 0.24; cam.azimuth = 135; cam.elevation = -22
    opt = mujoco.MjvOption()
    for g in range(6):
        opt.geomgroup[g] = 1 if g in (0, 1, 2) else 0     # visual meshes only (collision groups 3/4 hidden)
    os.makedirs(raw, exist_ok=True)
    fh = open(os.path.join(raw, "frames.rgb"), "wb")
    worst_link = 0.0

    def box(scene, center, R, lo_, hi_, rgba, width):
        c = np.array([[x, y, z] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1]) for z in (lo_[2], hi_[2])])
        Wc = center + c @ R.T
        for a_, b_ in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]:
            if scene.ngeom >= scene.maxgeom:
                return
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, Wc[a_], Wc[b_])
            scene.ngeom += 1
    goal = d["goal"].copy()
    s_init = d["bodies"][0][sup]
    goal[:3] = s_init[:3] + quat_rot(s_init[3:]) @ np.array([0, 0, GOAL_Z]); goal[3:] = s_init[3:]
    Rg = quat_rot(goal[3:])
    for f in range(len(d["t"])):
        data.qpos[jid] = d["q"][f]
        B = d["bodies"][f]
        for i, mi in enumerate(mocap):
            data.mocap_pos[mi] = B[i][:3]; data.mocap_quat[mi] = B[i][3:]
        mujoco.mj_kinematics(m, data)
        for li, ln in enumerate(link_names):
            worst_link = max(worst_link, float(np.linalg.norm(data.xpos[m.body(ln).id] - d["links"][f][li][:3])))
        r.update_scene(data, cam, opt)
        box(r.scene, B[top][:3], quat_rot(B[top][3:]), lo[top] - 4e-4, hi[top] + 4e-4, [1, 0, 1, 1], 3)
        box(r.scene, goal[:3], Rg, lo[top], hi[top], [0, 0.9, 0, 1], 3)
        fh.write(r.render().tobytes())
    fh.close()
    json.dump(dict(W=W, H=H, T=len(d["t"]), times_s=d["t"].tolist(), version=str(d["version"]), result=json.loads(str(d["result"])),
                   mode=str(d["mode"]) if "mode" in d.files else "captured", max_link_mismatch_mm=worst_link * 1e3), open(os.path.join(raw, "meta.json"), "w"))
    print("rendered", len(d["t"]), "frames", W, "x", H, "max |MuJoCo-kinematics link - engine arm_poses link| mm", round(worst_link * 1e3, 4))


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record(sys.argv[2], smooth="--smooth" in sys.argv)
    else:
        size = sys.argv[sys.argv.index("--size") + 1] if "--size" in sys.argv else "640x480"
        render(sys.argv[2], sys.argv[3], size)
