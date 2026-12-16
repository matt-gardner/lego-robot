"""Robot-only replay of a captured control schedule in MuJoCo and legophys; gripper (link 4) xyz per tick in a
time window. Isolates servo/trajectory from contact. usage: python servo_path_replay.py FIX.json T0 T1"""
import json, sys
import numpy as np
import mujoco as mj
import legophys
fx = json.load(open(sys.argv[1])); t0, t1 = float(sys.argv[2]), float(sys.argv[3])
xml = fx["compiled"]["xml"]
model = mj.MjModel.from_xml_string(xml); data = mj.MjData(model)
gid = model.body("gripper").id
w = legophys.World.from_compiled(xml, fx["compiled"]["description"])
assert abs(model.opt.timestep - w.dt) < 1e-12, (model.opt.timestep, w.dt)
if fx.get("pre_ticks"):
    w.step(fx["pre_ticks"])
    for _ in range(fx["pre_ticks"]):
        mj.mj_step(model, data)
data.qpos[:6] = w.joints(); data.qvel[:] = 0; mj.mj_forward(model, data)
worst, rows = 0.0, []
for g, ticks in fx["schedule"]:
    data.ctrl[:6] = g; w.control(list(g))
    for _ in range(ticks):
        mj.mj_step(model, data); w.step(1)
        t = w.time
        if t0 <= t <= t1:
            a = np.array(w.arm_poses()[4][:3]); b = data.xpos[gid].copy()
            rows.append((t, a, b))
base_a, base_b = rows[0][1], rows[0][2]
for t, a, b in rows[::50]:
    print(f"t {t:.3f} lp {np.round((a-base_a)*1e3,2).tolist()} mj {np.round((b-base_b)*1e3,2).tolist()} |lp-mj| {np.linalg.norm((a-base_a)-(b-base_b))*1e3:.2f} mm")
A = np.array([r[1] for r in rows]) - base_a; B = np.array([r[2] for r in rows]) - base_b
print("max |dx| lp", round(float(np.abs(A[:, 0]).max() * 1e3), 2), "mj", round(float(np.abs(B[:, 0]).max() * 1e3), 2),
      "max |lp-mj|", round(float(np.linalg.norm(A - B, axis=1).max() * 1e3), 2), "mm")
