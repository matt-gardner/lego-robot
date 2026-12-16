"""Servo step-response probe: legophys from_compiled vs MuJoCo (TEST ORACLE: MJCF actuator semantics) on the
same SO-101 MJCF (grasp fixture xml, arm only). For each start pose and joint j, both settle at the start goal
(MuJoCo state synced to legophys's settled q, dq), then joint j's goal steps by +STEP rad for T s.
Reports per-run max |q_lp - q_mj| and the actuator-level comparison (MuJoCo actuator_force vs the legophys law
kp*(goal-q) - kv_eff*dq clamped, evaluated on the SAME MuJoCo state), plus the per-actuator MJCF parameters."""
import json, sys
import numpy as np
import mujoco as mj
import legophys

fx = json.load(open(sys.argv[1]))
STEP, T = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2, float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
xml = fx["compiled"]["xml"]
model = mj.MjModel.from_xml_string(xml)
params = []
for a in range(model.nu):
    j = model.actuator_trnid[a, 0]
    params.append(dict(act=model.actuator(a).name, joint=model.joint(j).name, kp=float(model.actuator_gainprm[a, 0]),
                       kv=float(-model.actuator_biasprm[a, 2]), forcerange=model.actuator_forcerange[a].tolist(),
                       forcelimited=int(model.actuator_forcelimited[a]), armature=float(model.dof_armature[j]),
                       damping=float(model.dof_damping[j]), frictionloss=float(model.dof_frictionloss[j])))
print(json.dumps({"opt": {"timestep": model.opt.timestep, "integrator": int(model.opt.integrator)}, "actuators": params}))
starts = {"q0": fx["schedule"][0][0], "approach": fx["schedule"][1][0], "descend": fx["schedule"][2][0]}
out = []
for sname, start in starts.items():
    for j in range(6):
        w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
        dt = w.dt
        w.control(list(start))
        w.step(int(round(2.0 / dt)))
        data = mj.MjData(model)
        data.qpos[:6] = w.joints(); data.qvel[:6] = w.joint_velocities(); data.ctrl[:6] = start
        mj.mj_forward(model, data)
        goal = list(start); goal[j] = goal[j] + STEP
        lo, hi = model.jnt_range[j]
        if goal[j] > hi - 0.01:
            goal[j] = start[j] - STEP
        w.control(goal); data.ctrl[:6] = goal
        err, aerr, qlp_end, qmj_end = 0.0, 0.0, None, None
        for k in range(int(round(T / dt))):
            # actuator law check on MuJoCo's own state, before stepping
            q, dq = data.qpos[:6].copy(), data.qvel[:6].copy()
            mj.mj_step(model, data)
            w.step(1)
            f_mj = data.actuator_force[:6].copy()
            kp = np.array([p["kp"] for p in params]); kv = np.array([p["kv"] for p in params])
            fr = np.array([p["forcerange"][1] for p in params])
            f_law = np.clip(kp * (np.array(goal) - q) - kv * dq, -fr, fr)
            aerr = max(aerr, float(np.abs(f_mj - f_law).max()))
            err = max(err, float(np.abs(np.asarray(w.joints()) - data.qpos[:6]).max()))
        out.append(dict(start=sname, joint=j, step=goal[j] - start[j], max_q_err_rad=err,
                        final_q_err_rad=float(np.abs(np.asarray(w.joints()) - data.qpos[:6]).max()),
                        lp_final=np.round(w.joints(), 4).tolist(), mj_final=np.round(data.qpos[:6], 4).tolist(),
                        mj_force_vs_law_Nm=aerr))
        print(json.dumps(out[-1]), flush=True)
print("WORST max_q_err_rad", max(r["max_q_err_rad"] for r in out))
