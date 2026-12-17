"""MuJoCo reference for servo_step scenes (TEST ORACLE; run offline in a venv with mujoco):
for each start pose (grasp fixture q0 / approach / descend goals) and joint j, MuJoCo starts AT the start pose
(qvel 0) with that pose commanded and settles 2.0 s (as the legophys scene does: with the measured STS3215 servo the
arm sags under gravity, so both must start from the settled state), then joint j's goal steps by +0.2 rad (-0.2 if
within 0.01 of the upper limit) for 0.5 s. Writes q(t) every 10 ms per run to fixtures/servo_step_mujoco_ref.json.

Servo law (like-for-like with legophys arm/coupled.rs): MuJoCo's own position actuator from the fixture MJCF
(kp, kv, forcerange; joint damping/armature/frictionloss), fed each MuJoCo step with
  * the firmware's rate-limited internal target s (moves toward the commanded goal at <= max_target_velocity), and
  * the firmware dead zone: where |s - q| <= deadband the ctrl is q itself, so the actuator gives exactly -kv dq.
Both come from the MJCF <custom> numerics (absent = off), the same values legophys reads.
    python servo_step_ref.py fixtures/grasp_3003_0p2_0p05_mjcf_jaws.json"""
import json, os, sys
import numpy as np
import mujoco as mj

fx = json.load(open(sys.argv[1]))
model = mj.MjModel.from_xml_string(fx["compiled"]["xml"])


def numeric(name):
    i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, name)
    return float(model.numeric_data[model.numeric_adr[i]]) if i >= 0 else 0.0


DB, VMAX = numeric("legophys_servo_deadband_rad"), numeric("legophys_servo_max_target_velocity_rad_s")
h = model.opt.timestep
STEP, T, SETTLE = 0.2, 0.5, 2.0
# 'descend' = the fixture's descend goal with shoulder_lift -0.2 rad: at the goal itself the jaws rest on the table
# and every step run was a contact case (servo_descend_clear.py: 93 contact ticks; -0.2 rad: 0), which is not what
# a servo-dynamics oracle should compare (coordinator, measured-servo review).
_desc = list(fx["schedule"][2][0]); _desc[1] -= 0.2
starts = {"q0": fx["schedule"][0][0], "approach": fx["schedule"][1][0], "descend": _desc}


def advance(data, goal, s, n, every=None, rec=None):
    for k in range(n):
        q = data.qpos[:6]
        if VMAX > 0:
            s = s + np.clip(np.asarray(goal) - s, -VMAX * h, VMAX * h)
        else:
            s = np.asarray(goal, float)
        data.ctrl[:6] = np.where(np.abs(s - q) <= DB, q, s) if DB > 0 else s
        mj.mj_step(model, data)
        if rec is not None and (k + 1) % every == 0:
            rec.append(data.qpos[:6].tolist())
    return s


runs = []
for sname, start in starts.items():
    for j in range(6):
        data = mj.MjData(model)
        data.qpos[:6] = start; data.ctrl[:6] = start
        mj.mj_forward(model, data)
        s = np.asarray(data.qpos[:6], float).copy()          # firmware target seeded at q (legophys smooth_goal)
        s = advance(data, start, s, int(round(SETTLE / h)))
        goal = list(start); goal[j] += STEP
        if goal[j] > model.jnt_range[j][1] - 0.01:
            goal[j] = start[j] - STEP
        q = [data.qpos[:6].tolist()]
        advance(data, goal, s, int(round(T / h)), every=20, rec=q)
        runs.append(dict(start=sname, start_q=list(start), joint=j, goal=goal, every_ticks=20, q=q))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "servo_step_mujoco_ref.json")
json.dump({"mujoco": mj.__version__, "timestep": h, "fixture": os.path.basename(sys.argv[1]), "settle_s": SETTLE,
           "servo": {"deadband_rad": DB, "max_target_velocity_rad_s": VMAX,
                     "kp": float(model.actuator_gainprm[0][0]), "kv": float(-model.actuator_biasprm[0][2]),
                     "forcerange": model.actuator_forcerange[0].tolist(), "damping": float(model.dof_damping[0]),
                     "armature": float(model.dof_armature[0]), "frictionloss": float(model.dof_frictionloss[0])},
           "runs": runs}, open(out, "w"))
print("wrote", out, len(runs), "runs", "DB", DB, "VMAX", VMAX)
