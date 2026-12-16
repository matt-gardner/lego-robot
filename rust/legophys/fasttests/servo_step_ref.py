"""MuJoCo reference for servo_step scenes (TEST ORACLE; run offline in a venv with mujoco):
for each start pose (grasp fixture q0 / approach / descend goals) and joint j, MuJoCo starts AT the start pose
(qvel 0), holds 0.0 s, then joint j's goal steps by +0.2 rad (-0.2 if within 0.01 of the upper limit) for 0.5 s.
Writes q(t) every 10 ms per run to fixtures/servo_step_mujoco_ref.json.
    python servo_step_ref.py fixtures/grasp_3003_0p2_0p05.json"""
import json, os, sys
import numpy as np
import mujoco as mj

fx = json.load(open(sys.argv[1]))
model = mj.MjModel.from_xml_string(fx["compiled"]["xml"])
STEP, T = 0.2, 0.5
starts = {"q0": fx["schedule"][0][0], "approach": fx["schedule"][1][0], "descend": fx["schedule"][2][0]}
runs = []
for sname, start in starts.items():
    for j in range(6):
        data = mj.MjData(model)
        data.qpos[:6] = start; data.ctrl[:6] = start
        mj.mj_forward(model, data)
        goal = list(start); goal[j] += STEP
        if goal[j] > model.jnt_range[j][1] - 0.01:
            goal[j] = start[j] - STEP
        data.ctrl[:6] = goal
        q = [data.qpos[:6].tolist()]
        n = int(round(T / model.opt.timestep))
        for k in range(n):
            mj.mj_step(model, data)
            if (k + 1) % 20 == 0:
                q.append(data.qpos[:6].tolist())
        runs.append(dict(start=sname, start_q=list(start), joint=j, goal=goal, every_ticks=20, q=q))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "servo_step_mujoco_ref.json")
json.dump({"mujoco": mj.__version__, "timestep": model.opt.timestep, "fixture": os.path.basename(sys.argv[1]),
           "runs": runs}, open(out, "w"))
print("wrote", out, len(runs), "runs")
