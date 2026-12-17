"""Idle-pile stability probe in the arm world: build (PILE, OFFX/OFFY, PILE_YAW_DEG), hold the arm, step S seconds,
report the parts that moved most. usage: idle_probe.py S"""
import os, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import legophys, pile_pick
w, robot, pj, texts, rim = pile_pick.build()
P0 = np.asarray(w.poses()); pile_pick.control(w, w.joints())
n = round(float(sys.argv[1]) / w.dt); vmax = np.zeros(len(P0))
for k in range(n):
    w.step(1); vmax = np.maximum(vmax, np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1))
D = np.linalg.norm(np.asarray(w.poses())[:, :3] - P0[:, :3], axis=1) * 1e3
top = np.argsort(-D)[:5]
print(json.dumps(dict(config=legophys.CONFIG, dt=w.dt, yaw=os.environ.get("PILE_YAW_DEG"), offx=os.environ.get("OFFX"),
                      moved=[[int(i), pj["plan"][i]["part_id"], round(float(D[i]), 3), round(float(vmax[i]), 4)] for i in top])))
