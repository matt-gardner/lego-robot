"""Body motion decomposition from an exported state (whole pile cold). usage: body_motion.py STATE.json BODY_1based"""
import json, sys
sys.path.insert(0, ".")
import numpy as np
from scenes import Scene, load_state, apply_static_boxes, quat_rot
st = load_state(sys.argv[1]); b = int(sys.argv[2]) - 1
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]
    sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st)
w.set_velocities([x["vel"] for x in st["bodies"]])
P, V = [], []
for _ in range(40):
    w.step(25)
    P.append(np.asarray(w.poses())[b]); V.append(np.asarray(w.velocities())[b])
P, V = np.array(P), np.array(V)
d = P[-1, :3] - P[19, :3]
R0, R1 = np.asarray(quat_rot(P[19, 3:])), np.asarray(quat_rot(P[-1, 3:]))
ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))
print("2nd s translation mm", (d * 1e3).round(4), "|d|", round(float(np.linalg.norm(d) * 1e3), 4), "rotation deg", round(float(ang), 4))
for k in range(20, 40, 4):
    print(k, "v mm/s", (V[k, :3] * 1e3).round(4), "w rad/s", V[k, 3:].round(4))
