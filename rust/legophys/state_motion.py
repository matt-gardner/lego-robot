"""Whole-pile cold motion in 2nd second for an exported state. usage (fasttests dir): state_motion.py STATE.json [BODY_1based]"""
import json, sys
sys.path.insert(0, ".")
import numpy as np
from scenes import Scene, load_state, apply_static_boxes
st = load_state(sys.argv[1])
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
apply_static_boxes(w, st)
w.set_velocities([b["vel"] for b in st["bodies"]])
X = []
for _ in range(40):
    w.step(25)
    X.append(np.asarray(w.poses())[:, :3])
X = np.array(X)
mv = np.linalg.norm(X[20:] - X[19], axis=2).max(0) * 1e3
o = np.argsort(-mv)[:5]
print("worst (1-based body, mm):", [(int(i) + 1, round(float(mv[i]), 4)) for i in o])
if len(sys.argv) > 2:
    print("body", sys.argv[2], float(mv[int(sys.argv[2]) - 1]))
