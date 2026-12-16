"""Triage-state cold continuation, as scenes._triage_scenes (fasttests dir). usage: triage_probe.py STATE BODY1"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
from scenes import load_state
from lp_scene import Scene
st = load_state(os.path.join("states", sys.argv[1]))
i = int(sys.argv[2]) - 1
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b.get("vel", [0] * 6) for b in st["bodies"]])
m = 0.
for k in range(40):
    w.step(25)
    if k == 19:
        p0 = np.array(w.poses())[i, :3]
    if k >= 20:
        m = max(m, float(np.linalg.norm(np.array(w.poses())[i, :3] - p0)))
print("motion2s_mm %.4f" % (m * 1e3))
