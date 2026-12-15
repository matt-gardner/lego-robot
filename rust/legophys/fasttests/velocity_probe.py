"""Do poses + velocities alone reproduce the 0.6.7 s208 warm creep? (needs World.set_velocities)
usage: python velocity_probe.py   (run with the set_velocities wheel)"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from frozen import extract, apply_velocities, load_state
from grow import contact_graph
from lp_scene import DT, Scene
import oracles
ST = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest/states/warm067_s208_t12000.json"
st = load_state(ST)
# 1) whole pile, poses + velocities, no warm start
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
if os.environ.get("NOVEL") != "1":
    w.set_velocities([b["vel"] for b in st["bodies"]])
P0 = np.array(w.poses())[:, :3]; mx = np.zeros(len(P0))
for _ in range(20):
    w.step(25); mx = np.maximum(mx, np.linalg.norm(np.array(w.poses())[:, :3] - P0, axis=1))
for t in (8, 6):
    print("full pile pose+vel: body", t, "moved mm in 1 s", round(mx[t - 1] * 1e3, 3), "(warm 0.53/0.48)")
print("median", np.median(mx) * 1e3)
# 2) cut-out with velocities
g = contact_graph(st)
for t in (8, 6):
    dyn = sorted(g[t]); ring = set()
    for x in [t] + dyn: ring |= g[x]
    ring = sorted(ring - set([t] + dyn))
    sc, ids, _ = extract(st, [t], frozen=ring, dynamic=dyn, keep_velocity=True)
    w = sc.build(); apply_velocities(w, sc)
    p0 = np.array(w.poses())[ids[t], :3]; m = 0
    for _ in range(40):
        w.step(25); m = max(m, np.linalg.norm(np.array(w.poses())[ids[t], :3] - p0))
    print("cut-out pose+vel: body", t, "moved mm in 2 s", round(m * 1e3, 3))
