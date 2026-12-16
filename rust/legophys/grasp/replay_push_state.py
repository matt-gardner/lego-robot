"""Replay a push_pile pile-only state export cold (no arm): does a resting body still get launched?

    python replay_push_state.py STATE.json [ticks]
"""
import json, sys
import numpy as np
sys.path.insert(0, "/tmp/rf/rust/legophys/fasttests")
from lp_scene import Scene

st = json.load(open(sys.argv[1]))
ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 40
sc = Scene()
for b in st["bodies"]:
    p = b["pose_xyz_wxyz"]
    sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b["vel"] for b in st["bodies"]])
v0 = np.linalg.norm(np.asarray([b["vel"] for b in st["bodies"]])[:, :3], axis=1)
mx = np.zeros(len(v0))
for _ in range(ticks):
    w.step(1)
    v = np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1)
    mx = np.maximum(mx, v)
rest = v0 < 1e-4
print(json.dumps({"bodies": len(v0), "resting_at_start": int(rest.sum()),
                  "max_speed_resting_bodies_m_s": float(mx[rest].max()), "which": int(np.argmax(np.where(rest, mx, 0))) + 1,
                  "max_speed_all_m_s": float(mx.max()), "max_initial_speed_m_s": float(v0.max())}))
