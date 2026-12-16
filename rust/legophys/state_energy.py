"""KE+PE of one body over time from an exported state (whole pile cold). usage: state_energy.py STATE.json BODY_1based TICKS"""
import json, sys
sys.path.insert(0, ".")
import numpy as np
import scenes
from scenes import Scene, load_state, apply_static_boxes
st = load_state(sys.argv[1]); b = int(sys.argv[2]) - 1; T = int(sys.argv[3])
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]
    sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); apply_static_boxes(w, st)
w.set_velocities([x["vel"] for x in st["bodies"]])
mp = w.body_mass_properties()[b]
m, I, cl = mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array(mp["center_of_mass_m"])
E = []
for t in range(T):
    w.step(1)
    P = np.asarray(w.poses())[b]; V = np.asarray(w.velocities())[b]
    R = np.asarray(scenes.quat_rot(P[3:])); com = P[:3] + R @ cl
    ke = 0.5 * m * float(V[:3] @ V[:3]) + 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:])
    E.append((ke * 1e6, (ke + m * scenes.G * float(com[2])) * 1e6))
E = np.array(E)
for k in range(0, T, T // 10):
    s = E[k:k + T // 10]
    print(f"ticks {k}-{k + T // 10}: KE max {s[:, 0].max():.4f} uJ  E mean {s[:, 1].mean() - E[0, 1]:+.4f} uJ")
