"""Per-tick energy of one body in a COLD rebuild (no recorded velocities). usage: energy_cold.py ATTEMPT BODY T"""
import json, os, sys
sys.path.insert(0, os.environ["FT"])
import numpy as np
from lp_scene import Scene
import scenes
dd, i, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(os.path.join(dd, "pile.json")))
sc = Scene()
for pl, p in zip(d["plan"], d["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(dd, "..", "pieces", pl["part_id"] + ".json"))), p[:3], p[3:])
w = sc.build()
mp = w.body_mass_properties()[i]; m = mp["mass_kg"]; Ib = np.array(mp["tensor_kg_m2"]); c = np.array(mp["center_of_mass_m"])
prev = None
for t in range(T):
    P = np.asarray(w.poses())[i]; V = np.asarray(w.velocities())[i]
    R = np.asarray(scenes.quat_rot(P[3:])); zc = (P[:3] + R @ c)[2]
    ke = 0.5 * m * V[:3] @ V[:3] + 0.5 * V[3:] @ (R @ Ib @ R.T) @ V[3:]
    E = (ke + m * 9.81 * zc) * 1e6
    print(f"{t} E {E:.4f} dE {0 if prev is None else E-prev:+.4f} KE {ke*1e6:.4f} zc_um {zc*1e6:.2f}")
    prev = E
    w.step(1)
