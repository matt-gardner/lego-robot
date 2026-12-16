"""Energy of one body from a failed attempt end state (warm and cold). usage (fasttests dir): body_rise.py ATTEMPT BODY0 [TICKS]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import scenes
from lp_scene import Scene
att, b = sys.argv[1], int(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
for warm in (True, False):
    pj = json.load(open(os.path.join(att, "pile.json")))
    pieces = os.path.join(os.path.dirname(att), "pieces")
    sc = Scene()
    for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
        sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
    w = sc.build()
    if warm:
        w.set_velocities(pj["final_velocities"])
    mp = w.body_mass_properties()[b]
    m, I, cl = mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array(mp["center_of_mass_m"])

    def en():
        P = np.asarray(w.poses())[b]; V = np.asarray(w.velocities())[b]
        R = np.asarray(scenes.quat_rot(P[3:])); com = P[:3] + R @ cl
        ke = 0.5 * m * float(V[:3] @ V[:3]) + 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:])
        return ke * 1e6, (ke + m * scenes.G * float(com[2])) * 1e6, com[2] * 1e3, float(np.linalg.norm(V[3:]))
    E = [en()]
    for _ in range(T):
        w.step(1)
        E.append(en())
    E = np.array(E)
    h = T // 2
    print(f"{'warm' if warm else 'cold'}: rise {E[h:,1].max()-E[0,1]:+.3f} uJ  KE_2nd_half_max {E[h:,0].max():.4f} uJ  w_end {E[-1,3]:.3f} rad/s  dz_com {E[-1,2]-E[0,2]:+.4f} mm")
