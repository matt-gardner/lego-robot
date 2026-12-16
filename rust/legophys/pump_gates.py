"""Projection-pump gates (fasttests dir): energy rise + final KE for s1003/s1009/s1021, drop_cube_50mm.
usage: PYTHONPATH=<pkg> python pump_gates.py"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import scenes
from lp_scene import Scene

CASES = {
    "s1003": ("/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/edge-face-clip/s1003/ftgen-s1003-tca6_clw/failed_attempt_s1003_0001", 26),
    "s1009": ("/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/cyl-cap-clip/s1009_cap/failed_attempt_s1009_0001", 3),
    "s1021": ("/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/cand-0612a/s1021/failed_attempt_s1021_0001", 27),
}
for name, (att, b) in CASES.items():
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
            return ke * 1e6, (ke + m * scenes.G * float(com[2])) * 1e6, com[2] * 1e3
        E = [en()]
        for _ in range(1000):
            w.step(1)
            E.append(en())
        E = np.array(E)
        print(f"{name} {'warm' if warm else 'cold'}: rise {E[500:,1].max()-E[0,1]:+.3f} uJ  KE_last500_max {E[500:,0].max():.4f} uJ  dz_com {E[-1,2]-E[0,2]:+.4f} mm  overlap_mm {scenes.max_overlap(w)*1e3:.4f}")
r = scenes.SCENES["drop_cube_50mm"][0]()
print("drop_cube_50mm", r["passed"], {k: r["details"].get(k) for k in ("rest_penetration_mm", "rebound_mm", "contact_tick")} if "details" in r else r)
