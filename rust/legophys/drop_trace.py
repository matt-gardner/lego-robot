"""Per-tick trace of a drop_rebound impact. usage: drop_trace.py WHEELDIR PART HEIGHT [dx_mm=4] [yaw=0]"""
import json, math, os, sys
sys.path.insert(0, sys.argv[1])
FT = os.environ.get("FT", "/workspace/wt-ft-suite2/rust/legophys/fasttests")
sys.path.insert(0, FT)
import numpy as np
import drop_rebound as dr
from lp_scene import quat_axis, quat_mul, DT
part, h = sys.argv[2], float(sys.argv[3])
dx = float(sys.argv[4]) * 1e-3 if len(sys.argv) > 4 else 0.004
yaw = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
sc, i = dr.scene(part, h, "corner", "3001")
m, x, q = sc.items[i]
sc.items[i] = (m, [dx, x[1], x[2]], quat_mul(quat_axis([0, 0, 1], math.radians(yaw)), dr.ORIENT["corner"]))
w = sc.build()
mp = w.body_mass_properties()[i]; M = mp["mass_kg"]
n = int((math.sqrt(2 * h / 9.81) + 0.3) / DT)
prev = None; started = None
for t in range(n):
    w.step(1)
    V = np.asarray(w.velocities())[i]
    rows = [r for r in w.cached_pile_contact_geometry() if (i + 1) in r["pair"] and r["solver_eligible"]]
    if rows and started is None:
        started = t
    if started is not None and t - started < 25:
        meth = {tuple(sorted(mm[:2])): mm[2] for mm in w.solver_contact_methods()}
        print("tick %d v %s |v| %.3f w %s KEt %.2f uJ" % (t + 1, np.round(V[:3], 3), np.linalg.norm(V[:3]), np.round(V[3:], 1), 0.5 * M * V[:3] @ V[:3] * 1e6))
        for r in rows:
            print("   ", r["pair"], r["subshapes"], meth.get(tuple(sorted(r["pair"])), "?")[:14], np.round(r["normal_body1"], 3).tolist(),
                  "gap %.3f" % (r["signed_gap_m"] * 1e3), "imp %s" % np.round(np.array(r["solver_impulse_world_ns"]) * 1e6, 2).tolist())
