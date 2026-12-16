"""Is cached_pile_contact_geometry normal_body1 world or body-1 local? Incline pressfit pair, rows [8,1]."""
import sys, os, math
sys.path.insert(0, os.getcwd())
import numpy as np
from scenes import catalog, bounds_z, slab, env_manifest, quat_axis, quat_rot, FLOOR
from lp_scene import Scene
m = catalog("3003"); b = bounds_z(m); th = math.radians(35)
o = np.array([-0.1, 0, FLOOR + 0.008]); sl, d, n = slab(th, o, length=0.24)
sc = Scene(); sc.add(env_manifest([sl]), [0, 0, 0]); q = quat_axis([0, 1, 0], -th)
c0 = o + 0.18 * d + (-b[0, 2]) * n
sc.add(m, c0, q); sc.add(m, c0 + 0.0096 * n, q)
w = sc.build(); w.step(5)
P = np.array(w.poses()); Rw = quat_rot(P[1, 3:])
print("bottom-brick z axis in world", np.round(Rw[:, 2], 3).tolist())
for r in w.cached_pile_contact_geometry():
    if set(r["pair"]) == {1, 2} and r["solver_eligible"]:
        print("slab-bottom row raw normal_body1", np.round(r["normal_body1"], 3).tolist(), "normal_body2", np.round(r["normal_body2"], 3).tolist(), "pair", r["pair"])
        break
for r in w.cached_pile_contact_geometry():
    if set(r["pair"]) == {2, 3} and r["solver_eligible"] and tuple(r["subshapes"]) in [(8, 1), (7, 4), (9, 3), (8, 3)]:
        nr = np.array(r["normal_body1"])
        print(r["pair"], r["subshapes"], "raw", np.round(nr, 3).tolist(), "R^T raw", np.round(Rw.T @ nr, 3).tolist(),
              "R raw", np.round(Rw @ nr, 3).tolist(), "gap um", round(r["signed_gap_m"] * 1e6, 2))
