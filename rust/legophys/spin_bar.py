"""Bar 30374 lying on the table, spinning about its own axis.
usage: spin_bar.py WHEELDIR [omega=200] [mode=roll|spin] [ticks=1000]
roll: v = omega*r (pure rolling, must stay constant); spin: v0 = 0 (slide -> roll, v_f = omega0*r/3)."""
import json, math, os, sys
sys.path.insert(0, sys.argv[1])
FT = os.environ.get("FT", "/workspace/wt-ft-suite2/rust/legophys/fasttests")
sys.path.insert(0, FT)
import numpy as np
from lp_scene import Scene, TABLE_Z
PIECE = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json"
m = json.load(open(PIECE))
s = m["shapes"][0]
r = s["radius_m"]
om = float(sys.argv[2]) if len(sys.argv) > 2 else 200.0
mode = sys.argv[3] if len(sys.argv) > 3 else "roll"
T = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
# Lay the bar's +Z axis along world +Y: rotate -90 deg about X. Leaf pose offset is in the body frame.
q = [math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0, 0]
def R(q):
    a, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-a*z), 2*(x*z+a*y)], [2*(x*y+a*z), 1-2*(x*x+z*z), 2*(y*z-a*x)], [2*(x*z-a*y), 2*(y*z+a*x), 1-2*(x*x+y*y)]])
Rm = R(q)
leaf_c = Rm @ np.array(s["pose"]["xyz"])
pos = -leaf_c + np.array([0, 0, TABLE_Z + r + 2e-6]) + leaf_c * np.array([1, 1, 0])  # body origin is on the axis; axis at table + r (+2 um)
sc = Scene()
sc.add(m, pos.tolist(), q)
w = sc.build()
axis = Rm @ np.array([0, 0, 1.0])           # world bar axis (+Y)
wvec = om * axis                              # spin about the bar axis
v = np.cross(wvec, np.array([0, 0, r])) if mode == "roll" else np.zeros(3)  # rolling: v + w x (-r z) = 0
w.set_velocities([list(v) + list(wvec)])
print("r_mm %.2f omega %.1f mode %s v0 %s mm/s" % (r * 1e3, om, mode, np.round(v * 1e3, 1)))
mx_depth, rows_far = 0.0, 0
for t in range(T):
    w.step(1)
    P = np.array(w.poses())[0]; V = np.array(w.velocities())[0]
    c = P[:3] + R(P[3:]) @ np.array(s["pose"]["xyz"])
    for rr in w.cached_pile_contact_geometry():
        if rr["solver_eligible"]:
            mx_depth = max(mx_depth, -rr["signed_gap_m"])
            # witness on the bar must be at its bottom line: world point height ~0
            p = np.array(rr["point_body1_m"])
            if abs(p[2] - (rr["point_body1_m"][2])) > 1:  # placeholder
                rows_far += 1
    if (t + 1) % (T // 10) == 0:
        rows = [(round(x["signed_gap_m"] * 1e3, 4), np.round(np.array(x["point_body1_m"]) * 1e3, 1).tolist(),
                 round(float(np.linalg.norm(x["solver_impulse_world_ns"])), 9)) for x in w.cached_pile_contact_geometry() if x["solver_eligible"]]
        print("t %.3f axis_z_mm %.4f v %s mm/s w_axis %.1f |w_perp| %.2f rows %s" % (
            (t + 1) * 0.002, c[2] * 1e3, np.round(V[:3] * 1e3, 1), V[3:] @ axis, np.linalg.norm(V[3:] - (V[3:] @ axis) * axis), rows))
print("max depth mm %.4f" % (mx_depth * 1e3))
if mode == "spin":
    print("analytic v_f = omega0*r/3 = %.1f mm/s" % (om * r / 3 * 1e3))
