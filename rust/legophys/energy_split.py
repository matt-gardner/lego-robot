"""Per-tick energy split for one body, cold, from a failed attempt (fasttests dir).
usage: energy_split.py ATTEMPT BODY0 [TICKS=1000]
velocity stage dE_v = dKE + m g vz_new dt ; projection dE_p = m g (dz_com - vz_new dt)."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import scenes
from lp_scene import Scene
att, b = sys.argv[1], int(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
pj = json.load(open(os.path.join(att, "pile.json")))
pieces = os.path.join(os.path.dirname(att), "pieces")
sc = Scene()
for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
    sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
w = sc.build()
dt = pj.get("dt_s", 0.002)
mp = w.body_mass_properties()[b]
m, I, cl = mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array(mp["center_of_mass_m"])
def st():
    P = np.asarray(w.poses())[b]; V = np.asarray(w.velocities())[b]
    R = np.asarray(scenes.quat_rot(P[3:])); com = P[:3] + R @ cl
    ke = 0.5 * m * float(V[:3] @ V[:3]) + 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:])
    return ke, com[2], V[2]
s0 = st(); prev = s0
Ev = Ep = 0.; Ev_pos = Ep_pos = 0.; series = []
for k in range(T):
    w.step(1)
    s = st()
    dke = s[0] - prev[0]; dz = s[1] - prev[1]
    dv = dke + m * scenes.G * s[2] * dt
    dp = m * scenes.G * (dz - s[2] * dt)
    Ev += dv; Ep += dp; Ev_pos += max(dv, 0); Ep_pos += max(dp, 0)
    series.append((s[0] + m * scenes.G * (s[1] - s0[1])) * 1e6)
    prev = s
E = np.array(series); h = T // 2
print(f"E(t)-E0 uJ: max2nd {E[h:].max():+.4f} end {E[-1]:+.4f} min {E.min():+.4f} | cumulative dE_vel {Ev*1e6:+.4f} (pos-part {Ev_pos*1e6:.4f}) dE_proj {Ep*1e6:+.4f} (pos-part {Ep_pos*1e6:.4f}) uJ | KE2max {max(0,max(x for x in E[h:]))}")
print("E trace every 100 ticks:", np.round(E[::100], 4).tolist())
