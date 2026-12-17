"""Compliance of the measured-servo arm at the stack-press pose: Cartesian displacement of the jaw link origin under a
vertical reaction F (joint stiffness kp on joints 0-4, from World.arm_gravity_torque), vs the measured shove.
usage: press_compliance.py FT FIXTURE F_N"""
import json, os, sys
import numpy as np
ft, name, F = sys.argv[1], sys.argv[2], float(sys.argv[3])
import legophys
fx = json.load(open(os.path.join(ft, "fixtures", name)))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
sch = fx["schedule"]
rel = max(i for i, (g, _t) in enumerate(sch) if g[5] < -0.17)          # last closed-gripper segment = press end
q = np.asarray(sch[rel][0], float)
G, kp = w.arm_gravity_torque(list(map(float, q)))
q = q.copy(); q[:5] -= np.asarray(G[:5]) / kp                           # the FF'd command -> the commanded q*
p0 = np.asarray(w.arm_fk(list(map(float, q)))[4][:3])
J = np.zeros((3, 5)); h = 1e-6
for j in range(5):
    dq = q.copy(); dq[j] += h
    J[:, j] = (np.asarray(w.arm_fk(list(map(float, dq)))[4][:3]) - p0) / h
C = J @ J.T / kp                                                        # m/N
d = C @ np.array([0., 0., F])                                           # displacement under an UPWARD reaction F
radial = np.r_[p0[:2] / np.linalg.norm(p0[:2]), 0.]
ev, V = np.linalg.eigh(C)
print("press pose q*", np.round(q, 3).tolist(), "jaw link xyz m", np.round(p0, 4).tolist())
print(f"displacement under +{F} N vertical reaction (mm): {np.round(d * 1e3, 3).tolist()}  "
      f"radial component {float(d @ radial) * 1e3:.3f} mm, lateral {float(np.cross(radial, d)[2]) * 1e3:.3f} mm")
print("most compliant axis", np.round(V[:, -1], 3).tolist(), f"{ev[-1] * 1e3:.3f} mm/N; radial dir", np.round(radial, 3).tolist())
