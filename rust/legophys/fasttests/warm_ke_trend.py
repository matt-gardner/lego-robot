"""KE of the generator's worst-path body over the last N s of the generator's own warm run (coordinator (b)),
from generation-poses.npz (30 fps poses; velocities by finite difference, so KE is a lower bound under aliasing).
Reports KE per 0.5 s bin and the trend (sustained / rising = pump).
usage: python warm_ke_trend.py ATTEMPT_DIR [seconds=5]   (python with the generator's legophys for mass props)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lp_scene import Scene, quat_rot
d = sys.argv[1]; S = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
pj = json.load(open(os.path.join(d, "pile.json"))); i = pj["settlement"]["worst_path_index"]
man = json.load(open(os.path.join(os.path.dirname(d), "pieces", pj["plan"][i]["part_id"] + ".json")))
sc = Scene(); sc.add(man, [0, 0, 0.05], [1, 0, 0, 0]); mp = sc.build().body_mass_properties()[0]
m, I = mp["mass_kg"], np.array(mp["tensor_kg_m2"])
z = np.load(os.path.join(d, "generation-poses.npz")); T = z["time_s"]; P = z[[k for k in z.files if k != "time_s"][0]][:, i, :]
sel = np.nonzero(T >= T[-1] - S)[0]
ke, tt = [], []
for a, b in zip(sel[:-1], sel[1:]):
    dt = T[b] - T[a]; v = (P[b, :3] - P[a, :3]) / dt
    qa, qb = P[a, 3:7], P[b, 3:7]
    qd = np.array([qa[0], -qa[1], -qa[2], -qa[3]])  # conj(qa)
    w_, x_, y_, z_ = qb
    rel = np.array([qd[0]*w_ - qd[1]*x_ - qd[2]*y_ - qd[3]*z_, qd[0]*x_ + qd[1]*w_ + qd[2]*z_ - qd[3]*y_,
                    qd[0]*y_ - qd[1]*z_ + qd[2]*w_ + qd[3]*x_, qd[0]*z_ + qd[1]*y_ - qd[2]*x_ + qd[3]*w_])
    if rel[0] < 0: rel = -rel
    ang = 2 * np.arccos(min(1.0, rel[0])); ax = rel[1:] / (np.linalg.norm(rel[1:]) + 1e-30)
    om_body = ax * ang / dt
    ke.append((0.5 * m * v @ v + 0.5 * om_body @ I @ om_body) * 1e6); tt.append(T[b])
ke = np.array(ke); tt = np.array(tt)
bins = [(float(t0), float(ke[(tt >= t0) & (tt < t0 + 0.5)].mean())) for t0 in np.arange(T[-1] - S, T[-1], 0.5)]
slope = float(np.polyfit(tt, ke, 1)[0]) if len(ke) > 2 else float("nan")
print(json.dumps({"attempt": os.path.basename(d), "part": pj["plan"][i]["part_id"], "mass_g": m * 1e3,
                  "KE_uJ_bins_0p5s": [round(b[1], 3) for b in bins], "KE_first_bin": bins[0][1], "KE_last_bin": bins[-1][1],
                  "slope_uJ_per_s": slope,
                  "trend": "RISING" if slope > 0 and bins[-1][1] > 1.2 * bins[0][1] else
                           ("SUSTAINED" if bins[-1][1] > 0.5 * bins[0][1] else "DECAYING")}))
