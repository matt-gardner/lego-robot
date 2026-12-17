"""Spin/rock analysis of a chattering body at the generator end state (coordinator (a)).
Restores world.snapshot (same native as the generator), lists the body's solver witness points
(cached_pile_contact_geometry), decomposes its angular velocity into the support-normal (spin) and tangential
(rocking/rolling) components, and computes the analytic torsional-friction spin-decay time for the touching
patch: t = I_n * w_n / (mu * N * r_eff), r_eff = mean witness distance from the patch centroid (mu = 1, N = m g).
usage: python spin_decay.py ATTEMPT_DIR [mu=1]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import legophys
from lp_scene import quat_rot
d = sys.argv[1]; mu = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
pj = json.load(open(os.path.join(d, "pile.json"))); i = pj["settlement"]["worst_path_index"]; bid = i + 1
w = legophys.World.restore(open(os.path.join(d, "world.snapshot"), "rb").read())
P = np.asarray(w.poses())[i]; V = np.asarray(w.velocities())[i]
R = np.asarray(quat_rot(P[3:])); mp = w.body_mass_properties()[i]
m = mp["mass_kg"]; Iw = R @ np.array(mp["tensor_kg_m2"]) @ R.T
wit = [e for e in w.cached_pile_contact_geometry() if bid in e["pair"]]
pts, nrm, partners, elig = [], [], set(), 0
for e in wit:
    me = 0 if e["pair"][0] == bid else 1
    p_body = np.array(e["point_body1_m"] if me == 0 else e["point_body2_m"])
    n_body = np.array(e["normal_body1"] if me == 0 else e["normal_body2"])
    pts.append(P[:3] + R @ p_body); nrm.append(R @ n_body); partners.add(e["pair"][1 - me])
    elig += bool(e.get("solver_eligible"))
out = {"attempt": os.path.basename(d), "part": pj["plan"][i]["part_id"], "body": bid, "mass_g": m * 1e3,
       "lin_speed_mm_s": float(np.linalg.norm(V[:3]) * 1e3), "w": [round(float(x), 3) for x in V[3:]],
       "n_witness": len(wit), "solver_eligible": elig, "partners": sorted(partners)}
if pts:
    pts = np.array(pts); n = np.mean(nrm, axis=0); n /= np.linalg.norm(n)
    c = pts.mean(0); r = np.linalg.norm((pts - c) - np.outer((pts - c) @ n, n), axis=1)
    wn = float(V[3:] @ n); wt = float(np.linalg.norm(V[3:] - wn * n))
    In = float(n @ Iw @ n); r_eff = float(r.mean()) if len(r) else 0.0
    out.update(support_normal=[round(float(x), 3) for x in n], spin_w_n=wn, rock_w_t=wt,
               patch_span_mm=float((r.max() if len(r) else 0) * 2e3), r_eff_mm=r_eff * 1e3,
               spin_decay_s=(abs(In * wn) / (mu * m * 9.81 * r_eff)) if r_eff > 1e-7 else float("inf"),
               KE_uJ=float((0.5 * m * V[:3] @ V[:3] + 0.5 * V[3:] @ Iw @ V[3:]) * 1e6))
print(json.dumps(out))
