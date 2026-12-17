"""Static LP for an accepted pile's cold-start creep (adapted from physics-stress-robust/s1161/s1161_lp.py):
cold rebuild from pile.json final poses with ZERO velocities (the rl-rest cold mode), rim static boxes added.
Dynamic set = bodies moving > 50 um over ticks 1000..3000, plus env FORCE_BODY (0-based plan index).
usage (run from the fasttests dir): lp.py PILE_DIR T [GAP_um=20]"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import linprog
from lp_scene import Scene
att = sys.argv[1]; T = int(sys.argv[2]); GAP = float(sys.argv[3]) if len(sys.argv) > 3 else 20.
pj = json.load(open(att + '/pile.json')); pieces = os.path.dirname(att) + '/pieces'
mans = [json.load(open(f"{pieces}/{p['part_id']}.json")) for p in pj['plan']]
sc = Scene()
for m, ps in zip(mans, pj['final_poses_xyzwxyz']): sc.add(m, ps[:3], ps[3:])
w = sc.build()
for g in pj.get('static_geometry', []): w.add_static_box(g['pos'], g['half_size'], g['quat'], None)
w.set_velocities([[0.0] * 6 for _ in pj['plan']])
def R(q):
    a, b_, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b_*c-d*a), 2*(b_*d+c*a)], [2*(b_*c+d*a), 1-2*(b_*b_+d*d), 2*(c*d-b_*a)], [2*(b_*d-c*a), 2*(c*d+b_*a), 1-2*(b_*b_+c*c)]])
w.step(1000); S = np.asarray(w.poses()).copy(); w.step(2000); P1 = np.asarray(w.poses()).copy()
force = {int(x) for x in os.environ.get("FORCE_BODY", "").split(",") if x}
dyn = sorted(set(np.where(np.linalg.norm(P1[:, :3] - S[:, :3], axis=1) * 1e6 > 50)[0].tolist()) | force)
if os.environ.get("ONLY_FORCED"):
    dyn = sorted(force)  # single-body LP: neighbours treated as fixed supports
print("dynamic:", [(b, pj['plan'][b]['part_id'], round(float(np.linalg.norm(P1[b, :3] - S[b, :3]) * 1e3), 3)) for b in dyn])
# rebuild to tick T (deterministic)
w = sc.build()
for g in pj.get('static_geometry', []): w.add_static_box(g['pos'], g['half_size'], g['quat'], None)
w.set_velocities([[0.0] * 6 for _ in pj['plan']])
w.step(T); P = np.asarray(w.poses())
didx = {b + 1: i for i, b in enumerate(dyn)}   # engine id -> equation block
com = {}
for b in dyn:
    com[b + 1] = R(P[b, 3:]) @ np.array(mans[b]['inertial']['center_of_mass_m']) + P[b, :3]
C = []; kown = 0.
for c in w.cached_pile_contact_geometry():
    if (not c['solver_eligible'] and not os.environ.get('LP_ALL')) or c['signed_gap_m'] * 1e6 > GAP: continue
    e1, e2 = c['pair']
    if e1 not in didx and e2 not in didx: continue
    if e1 and e1 - 1 < len(mans):
        n = R(P[e1 - 1, 3:]) @ np.array(c['normal_body1']); p = R(P[e1 - 1, 3:]) @ np.array(c['point_body1_m']) + P[e1 - 1, :3]
    else:
        n = np.array(c['normal_body1']); p = R(P[e2 - 1, 3:]) @ np.array(c['point_body2_m']) + P[e2 - 1, :3]
    n = n / np.linalg.norm(n)
    C.append((e1, e2, p, n))
    J = np.array(c['solver_impulse_world_ns']); jn = J @ n
    if jn > 1e-9: kown = max(kown, np.linalg.norm(J - jn * n) / (0.5 * jn))
NF = 8
def feasible(k):
    nb = len(dyn); nv = len(C) * (1 + NF)    # per contact: N (normal) and NF pyramid edge weights
    Aeq = np.zeros((6 * nb, nv)); beq = np.zeros(6 * nb)
    for i, b in enumerate(dyn):
        m = mans[b]['inertial']['mass_kg']; beq[6 * i + 2] = m * 9.81   # sum F = -W => F_z = +m g
    for j, (e1, e2, p, n) in enumerate(C):
        t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < .9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        dirs = [n] + [n * 0 + k * 0.5 * np.cos(np.pi / 4 * (s + .5)) / np.cos(np.pi / 8) * t1 + k * 0.5 * np.sin(np.pi / 4 * (s + .5)) / np.cos(np.pi / 8) * t2 for s in range(NF)]
        # pyramid: force = N n + sum_s a_s (k mu cos(pi/8)) d_s with sum a_s <= N  (inscribed via cos(pi/8))
        for sgn, e in ((-1, e1), (1, e2)):   # force on body2 is +, on body1 -
            if e not in didx: continue
            i = didx[e]; r = p - com[e]
            for q, d in enumerate(dirs):
                d = np.array(d) * (np.cos(np.pi / 8) ** 2 if q else 1)
                col = j * (1 + NF) + q
                Aeq[6 * i:6 * i + 3, col] += sgn * d
                Aeq[6 * i + 3:6 * i + 6, col] += sgn * np.cross(r, d)
    Aub = np.zeros((len(C), nv))
    for j in range(len(C)):
        Aub[j, j * (1 + NF)] = -1; Aub[j, j * (1 + NF) + 1:(j + 1) * (1 + NF)] = 1
    res = linprog(np.zeros(nv), A_ub=Aub, b_ub=np.zeros(len(C)), A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method="highs")
    return res.status == 0
print(f"tick {T}: dynamic bodies {len(dyn)}, contacts {len(C)} (gap <= {GAP} um); legophys own max |Jt|/(mu Jn) = {kown:.3f}")
if os.environ.get("LP_DIAG") == "1":
    # slack version at k=1: minimise total |residual| per body equation; report bodies that cannot balance
    import types
    k = float(os.environ.get("LP_K", "1"))
    nb = len(dyn); nv = len(C) * (1 + NF)
    feasible.__globals__['_diag'] = True
    # rebuild Aeq/beq by copying feasible's body (inline)
    Aeq = np.zeros((6 * nb, nv)); beq = np.zeros(6 * nb)
    for i, b in enumerate(dyn): beq[6 * i + 2] = mans[b]['inertial']['mass_kg'] * 9.81
    for j, (e1, e2, p, n) in enumerate(C):
        t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < .9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        dirs = [n] + [k * 0.5 * np.cos(np.pi / 4 * (s + .5)) / np.cos(np.pi / 8) * t1 + k * 0.5 * np.sin(np.pi / 4 * (s + .5)) / np.cos(np.pi / 8) * t2 for s in range(NF)]
        for sgn, e in ((-1, e1), (1, e2)):
            if e not in didx: continue
            i = didx[e]; r = p - com[e]
            for q, d in enumerate(dirs):
                d = np.array(d) * (np.cos(np.pi / 8) ** 2 if q else 1); col = j * (1 + NF) + q
                Aeq[6 * i:6 * i + 3, col] += sgn * d; Aeq[6 * i + 3:6 * i + 6, col] += sgn * np.cross(r, d)
    ne = 6 * nb; scale = np.repeat([[1, 1, 1, 100, 100, 100]], nb, 0).ravel()   # torque rows in N*m -> scale ~ 1/lever
    A2 = np.hstack([Aeq * scale[:, None], np.eye(ne), -np.eye(ne)])
    Aub = np.zeros((len(C), nv + 2 * ne))
    for j in range(len(C)): Aub[j, j * (1 + NF)] = -1; Aub[j, j * (1 + NF) + 1:(j + 1) * (1 + NF)] = 1
    res = linprog(np.r_[np.zeros(nv), np.ones(2 * ne)], A_ub=Aub, b_ub=np.zeros(len(C)), A_eq=A2, b_eq=beq * scale, bounds=[(0, None)] * (nv + 2 * ne), method="highs")
    sl = (res.x[nv:nv + ne] - res.x[nv + ne:]).reshape(nb, 6)
    for i, b in enumerate(dyn):
        wt = mans[b]['inertial']['mass_kg'] * 9.81
        if np.abs(sl[i]).max() > 1e-3 * wt:
            ncon = sum(1 for (e1, e2, p, n) in C if b + 1 in (e1, e2))
            print(f"  py {b} {mans[b]['part_id']} weight {wt*1e3:.2f} mN contacts {ncon} residual F mN {np.round(sl[i,:3]*1e3,3)} tau(x100) mN {np.round(sl[i,3:]*1e3,3)}")
    sys.exit()
lo, hi = 0., 4.
if not feasible(hi): print("infeasible even at k=4 (contact set cannot hold the cluster)"); sys.exit()
for _ in range(14):
    mid = (lo + hi) / 2
    if feasible(mid): hi = mid
    else: lo = mid
print(f"min friction scale k for a static solution: {hi:.3f} (k<=1 => statically holdable with mu=0.5)")
