"""Static feasibility LP for one body against its current solver-eligible contacts
(partners treated as fixed). Friction cone inner-linearised (16 facets), so
"feasible" is conservative. Reports min max-utilisation achievable (minimise s with
|t| <= s*mu*fn) i.e. the smallest uniform cone fraction that still balances
gravity+torque. s<=1 -> statically feasible: creep is solver non-convergence (M1).
usage: static_lp.py PILE_DIR SNAPSHOT NATIVE_SHA BODY [STEP_TICKS]"""
import json, sys, hashlib, math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
import legophys as l
d = Path(sys.argv[1]); snap = Path(sys.argv[2]); want = sys.argv[3]; b = int(sys.argv[4]); st = int(sys.argv[5]) if len(sys.argv) > 5 else 1
assert hashlib.sha256(Path(l._native.__file__).read_bytes()).hexdigest() == want
pile = json.loads((d / 'pile.json').read_text()); pieces = d.parent / 'pieces'
w = l.World.from_catalog_part((pieces / f"{pile['plan'][0]['part_id']}.json").read_text(), xyz=[0, 0, .1], wxyz=[1, 0, 0, 0])
w.reset(snap.read_bytes()); w.step(st)
fr = [1.0] + [json.loads((pieces / f"{r['part_id']}.json").read_text())['material']['friction'] for r in pile['plan']]
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
P = np.asarray(w.poses()); mp = w.body_mass_properties()
mpb = mp[b - 1] if isinstance(mp, list) else mp
print('mass props', mpb if not isinstance(mpb, dict) else {k: mpb[k] for k in mpb})
m = mpb['mass_kg'] if isinstance(mpb, dict) else mpb[0]
com_local = np.array(mpb.get('center_of_mass_m', mpb.get('com_local_m'))) if isinstance(mpb, dict) else np.zeros(3)
Rb = rot(P[b - 1][3:]); com = P[b - 1][:3] + Rb @ com_local
rows = []
for r in w.cached_pile_contact_geometry():
    if b not in r['pair'] or not r['solver_eligible']:
        continue
    a, c = r['pair']
    Ra = rot(P[a - 1][3:]) if a else np.eye(3); ta = P[a - 1][:3] if a else np.zeros(3)
    n1 = Ra @ np.array(r['normal_body1'])           # normal out of body1 toward body2
    if c == b:
        p = rot(P[c - 1][3:]) @ np.array(r['point_body2_m']) + P[c - 1][:3]; n = n1   # force on b along +n1
    else:
        p = Ra @ np.array(r['point_body1_m']) + ta; n = -n1
    rows.append((p, n, max(fr[a], fr[c]), a if c == b else c))
K = 16
cols = []  # per row: fn, then K tangential magnitudes along directions; |t| constraint via facets
A_eq = []; nv = 0; blocks = []
for p, n, mu, o in rows:
    t1 = np.cross(n, [1, 0, 0] if abs(n[0]) < .9 else [0, 1, 0]); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
    blocks.append((p, n, t1, t2, mu)); nv += 3   # fn, tx, ty
nv += 1  # s
W = np.zeros((6, nv)); i = 0
for p, n, t1, t2, mu in blocks:
    r_ = p - com
    for k, v in enumerate((n, t1, t2)):
        W[:3, i + k] = v; W[3:, i + k] = np.cross(r_, v)
    i += 3
g = np.array([0, 0, -9.81 * m]); b_eq = -np.concatenate([g, np.zeros(3)])
A_ub = []; b_ub = []; i = 0
for p, n, t1, t2, mu in blocks:
    for k in range(K):
        th = 2 * math.pi * k / K; row = np.zeros(nv)
        row[i + 1] = math.cos(th); row[i + 2] = math.sin(th); row[i] = 0; row[-1] = 0
        # cos*tx+sin*ty <= s*mu*fn  ->  cos*tx+sin*ty - s*mu*fn <= 0 is bilinear; fix via fn scaling: use s as cone fraction
        A_ub.append(row); b_ub.append(0)
    i += 3
# bilinear -> bisection on s
def feasible(s):
    Aub = []; i = 0
    for p, n, t1, t2, mu in blocks:
        for k in range(K):
            th = 2 * math.pi * k / K; row = np.zeros(nv - 1)
            row[i + 1] = math.cos(th); row[i + 2] = math.sin(th); row[i] = -s * mu * math.cos(math.pi / K)
            Aub.append(row)
        i += 3
    bounds = [(0, None) if j % 3 == 0 else (None, None) for j in range(nv - 1)]
    r = linprog(np.zeros(nv - 1), A_ub=np.array(Aub), b_ub=np.zeros(len(Aub)), A_eq=W[:, :-1], b_eq=b_eq, bounds=bounds, method='highs')
    return r.status == 0, r
print('tick', w.tick, 'rows', len(blocks), 'partners', sorted({o for *_, o in rows}), 'tilts', sorted({round(math.degrees(math.acos(min(1, abs(n[2])))), 1) for _, n, *_ in rows}))
ok, _ = feasible(1.0); print('feasible at full cone (inner 16-gon):', ok)
lo, hi = 0., 1.
if ok:
    for _ in range(30):
        mid = (lo + hi) / 2
        if feasible(mid)[0]: hi = mid
        else: lo = mid
    print('min uniform cone fraction needed:', round(hi, 4))
else:
    ok2, _ = feasible(50.0); print('feasible with mu*50 (geometry can hold at all):', ok2)
