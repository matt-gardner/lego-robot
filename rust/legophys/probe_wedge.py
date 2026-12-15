"""Trace s203_wedge_partner_dynamic on the loaded wheel: per 10 ticks, #9 and #21
velocity/height and their eligible rows (partner, count, sum Jn, at-cone, gap).
usage: probe_wedge.py [TICKS]"""
import sys, json, math
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
from frozen import load_state, extract
from scenes import contact_ring
import legophys
HERE = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
st = load_state(f'{HERE}/states/s203_tick14000.json')
ring = contact_ring(st, [21, 9])
sc, ids, frozen = extract(st, [21], frozen=ring, dynamic=[9])
w = sc.build()
names = {v + 1: k for k, v in ids.items()}; names[1] = 'env'; names[0] = 'table'
print('scene ids', ids, '-> world index = scene id + 1; ring', ring)
T = int(sys.argv[1]) if len(sys.argv) > 1 else 300
def rot(q):
    a, b_, c, e = q
    return np.array([[1-2*(c*c+e*e), 2*(b_*c-a*e), 2*(b_*e+a*c)], [2*(b_*c+a*e), 1-2*(b_*b_+e*e), 2*(c*e-a*b_)], [2*(b_*e-a*c), 2*(c*e+a*b_), 1-2*(b_*b_+c*c)]])
P0 = np.asarray(w.poses())
for k in range(T):
    w.step(1)
    if k % 10 and k > 3:
        continue
    P = np.asarray(w.poses()); V = np.asarray(w.velocities())
    line = [w.tick]
    for orig in (9, 21):
        i = ids[orig] + 1
        rows = {}
        for r in w.cached_pile_contact_geometry():
            if i not in r['pair'] or not r['solver_eligible']:
                continue
            o = r['pair'][0] if r['pair'][1] == i else r['pair'][1]
            a = r['pair'][0]
            n = (rot(P[a - 1][3:]) if a else np.eye(3)) @ np.array(r['normal_body1'])
            J = np.array(r['solver_impulse_world_ns']); jn = float(J @ n); jt = float(np.linalg.norm(J - jn * n))
            e = rows.setdefault(names.get(o, o), [0, 0., 0, 1.])
            e[0] += 1; e[1] += jn * 1e6; e[2] += int(jn > 0 and jt >= .999 * .5 * jn); e[3] = min(e[3], r['signed_gap_m'] * 1e6)
        d = (P[i - 1][:3] - P0[i - 1][:3]) * 1e3
        line.append(f"#{orig} d_mm {np.round(d, 3).tolist()} v_mm_s {np.round(V[i - 1][:3] * 1e3, 2).tolist()} w {np.round(V[i - 1][3:], 3).tolist()} rows {{{', '.join(f'{p}:{v[0]}r/{v[1]:.1f}uNs/cone{v[2]}/gap{v[3]:.1f}um' for p, v in rows.items())}}}")
    print(*line, sep='\n  ', flush=True)
