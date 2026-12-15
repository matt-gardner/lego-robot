"""Harvested scene: target velocity direction and friction-cone usage of its rows (wheel on PYTHONPATH).
usage: cone_use.py STATE TARGET DYN FROZEN [ticks] [every]"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
tgt = int(sys.argv[2]); dyn = [int(x) for x in sys.argv[3].split(',') if x]; fz = [int(x) for x in sys.argv[4].split(',') if x]
T = int(sys.argv[5]) if len(sys.argv) > 5 else 400; E = int(sys.argv[6]) if len(sys.argv) > 6 else 50
sc, ids, _ = extract(st, [tgt], frozen=fz, dynamic=dyn)
w = sc.build(); i = ids[tgt]; bid = i + 1
def rot(q):
    w_, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w_*z), 2*(x*z+w_*y)], [2*(x*y+w_*z), 1-2*(x*x+z*z), 2*(y*z-w_*x)], [2*(x*z-w_*y), 2*(y*z+w_*x), 1-2*(x*x+y*y)]])
p0 = np.array(w.poses())[i, :3]
for t in range(T):
    w.step(1)
    if (t + 1) % E:
        continue
    P = np.array(w.poses()); v = np.array(w.velocities())[i]
    tot_n = 0; tot_t = 0; sat = 0; n_rows = 0
    for r in w.cached_pile_contact_geometry():
        if bid not in tuple(r['pair']):
            continue
        J = np.asarray(r['solver_impulse_world_ns'])
        if np.linalg.norm(J) == 0:
            continue
        a = r['pair'][0]
        n = (rot(P[a - 1][3:]) if a > 0 else np.eye(3)) @ np.asarray(r['normal_body1'])
        ln = J @ n; lt = np.linalg.norm(J - n * ln)
        n_rows += 1; tot_n += ln; tot_t += lt
        if ln > 0 and lt > 0.98 * 0.5 * ln:
            sat += 1
    d = P[i, :3] - p0
    print(t + 1, 'disp mm', np.round(d * 1e3, 3), 'v mm/s', np.round(v[:3] * 1e3, 3), 'rows', n_rows, 'sat(>0.98*0.5)', sat, 'sum|t|/sum n %.3f' % (tot_t / max(tot_n, 1e-12)))
