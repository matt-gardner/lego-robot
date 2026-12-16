"""Energy of one body over time in a cold rebuild of a generation attempt (wheel on PYTHONPATH).
usage: body_energy.py ATTEMPT_DIR BODY_INDEX(0-based) [ticks=1000] [every=50]"""
import json, sys, os
sys.path.insert(0, os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests'))
import numpy as np
from lp_scene import Scene
dd, i = sys.argv[1], int(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1000; E = int(sys.argv[4]) if len(sys.argv) > 4 else 50
d = json.load(open(os.path.join(dd, 'pile.json')))
sc = Scene()
for pl, p in zip(d['plan'], d['final_poses_xyzwxyz']):
    sc.add(json.load(open(os.path.join(dd, '..', 'pieces', pl['part_id'] + '.json'))), p[:3], p[3:])
w = sc.build(); w.set_velocities(d['final_velocities'])
mp = w.body_mass_properties()[i]; m = mp['mass_kg']; Ib = np.array(mp['tensor_kg_m2']); c = np.array(mp['center_of_mass_m'])
def R(q):
    a, b, cc, e = q
    return np.array([[1-2*(cc*cc+e*e), 2*(b*cc-a*e), 2*(b*e+a*cc)], [2*(b*cc+a*e), 1-2*(b*b+e*e), 2*(cc*e-a*b)], [2*(b*e-a*cc), 2*(cc*e+a*b), 1-2*(b*b+cc*cc)]])
for t in range(T + 1):
    if t % E == 0:
        P = np.asarray(w.poses())[i]; V = np.asarray(w.velocities())[i]
        Rm = R(P[3:]); Iw = Rm @ Ib @ Rm.T; zc = (P[:3] + Rm @ c)[2]
        ke = 0.5 * m * V[:3] @ V[:3] + 0.5 * V[3:] @ Iw @ V[3:]
        print(t, 'E_uJ %.3f  KE %.3f  PE(rel) %.3f  zc_mm %.3f' % ((ke + m * 9.81 * zc) * 1e6, ke * 1e6, m * 9.81 * zc * 1e6, zc * 1e3))
    w.step(1)
