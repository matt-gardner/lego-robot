"""s1005 rocker energy/contact trace for pair (11,23) on the cold rebuild (wheel on PYTHONPATH).
usage: s1005_rocker_trace.py PILE_DIR [ticks=100] [every=10]"""
import json, sys, os
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
from lp_scene import Scene
d_ = sys.argv[1]
T = int(sys.argv[2]) if len(sys.argv) > 2 else 100
E = int(sys.argv[3]) if len(sys.argv) > 3 else 10
d = json.load(open(os.path.join(d_, 'pile.json')))
pieces = os.path.join(d_, 'pieces')
sc = Scene()
for pl, p in zip(d['plan'], d['final_poses_xyzwxyz']):
    sc.add(json.load(open(os.path.join(pieces, pl['part_id'] + '.json'))), p[:3], p[3:])
w = sc.build()
v = np.zeros((30, 6)); v[22] = np.asarray(d['final_velocities'][22])
w.set_velocities(v.tolist())
for t in range(T):
    w.step(1)
    if t % E:
        continue
    vv = np.asarray(w.velocities())[22]
    rows = [r for r in w.cached_pile_contact_geometry() if tuple(r['pair']) == (11, 23)]
    act = [(tuple(r['subshapes']), round(r['signed_gap_m'] * 1e6, 1), round(float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6, 2))
           for r in rows if r['solver_eligible'] or np.linalg.norm(r['solver_impulse_world_ns']) > 0]
    print(t, 'w', np.round(vv[3:], 2), 'z %.4f' % (np.asarray(w.poses())[22, 2] * 1000), act)
