"""Harvested scene per-tick rows for one pair (wheel on PYTHONPATH).
usage: harvest_pair_ticks.py STATE TARGET DYN FROZEN A B T0 T1"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
tgt = int(sys.argv[2]); dyn = [int(x) for x in sys.argv[3].split(',') if x]; fz = [int(x) for x in sys.argv[4].split(',') if x]
A, B, t0, t1 = (int(x) for x in sys.argv[5:9])
sc, ids, _ = extract(st, [tgt], frozen=fz, dynamic=dyn)
print('ids', ids)
w = sc.build(); i = ids[tgt]
w.step(t0)
for t in range(t0, t1):
    w.step(1)
    v = np.array(w.velocities())[i]
    rows = [(tuple(r['subshapes']), np.round(np.array(r['point_body1_m']) * 1e3, 2).tolist(), np.round(r['normal_body1'], 3).tolist(),
             round(r['signed_gap_m'] * 1e6, 1), round(float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6, 1), r['solver_eligible'])
            for r in w.cached_pile_contact_geometry() if tuple(r['pair']) == (A, B)]
    print(t + 1, 'v %.2f' % (np.linalg.norm(v[:3]) * 1e3), rows)
