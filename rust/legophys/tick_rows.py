"""Per-tick contact rows of body BID (1-based) between ticks T0..T1 (wheel on PYTHONPATH).
usage: tick_rows.py STATE.json BID T0 T1 [min_impulse_uNs=1]"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
bid, t0, t1 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mi = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b.get('vel', [0] * 6) for b in st['bodies']])
w.step(t0)
for t in range(t0, t1):
    w.step(1)
    v = np.asarray(w.velocities())[bid - 1]
    rows = []
    for r in w.cached_pile_contact_geometry():
        if bid in tuple(r['pair']):
            imp = float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6
            if imp >= mi or (r['solver_eligible'] and r['signed_gap_m'] < 0):
                rows.append((tuple(r['pair']), tuple(r['subshapes']), np.round(np.array(r['point_body1_m']) * 1000, 2).tolist(),
                             np.round(r['normal_body1'], 3).tolist(), round(r['signed_gap_m'] * 1e6, 1), round(imp, 1)))
    print(t + 1, 'v %.2f mm/s w %.3f' % (np.linalg.norm(v[:3]) * 1000, np.linalg.norm(v[3:])), 'n', len(rows))
    for r in rows:
        print('   ', r)
