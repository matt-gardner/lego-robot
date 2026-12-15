"""Triage-state mover trace: per 0.1 s displacement of body ID (1-based) and its loaded contacts (wheel on PYTHONPATH).
usage: triage_trace.py STATE.json BODY_ID [S=2]"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
bid = int(sys.argv[2]); S = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b.get('vel', [0] * 6) for b in st['bodies']])
i = bid - 1
names = [b.get('name', '') for b in st['bodies']]
p0 = np.array(w.poses())[i, :3]
for k in range(int(S / 0.1)):
    w.step(50)
    p = np.array(w.poses())[i]; v = np.array(w.velocities())[i]
    rows = [r for r in w.cached_pile_contact_geometry() if bid in tuple(r['pair'])]
    agg = {}
    for r in rows:
        key = (tuple(r['pair']), tuple(r['subshapes']))
        imp = float(np.linalg.norm(r['solver_impulse_world_ns']))
        if imp > 0 or r['solver_eligible']:
            a = agg.setdefault(key, [0.0, 1e9]); a[0] += imp; a[1] = min(a[1], r['signed_gap_m'])
    print('%.1f d %.4f mm |v| %.2f mm/s |w| %.3f' % ((k + 1) * 0.1, np.linalg.norm(p[:3] - p0) * 1000, np.linalg.norm(v[:3]) * 1000, np.linalg.norm(v[3:])),
          sorted([(k_[0], k_[1], round(a[0] * 1e6, 1), round(a[1] * 1e6, 1)) for k_, a in agg.items()], key=lambda x: -x[2])[:6])
