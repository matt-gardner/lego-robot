"""Harvested-scene contact trace: target + dynamic free, frozen ring (as scenes._harvested). Wheel on PYTHONPATH.
usage: harvest_rows.py STATE TARGET DYN(comma) FROZEN(comma) [ticks=1000] [every=50]"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
from frozen import load_state, extract
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
tgt = int(sys.argv[2]); dyn = [int(x) for x in sys.argv[3].split(',') if x]; fz = [int(x) for x in sys.argv[4].split(',') if x]
T = int(sys.argv[5]) if len(sys.argv) > 5 else 1000; E = int(sys.argv[6]) if len(sys.argv) > 6 else 50
sc, ids, _ = extract(st, [tgt], frozen=fz, dynamic=dyn)
w = sc.build()
i = ids[tgt]; bid = i + 1
p0 = np.array(w.poses())[i, :3]
for t in range(T):
    w.step(1)
    if (t + 1) % E:
        continue
    v = np.array(w.velocities())[i]
    rows = {}
    for r in w.cached_pile_contact_geometry():
        if bid in tuple(r['pair']):
            imp = float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6
            k = (tuple(r['pair']), tuple(r['subshapes']))
            a = rows.setdefault(k, [0., 1e9, 0]); a[0] += imp; a[1] = min(a[1], r['signed_gap_m'] * 1e6); a[2] += 1
    print(t + 1, 'd %.3f mm v %.2f mm/s' % (np.linalg.norm(np.array(w.poses())[i, :3] - p0) * 1000, np.linalg.norm(v[:3]) * 1000),
          sorted([(k[0], k[1], round(a[0], 1), round(a[1], 1), a[2]) for k, a in rows.items() if a[0] > 0.5], key=lambda x: -x[2])[:5])
