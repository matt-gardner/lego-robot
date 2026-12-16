"""drop_rebound corner on 3001: per-tick rows of the impacting pair + part speed/spin (wheel on PYTHONPATH).
usage: corner_rows.py PART H T0 T1"""
import sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
import numpy as np
import drop_rebound as d
part, h, t0, t1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
sc, i = d.scene(part, h, 'corner', '3001')
w = sc.build()
w.step(t0)
for t in range(t0, t1):
    w.step(1)
    v = np.asarray(w.velocities())[i]
    rows = [(tuple(r['pair']), tuple(r['subshapes']), np.round(r['normal_body1'], 2).tolist(), round(r['signed_gap_m'] * 1e6, 1),
             round(float(np.linalg.norm(r['solver_impulse_world_ns'])) * 1e6, 1)) for r in w.cached_pile_contact_geometry()
            if (i + 1) in tuple(r['pair']) and r['signed_gap_m'] < float(os.environ.get('GAPMAX', '2e-4'))]
    print(t + 1, 'vz %.3f |w| %.1f' % (v[2], np.linalg.norm(v[3:])), [r for r in rows if r[0] == (1, 2) and r[1] == (9, 0)][:8])
