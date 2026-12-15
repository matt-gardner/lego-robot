"""Gap-window freeze probe (fast-test helper's incline_slide_gap_sweep): per gap, contact rows
after tick 1 and the velocity after 1/100 ticks. usage: gap_probe.py (wheel on PYTHONPATH)"""
import math, sys
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
import legophys
from scenes import incline_scene

th = math.radians(35)
n = np.array([-math.sin(th), 0, math.cos(th)])
sc, d = incline_scene(th, s=0.2, length=0.24)
(me, xe, qe), (mb, xb, qb) = sc.items
for g in [0.0, 4.4e-9, 4.9e-9, 5.9e-9, 6.85e-9, 7.3e-9, 1e-6]:
    w = legophys.World.from_catalog_part(me, xyz=[0, 0, 0], wxyz=qe)
    w.add_catalog_part(mb, list(np.asarray(xb) + g * n), qb)
    w.step(1)
    rows = w.cached_pile_contact_geometry()
    v1 = np.array(w.velocities())[1]
    w.step(99)
    v = np.array(w.velocities())[1]
    print(f'g={g:.2e} rows={len(rows)} v1={np.round(v1[:3], 5).tolist()} w1={np.round(v1[3:], 5).tolist()} v100={np.linalg.norm(v[:3]):.4f}')
    for r in rows[:6]:
        print('   ', {k: (round(r[k] * 1e9, 3) if k == 'signed_gap_m' else r[k]) for k in ('pair', 'signed_gap_m', 'solver_eligible', 'normal_body1') if k in r})
