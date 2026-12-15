"""Coalescing equivalence probe: two-leaf compound (boxes sharing an edge) resting/sliding on the table.
usage: coal_probe.py (wheel on PYTHONPATH)"""
import sys, json
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
import numpy as np
from lp_scene import Scene, manifest
m = manifest('twobox', [('box', [-0.004, 0, 0], [0.004, 0.004, 0.002]), ('box', [0.004, 0, 0], [0.004, 0.004, 0.002])])
for vx in (0.0, 0.05):
    sc = Scene(); sc.add(m, [0, 0, 0.002 + 1e-6])
    w = sc.build()
    if vx:
        w.set_velocities([[vx, 0, 0, 0, 0, 0]])
    for t in range(500):
        w.step(1)
    p = np.asarray(w.poses())[0]; v = np.asarray(w.velocities())[0]
    print('vx0', vx, 'pos mm', np.round(p[:3] * 1000, 4), 'v mm/s', np.round(v[:3] * 1000, 4), 'rows', len(w.current_contacts()))
