"""PGS convergence diag on a triage state (wheel built with LEGOPHYS_DIAG_PGS support on PYTHONPATH).
usage: LEGOPHYS_DIAG_PGS=1 pgs_diag.py STATE.json T0 T1   (stderr: one PGS line per substep for ticks T0..T1)"""
import json, sys, os
FT = os.environ.get('FT', '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
sys.path.insert(0, FT)
from frozen import load_state
from lp_scene import Scene
st = load_state(os.path.join(FT, 'states', sys.argv[1]))
t0, t1 = int(sys.argv[2]), int(sys.argv[3])
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b.get('vel', [0] * 6) for b in st['bodies']])
d = os.environ.pop('LEGOPHYS_DIAG_PGS', None)
w.step(t0)
os.environ['LEGOPHYS_DIAG_PGS'] = d or '1'
for t in range(t0, t1):
    print('TICK', t + 1, file=sys.stderr, flush=True)
    w.step(1)
