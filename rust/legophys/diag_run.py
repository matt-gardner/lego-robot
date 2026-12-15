"""Step a portable state tick by tick (stderr carries native DIAGPAIR lines); marks ticks.
usage: LEGOPHYS_DIAG_PAIR=a,b diag_run.py STATE TICKS"""
import json, sys
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
from lp_scene import Scene
st = json.load(open(sys.argv[1])); T = int(sys.argv[2])
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build()
w.set_velocities([b.get('vel', [0] * 6) for b in st['bodies']])
for t in range(1, T + 1):
    print(f'DIAGPAIR ======== TICK {t}', file=sys.stderr, flush=True)
    w.step(1)
