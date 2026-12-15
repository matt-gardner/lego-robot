"""Cold from a hard068 s225 state: deepest 6881a-1126pt0 overlap over S seconds (every 5 ticks).
usage: s225_cold.py STATE [S=1.5]  (wheel with set_velocities on PYTHONPATH)"""
import json, sys, hashlib
sys.path.insert(0, '/workspace/lego-physics-fasttests/rust/legophys/fasttests')
from lp_scene import Scene
import legophys
st = json.load(open(sys.argv[1])); S = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
names = [b['name'] for b in st['bodies']]
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b['vel'] for b in st['bodies']])
a, b = names.index('6881a') + 1, names.index('1126pt0') + 1
worst = 0.0; last = 0.0
for k in range(int(S / 0.002) // 5):
    w.step(5)
    d = [-c[2] for c in w.current_contacts() if sorted(c[:2]) == sorted([a, b])]
    last = max(d) * 1e3 if d else 0.0
    worst = max(worst, last)
print(hashlib.sha256(open(legophys._native.__file__, 'rb').read()).hexdigest()[:8], 'pair overlap worst %.3f mm, final %.3f mm' % (worst, last))
