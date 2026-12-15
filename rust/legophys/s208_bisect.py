"""s208 whole-pile Rapier ingredient bisect: #6/#8 max displacement over 1 s.
usage: s208_bisect.py"""
import sys, json, os
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
os.environ.setdefault('FASTTESTS_RAPIER', '/workspace/target-oracle/release/fasttests-oracle-rapier')
import numpy as np
from frozen import load_state
from lp_scene import Scene
import oracles
st = load_state(f'{FT}/states/warm067_s208_t12000.json')
sc = Scene()
for b in st['bodies']:
    p = b['pose_xyz_wxyz']; sc.add(json.load(open(b['manifest_path'])), p[:3], p[3:])
def run(it=None, **extra):
    fr = oracles.rapier_run(sc, 500, fixed=(), record_every=50, iterations=it, extra=extra)
    R = np.array([[b[:3] for b in f['bodies']] for f in fr])
    m = np.linalg.norm(R - R[0], axis=2).max(0) * 1e3
    return round(float(m[5]), 3), round(float(m[7]), 3), round(float(np.median(m)), 4)
for name, it, ex in [('default', None, {}),
                     ('coulomb', None, {'friction_model': 'coulomb'}),
                     ('1 substep', 1, {}),
                     ('coulomb + 1 substep', 1, {'friction_model': 'coulomb'}),
                     ('lego-scale: lu 0.001, freq 700, 8 substeps', 8, {'length_unit': 0.001, 'contact_natural_frequency': 700.}),
                     ('lego-scale + coulomb', 8, {'length_unit': 0.001, 'contact_natural_frequency': 700., 'friction_model': 'coulomb'}),
                     ('no warmstart', None, {'warmstart_coefficient': 0.0}),
                     ('tube_segments 96', None, {'tube_segments': 96})]:
    print(f'{name:45s} #6, #8, median mm:', run(it, **ex), flush=True)
