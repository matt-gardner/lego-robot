"""Rapier ingredient bisect on a harvested fast-suite scene: Rapier default ->
legophys rapier-mode parameters, one knob at a time. Reports target displacement (mm, 2 s).
usage: rapier_bisect.py SEED_TAG(e.g. s426) [target]"""
import sys, json, os
FT = '/workspace/lego-physics-fasttests/rust/legophys/fasttests'
sys.path.insert(0, FT)
os.environ.setdefault('FASTTESTS_RAPIER', '/workspace/target-oracle/release/fasttests-oracle-rapier')
import numpy as np
from frozen import load_state, extract
import oracles
tag = sys.argv[1]
specs = [s for s in json.load(open(os.path.join(FT, 'harvested.json'))) if f'_{tag}_' in s['state'] or f'{tag}_' in s['state']]
if len(sys.argv) > 2:
    specs = [s for s in specs if s['target'] == int(sys.argv[2])]
spec = specs[0]
st = load_state(os.path.join(FT, 'states', spec['state']))
sc, ids, _ = extract(st, [spec['target']], frozen=spec['frozen'], dynamic=spec['dynamic'])
i = ids[spec['target']]
print('scene', spec['state'], 'target', spec['target'], spec['name'], 'limit', spec.get('limit_mm', 1.0))
def run(iterations=None, **extra):
    fr = oracles.rapier_run(sc, 1000, record_every=25, iterations=iterations, extra=extra)
    R = np.array([[b[:3] for b in f['bodies']] for f in fr])
    return float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
LEGO = dict(length_unit=0.001)
variants = [
    ('rapier default (length_unit 0.01, freq 30, 4 substeps, simplified)', {}, None),
    ('length_unit 0.001', LEGO, None),
    ('freq 700', dict(contact_natural_frequency=700.), None),
    ('8 substeps', {}, 8),
    ('freq 700 + 8 substeps', dict(contact_natural_frequency=700.), 8),
    ('freq 700 + 8 substeps + length_unit 0.001', dict(contact_natural_frequency=700., **LEGO), 8),
    ('... + coulomb', dict(contact_natural_frequency=700., friction_model='coulomb', **LEGO), 8),
    ('freq 30 + 8 substeps + length_unit 0.001', dict(**LEGO), 8),
]
for name, extra, it in variants:
    try:
        print(f'{name:60s} {run(it, **extra):9.4f} mm', flush=True)
    except Exception as e:
        print(name, 'ERROR', repr(e)[:200])
