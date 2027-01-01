"""How large does a render process's part library get as new piles come? CPU only."""
import json, os, sys, time
import numpy as np, mitsuba as mi
mi.set_variant('scalar_rgb')
from pathlib import Path
from so101.trajectory_data import load_trajectory
from so101 import wrist_renderer as w
D = Path(os.environ['LEGO_ROOT']); v = json.loads((D/'data/sft/revisions'/json.loads((D/'data/sft/CURRENT.json').read_text())['revision']/'collection.json').read_bytes())
names = sorted(r['trajectory'] for r in v['recordings'].values() if r['command'] == 'grasp'); rng = np.random.default_rng(0); lib = w.PartLibrary(); n = 0; b = time.time(); first = []; big = []
for name in rng.permutation(names):
    t = load_trajectory(D/'data/trajectories'/name)
    if len(t.parts) >= 40: continue
    a = time.time(); size = sum(len(lib.part(p['part_id'], p['frame'])[0]) for p in t.parts); first.append(time.time() - a); big.append(size); n += 1
    if n in (12, 25, 50, 100, 200, 400):
        total = sum(x.nbytes for g in lib.cache.values() for x in g); print(n, 'piles,', len(lib.cache), 'parts,', round(total / 1e9, 2), 'GB; ldraw text cache', {k: len(x) for k, x in vars(lib.ldraw).items() if hasattr(x, '__len__') and not isinstance(x, (str, bytes))}, '| decoding a pile', round(np.mean(first[-12:]) * 1e3), 'ms', flush=True)
    if n == 400: break
print('triangles in a pile: median', int(np.median(big)), 'max', max(big), 'capacity 225000')
