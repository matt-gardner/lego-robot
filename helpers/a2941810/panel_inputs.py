"""Can the model tell 'done' from 'short' with the hand gone? The push panel asks each moment twice with one picture and two goals; here: what of the inputs differs, and does the picture show the piece. CPU."""
from pathlib import Path
import pickle

import numpy as np

rows = pickle.loads((Path(__file__).parent / 'push-panel.pkl').read_bytes())
print('inputs', {k: np.asarray(v).shape for k, v in rows[0]['sample'].items() if not isinstance(v, str)})
pairs = {}
for r in rows:
    pairs.setdefault((r['id'], r['moment']), {})[r['state']] = r
for moment in ('at the piece', 'leaving', 'gone'):
    own, off, seen = [p for (_, m), p in pairs.items() if m == moment], {}, {}
    for p in own:
        for k, v in p['done']['sample'].items():
            a, b = np.asarray(v), np.asarray(p['short']['sample'][k])
            if a.dtype.kind in 'fiub':
                off.setdefault(k, []).append(float(np.abs(a.astype(float) - b.astype(float)).max()))
        for s in ('done', 'short'):
            for k in ('entity_box', 'entity_visibility'):
                if k in p[s]['sample']:
                    seen.setdefault((s, k), []).append(np.asarray(p[s]['sample'][k], float).reshape(-1))
    print('\n==', moment, len(own), 'pairs; largest difference of each input between the two goals: median and share of pairs where it differs')
    print({k: (round(float(np.median(v)), 4), round(float(np.mean(np.array(v) > 1e-6)), 2)) for k, v in off.items() if max(v) > 0})
    for (s, k), v in seen.items():
        print(s, k, 'median of each number', np.median(np.array(v), 0).round(3).tolist()[:24])
    for p in own[:2]:
        for s in ('done', 'short'):
            print('  e.g.', s, {k: np.asarray(p[s]['sample'][k], float).round(3).tolist() for k in ('entity_box', 'entity_visibility') if k in p[s]['sample']})
