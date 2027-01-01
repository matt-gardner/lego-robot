"""The piece's origin or its middle: which one lies on the goal in the 'done' states? CPU."""
import pickle

import numpy as np

import told_offset as o

states = pickle.loads(o.FILE.read_bytes())
for s in states:
    s['mid'] = float(np.linalg.norm(s['true']))
for group in ('panel, gone', 'two goals'):
    for says in ('done', 'short'):
        own = [s for s in states if s['group'] == group and s['says'] == says]
        print(group, says, len(own), {k: np.percentile([s[k] for s in own], [0, 50, 90, 100]).round(1).tolist() for k in ('off', 'mid')}, 'within 8 mm', {k: int(sum(s[k] <= 8 for s in own)) for k in ('off', 'mid')})
odd = [s for s in states if s['group'] == 'two goals' and s['says'] == 'done' and s['off'] > 8]
print('odd ones, origin / middle', [(round(s['off'], 1), round(s['mid'], 1)) for s in odd])
