"""Are the directions of told_offset.py the ones the model was told, and which states are odd? CPU."""
import collections
import pickle

import numpy as np

import told_offset as o

states = pickle.loads(o.FILE.read_bytes())
first = states[0]['sample']
print({k: np.shape(first[k]) for k in ('entity_box', 'roles', 'entity_visibility')}, 'roles', first['roles'], '\n', np.asarray(first['entity_box'], float).round(3), '\n', np.array(states[0]['told']).round(3))
worst = []
for s in states:
    if s['sample']:
        rows = np.asarray(s['sample']['entity_box'], float).reshape(4, -1)
        worst.append([min(np.abs(row[:3] - told).max() for row in rows) for told in s['told']])
print('largest difference of a told direction from the nearest row, piece and goal', np.max(worst, 0), 'over', len(worst))
two = [s for s in states if s['group'] == 'two goals']
print('two goals: done more than 8 mm off', [round(s['off'], 1) for s in two if s['says'] == 'done' and s['off'] > 8], '| short under 8 mm', [round(s['off'], 1) for s in two if s['says'] == 'short' and s['off'] < 8], '| states', len(two) // 2, 'piles', len({s['pile'] for s in two}))
print('high pieces (15 mm and more)', collections.Counter((s['group'], s['pile'], round(s['height'], 1)) for s in states if s['height'] >= 15))
print('heights by group, share under 4 / under 6 / 6 and more', {g: [round(float(np.mean([low <= s['height'] < high for s in states if s['group'].startswith(g)])), 3) for low, high in ((0, 4), (0, 6), (6, 99))] for g in ('panel', 'two')})
