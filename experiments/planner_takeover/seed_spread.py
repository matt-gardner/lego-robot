"""How far apart two attempts from the same start with other seeds are when nearest to a grasp. usage: seed_spread.py BASE.json OTHER.json GROUP_OF_OTHER"""
from collections import defaultdict
import json
import sys

import numpy as np

read = lambda name: [row for row in json.load(open(name)) if 'looks' in row and row['looks'] and 'whole' not in row['kind']]
sets = {'670': [row for row in read(sys.argv[1]) if 'r2-step670' in row['group']], sys.argv[3]: [row for row in read(sys.argv[2]) if sys.argv[3] in row['group']]}
found = {}
for name, rows in sets.items():
    same = defaultdict(list)
    for row in rows:
        at = min(row['looks'], key=lambda look: look['cost'])
        same[row['start']].append((row['pile'], [at['high'], at['far'], at['left']], [row['at_shut'][key] for key in ('high', 'far', 'left')] if row['at_shut'] else None))
    found[name] = {start: v for start, v in same.items() if len(v) == 2}
shared = sorted(set.intersection(*map(set, found.values())))
for part, words in ((1, 'nearest look'), (2, 'first closing')):
    keep = [s for s in shared if all(v[part] is not None for name in found for v in found[name][s])]
    apart = {name: np.array([(np.subtract(found[name][s][0][part], found[name][s][1][part]) ** 2) / 2 for s in keep]) for name in found}
    piles = np.array([found['670'][s][0][0] for s in keep])
    names, rng, drawn = sorted(set(piles)), np.random.default_rng(1), []
    for _ in range(4000):
        k = np.concatenate([np.flatnonzero(piles == p) for p in rng.choice(names, len(names))])
        drawn.append([np.sqrt(apart[sys.argv[3]][k].mean(0)) / np.sqrt(apart['670'][k].mean(0)), ] )
    ratio = np.percentile(np.array(drawn)[:, 0], [2.5, 97.5], axis=0).round(2)
    print(words, len(keep), 'starts:', {name: np.sqrt(a.mean(0)).round(1).tolist() for name, a in apart.items()}, 'mm high/far/left; ratio', (np.sqrt(apart[sys.argv[3]].mean(0)) / np.sqrt(apart['670'].mean(0))).round(2).tolist(), '95% from', ratio[0].tolist(), 'to', ratio[1].tolist())
