"""The 29 piles by kind of start, for two models on the starts both have played; ranges over piles. usage: kinds29.py NEW OLD"""
import json
import os
from pathlib import Path
import sys

import numpy as np

test = {row['name']: row for row in json.loads((Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles/TEST.json').read_text())}
new, old = ({x['start']: bool(x['success']) for x in map(json.loads, open(f'validation/test29-{name}/attempts.jsonl'))} for name in sys.argv[1:3])
both = [k for k in test if k in new and k in old]
print(f'{sys.argv[1]}: {len(new)} played, {sys.argv[2]}: {len(old)}, both: {len(both)}')
groups = [(f'{c}, {t}', [k for k in both if test[k]['command'] == c and test[k]['test_kind'] == t]) for c in ('grasp', 'place') for t in ('whole', 'beside', 'late')]
groups += [('grasp, whole + beside (MAIN)', [k for k in both if test[k]['command'] == 'grasp' and test[k]['test_kind'] != 'late'])]
groups += [(f'  of these {low}-{high} pieces', [k for k in groups[-1][1] if low <= test[k]['pieces'] <= high]) for low, high in ((1, 39), (40, 79), (80, 999))]
for name, keys in groups:
    if not keys:
        continue
    piles = {}
    for k in keys:
        piles.setdefault(test[k]['trajectory'].split('/')[0], []).append((old[k], new[k]))
    own, rng = [np.array(v, float) for v in piles.values()], np.random.default_rng(0)
    pairs = np.concatenate(own)
    text = f'{name:32} {len(keys):3} | {sys.argv[2]} {int(pairs[:, 0].sum())} {sys.argv[1]} {int(pairs[:, 1].sum())} | won {int((pairs[:, 1] > pairs[:, 0]).sum())} lost {int((pairs[:, 1] < pairs[:, 0]).sum())}'
    if len(own) > 5:
        change = [100 * np.diff(np.concatenate([own[i] for i in rng.integers(len(own), size=len(own))]).mean(0))[0] for _ in range(4000)]
        text += f' | {100 * np.diff(pairs.mean(0))[0]:+.0f} points, 95% over {len(own)} piles {np.percentile(change, 2.5):+.0f} to {np.percentile(change, 97.5):+.0f}'
    print(text)
