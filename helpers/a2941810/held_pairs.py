"""Small near against large far, equally large in the picture (21f1f7ff, Jan 1): among the HELD-BACK sets only. Does the model say more mm for the far one? That asks for studs and tubes. usage: held_pairs.py NAME... (held-NAME.json)"""
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P = Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
about = {}
for f in (P / 'work/sight-sets/rulers.jsonl', P / 'work/sight-sets/EVALUATION-ONLY-distance-sets.jsonl', P / 'work/sight-sets/sets.jsonl'):
    for r in map(json.loads, f.read_text().splitlines()):
        about.setdefault(r['trajectory'], {}).update({k: v for k, v in r.items() if v is not None})
for own in json.loads((W / 'held-sets.json').read_text())['lines'].values():
    for r in own:
        about.setdefault(r['trajectory'], {}).update({k: v for k, v in r.items() if v is not None})
every = [{(r['name'], r['frame']): r for r in json.loads((W / f'held-{n}.json').read_text())} for n in sys.argv[1:]]
first = {}
for name, frame in sorted(every[0]):
    first.setdefault(name, (name, frame))
keys = [k for k in first.values() if about[k[0]].get('piece_px') and about[k[0]].get('across_mm')]
clear = lambda a: max(a.get('studs_clear') or 0, a.get('tubes_clear') or 0) >= 2
found = []
for i, a in enumerate(keys):
    for c in keys[i + 1:]:
        near, far = sorted((a, c), key=lambda k: every[0][k]['depth'])
        x, y = about[near[0]], about[far[0]]
        if every[0][near]['set'] != every[0][far]['set'] and every[0][far]['depth'] - every[0][near]['depth'] >= 18 and abs(np.log(x['piece_px'] / y['piece_px'])) < np.log(1.25) and y['across_mm'] >= 1.25 * x['across_mm']:
            found.append((near, far, clear(x) and clear(y)))
rng, sets = np.random.default_rng(0), sorted({every[0][k]['set'] for k in keys})
print(len(keys), 'hands with a measured outline;', len(found), 'pairs,', sum(f[2] for f in found), 'with a ruler on both; a hand may be in several')
for title, own in (('all', found), ('ruler on both', [f for f in found if f[2]]), ('not on both', [f for f in found if not f[2]])):
    if len(own) < 8:
        print(title, len(own), 'too few')
        continue
    true = np.array([every[0][f]['depth'] - every[0][n]['depth'] for n, f, _ in own])
    line = []
    for s in every:
        said = np.array([s[f]['alone'] - s[n]['alone'] for n, f, _ in own])
        spread = []
        for _ in range(500):  # By sets: a pair counts as often as both its sets are drawn.
            many = dict(zip(*np.unique(rng.choice(sets, len(sets)), return_counts=True)))
            w = np.array([many.get(s[n]['set'], 0) * many.get(s[f]['set'], 0) for n, f, _ in own], float)
            if w.sum():
                spread.append((w * said).sum() / (w * true).sum())
        line.append(f'{said.sum() / true.sum():.2f} (95% {np.percentile(spread, 2.5):.2f} to {np.percentile(spread, 97.5):.2f}), far one said farther in {np.mean(said > 0):.0%}')
    print(f'{title}: {len(own)} pairs, truly {np.median(true):.0f} mm apart | said per mm true: ' + ' -> '.join(line))
