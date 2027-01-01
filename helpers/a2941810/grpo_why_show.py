"""Reads what grpo_why.py asked. Written before any result (Jan 1 20:5xZ). CPU. usage: grpo_why_show.py
1 PLANS  same state, same first noise, no added noise: distance of the hand (mm), turn (degrees) at 0.5 and 1.7 s, and rows of the closing, between the start weights and those after cycles 3, 4, 5.
         Compared with: the start weights against themselves with the added noise .15 on and off (same first noise), and with another first noise (seed 0 against 1).
2 PROBS  for each mixed start: mean change of a decision's log-probability (sum over the ten denoising steps) in tries that worked minus that in tries that failed; then the mean over starts with a 95% range over starts.
         Cycle 4: before = weights-3, after = weights-4. Cycle 5: before = weights-4, after = weights-5. Above 0 = winners became likelier than losers."""
import json
from pathlib import Path

import numpy as np

W = Path(__file__).parent
NAMES = {'start': 'loop-1-fork-390-weights-1300-mean', '3': 'grpo-1-weights-3', '4': 'grpo-1-weights-4', '5': 'grpo-1-weights-5'}
data = {k: json.loads((W / f'grpo-why-{n}.json').read_text()) for k, n in NAMES.items()}
rng = np.random.default_rng(0)


def turn(a, b):
    return np.degrees(np.arccos(np.clip((np.trace(np.asarray(a).T @ np.asarray(b)) - 1) / 2, -1, 1)))


def plans(k, noise, seed):
    return {(r['cycle'], r['start'], r['decision']): r for r in data[k]['plans'] if r['noise'] == noise and r['seed'] == seed}


def compare(title, pairs, keep=lambda key: True):
    rows = []
    for a, b in pairs:
        for key in sorted(a.keys() & b.keys()):
            if keep(key):
                x, y = a[key], b[key]
                shut = abs(x['closes'] - y['closes']) if max(x['closes'], y['closes']) < 50 else np.nan
                rows.append([*(np.linalg.norm(np.subtract(x['hand'][i], y['hand'][i])) for i in (0, 1)), *(turn(x['turn'][i], y['turn'][i]) for i in (0, 1)), shut, (x['closes'] < 50) != (y['closes'] < 50)])
    v = np.array(rows, float)
    print(f"{title:44} n {len(v):4} | 0.5 s: {v[:, 0].mean():5.2f} mm {v[:, 2].mean():5.2f} deg | 1.7 s: {v[:, 1].mean():5.2f} mm {v[:, 3].mean():5.2f} deg | closing {np.nanmean(v[:, 4]):.2f} rows, closes in only one of them {v[:, 5].mean():.1%}")


print('1 PLANS, mean over states')
for k in ('3', '4', '5'):
    compare(f'start -> after cycle {k}', [(plans('start', 0., s), plans(k, 0., s)) for s in (0, 1)])
compare('start -> after 5, states of cycle 5 only', [(plans('start', 0., s), plans('5', 0., s)) for s in (0, 1)], lambda key: key[0] == 5)
compare('start weights, added noise .15 on and off', [(plans('start', 0., s), plans('start', .15, s)) for s in (0, 1)])
compare('start weights, another first noise', [(plans('start', 0., 0), plans('start', 0., 1))])

print('2 WINNERS AGAINST LOSERS')
for cycle, before, after in ((4, '3', '4'), (5, '4', '5'), (4, 'start', '3'), (5, 'start', '4')):
    a, b = ({(r['attempt'], r['decision']): r for r in data[k]['probs'] if r['cycle'] == cycle} for k in (before, after))
    of = {}
    for key in a:
        moved = np.subtract(b[key]['apart'], a[key]['apart'])
        of.setdefault(a[key]['start'], {True: [], False: []})[a[key]['success']].append(moved)
    gap = np.array([np.mean([m.sum() for m in o[True]]) - np.mean([m.sum() for m in o[False]]) for o in of.values()])
    spread = np.percentile([rng.choice(gap, len(gap)).mean() for _ in range(4000)], (2.5, 97.5))
    every = np.concatenate([m for o in of.values() for own in o.values() for m in own])
    print(f"cycle {cycle}, {before} -> {after}{' (learned from these tries)' if after == str(cycle) else ' (not yet learned from: a control)'}: winners minus losers {gap.mean():+.3f} a decision ({spread[0]:+.3f} to {spread[1]:+.3f}), above 0 in {(gap > 0).sum()} of {len(gap)} starts; mean change of a step {np.abs(every).mean():.3f}, outside the clip {(np.abs(np.exp(every) - 1) > .2).mean():.1%}")
print('CHECK, apart from stored: cycle 4 with weights 3, cycle 5 with weights 4:', *(round(float(np.mean([np.abs(r['apart']).mean() for r in data[k]['probs'] if r['cycle'] == c])), 5) for c, k in ((4, '3'), (5, '4'))))
