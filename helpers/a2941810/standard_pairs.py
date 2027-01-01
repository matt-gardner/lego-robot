"""Two standard tests on the same starts: successes, held ever and at the first try, with a sign test and a range over the piles. And of the pieces asked both as a grasp and as a place: how many are held at the first try each way.
CPU, after standard_result.py. usage: standard_pairs.py standard-A standard-B"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'


def read(name):
    lines = {r['attempt']: r for r in map(json.loads, open(P / name / 'attempts/attempts.jsonl'))}
    rows = {}
    for r in json.loads(Path(f'standard-{name}.json').read_text()):
        own = lines[r['attempt']]
        rows[r['start']] = dict(r, pile=own['pile'], target=own['target'], held=r['first_hold_s'] is not None, first=r['first_hold_s'] is not None and not any(s['at'] < r['first_hold_s'] for s in r['shuts']))  # No empty closing BEFORE the hold.
    return rows


def main(a, b):
    A, B = read(a), read(b)
    groups = (('grasps from rest', lambda r: r['command'] == 'grasp' and not r['any'] and not r['own_order']), ('places from rest', lambda r: r['command'] == 'place' and not r['any'] and not r['own_order']),
              ('all from rest', lambda r: not r['any'] and not r['own_order']), ('grasps, any pose', lambda r: r['command'] == 'grasp' and r['any']), ('places, any pose', lambda r: r['command'] == 'place' and r['any']), ('all', lambda r: not r['own_order']))
    for name, of in groups:
        both = sorted(s for s in A.keys() & B.keys() if of(A[s]))
        piles = sorted({A[s]['pile'] for s in both})
        rng = np.random.default_rng(0)
        print(f'{name}: {len(both)} starts in both, {len(piles)} piles')
        for what in ('success', 'held', 'first'):
            x, y = np.array([A[s][what] for s in both], float), np.array([B[s][what] for s in both], float)
            won, lost = int(((y > x)).sum()), int((y < x).sum())
            by = [np.flatnonzero([A[s]['pile'] == p for s in both]) for p in piles]
            draws = [np.concatenate([by[k] for k in rng.integers(len(by), size=len(by))]) for _ in range(2000)]
            low, high = np.percentile([(y[d] - x[d]).mean() * 100 for d in draws], [2.5, 97.5])
            print(f"   {what:8} {int(x.sum()):3} -> {int(y.sum()):3} of {len(both)} | gained {won}, lost {lost}, chance p {binomtest(won, won + lost).pvalue if won + lost else 1:.3f} | change {100 * (y - x).mean():+.0f} points (95% over piles {low:+.0f} to {high:+.0f})")
    for name, rows in ((a, A), (b, B)):
        ways = {}
        for r in rows.values():
            if not r['any'] and not r['own_order']:
                ways.setdefault((r['pile'], r['target']), {})[r['command']] = r
        pairs = [w for w in ways.values() if len(w) == 2]
        print(f"{name}: {len(pairs)} pieces from rest asked both ways | held at first try as a grasp {sum(w['grasp']['first'] for w in pairs)}, as a place {sum(w['place']['first'] for w in pairs)} | held at all {sum(w['grasp']['held'] for w in pairs)}, {sum(w['place']['held'] for w in pairs)}")
    print('refused or failed before or after only:', len(A.keys() - B.keys()), len(B.keys() - A.keys()))


if __name__ == '__main__':
    main(*sys.argv[1:])
