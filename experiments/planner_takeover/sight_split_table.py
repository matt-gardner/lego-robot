"""Tables from sight_split.py. usage: sight_split_table.py ROWS.json"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

BANDS = ((250, 999), (150, 250), (100, 150), (60, 100), (45, 60), (20, 45), (0, 20))


def over_piles(pairs, what=np.mean):
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    piles, rng = list(piles.values()), np.random.default_rng(0)
    drawn = [what(np.concatenate([piles[k] for k in rng.integers(len(piles), size=len(piles))])) for _ in range(1000)]
    return f'{what(np.array([v for _, v in pairs])):+6.1f} [{np.percentile(drawn, 2.5):+5.1f},{np.percentile(drawn, 97.5):+5.1f}]'


def main():
    groups = defaultdict(list)
    for row in json.loads(Path(sys.argv[1]).read_text()):
        groups['recordings' if row['kind'] == 'recording' else '670, training piles' if row['group'].startswith('attempts-') else row['group'].replace('EVALUATION-ONLY-old-test-grasps-', '') + ', the 106'].append(row)
    for name, rows in groups.items():
        print(f'\n===== {name}: {len(rows)}\n  hand away    n | ALONG the line of sight: mean (+ beyond the piece)   middle size | ACROSS: mean (+ left)   middle size | share of the squared error along | along / camera distance: mean, spread | line of sight to travel, deg')
        for low, high in BANDS:
            got = [(row['pile'], look) for row in rows if (look := next((l for l in row['looks'] if low <= l['away'] < high), None))]
            if len(got) < 10:
                continue
            a, c = np.array([l['along'] for _, l in got]), np.array([l['across'] for _, l in got])
            part = a / np.array([l['camera_mm'] * np.cos(np.radians(l['slope'])) for _, l in got])
            print(f"  {low:>3}-{high:<3} {len(got):>5} | {over_piles([(p, l['along']) for p, l in got])}  {np.median(np.abs(a)):5.1f} | {over_piles([(p, l['across']) for p, l in got])}  {np.median(np.abs(c)):5.1f} | {over_piles([(p, np.array([l['along'] ** 2, l['across'] ** 2])) for p, l in got], lambda v: 100 * v.reshape(-1, 2)[:, 0].sum() / v.sum()) if False else f'{100 * (a ** 2).sum() / (a ** 2 + c ** 2).sum():4.0f}%'} | {part.mean():+.0%} {part.std():.0%} | {np.median([l['between'] for _, l in got]):.0f}")
        if name == 'recordings':
            continue
        looks = [(row['pile'], look) for row in rows if (look := next((l for l in row['looks'] if 100 <= l['away'] < 250), None))]
        print('  first look at 100-250 mm, by size of the piece (longer side):')
        for low, high in ((0, 16), (16, 24), (24, 32), (32, 48), (48, 300)):
            got = [(p, l) for p, l in looks if low <= l['long_mm'] < high]
            if len(got) > 7:
                print(f"    {low:>3}-{high:<3} mm {len(got):>4} | along {over_piles([(p, l['along']) for p, l in got])} | across {over_piles([(p, l['across']) for p, l in got])}")
        rank = lambda x, y: np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
        if len(looks) > 10:
            for key in ('long_mm', 'wide_mm', 'tall_mm', 'camera_mm'):
                print(f"    rank correlation with {key}: along {rank([l[key] for _, l in looks], [l['along'] for _, l in looks]):+.2f}, size of across {rank([l[key] for _, l in looks], [abs(l['across']) for _, l in looks]):+.2f}")
        # Within one attempt: how much of the error is the same at every look, and does its sign stay?
        for low, high in ((100, 250), (20, 100)):
            many = [[l for l in row['looks'] if low <= l['away'] < high] for row in rows]
            many = [m for m in many if len(m) > 1]
            if len(many) < 10:
                continue
            for key in ('along', 'across'):
                v = [np.array([l[key] for l in m]) for m in many]
                inside, whole = np.mean(np.concatenate([(x - x.mean()) ** 2 * len(x) / (len(x) - 1) for x in v])), np.var(np.concatenate(v))
                print(f"  {low}-{high} mm, {key}: {len(many)} attempts with several looks; spread {whole ** .5:.1f} mm, within one attempt {inside ** .5:.1f}; first and last of one sign {np.mean([np.sign(x[0]) == np.sign(x[-1]) for x in v]):.0%}")
        first = [(next((l for l in row['looks'] if 100 <= l['away'] < 250), None), row['looks'][-1] if row['looks'] else None) for row in rows]
        first = [(a, b) for a, b in first if a]
        for key in ('along', 'across'):
            print(f"  plan first at 100-250 mm against plan at the last look, {key}: correlation {np.corrcoef([a[key] for a, _ in first], [b[key] for _, b in first])[0, 1]:+.2f}")


if __name__ == '__main__':
    main()
