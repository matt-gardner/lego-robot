"""Table for lower_or_later.py: how many of the policy's own plans hold the piece as they are, lower or closing later, with 95% ranges over piles. usage: lower_or_later_table.py FILE.jsonl"""
import collections
import json
from pathlib import Path
import sys

import numpy as np

WAYS = ('as it is', '2 mm', '4 mm', 'later', 'later 2 mm')


def change(rows, way, rng):
    """Mean change in success against the plan as it is, in points, and its range when whole piles are drawn again."""
    piles = collections.defaultdict(list)
    for row in rows:
        piles[row['pile']].append(row['ways'][way]['success'] - row['ways']['as it is']['success'])
    sums, counts = np.array([sum(v) for v in piles.values()]), np.array([len(v) for v in piles.values()])
    pick = rng.integers(len(sums), size=(4000, len(sums)))
    low, high = np.percentile(100 * sums[pick].sum(1) / counts[pick].sum(1), [2.5, 97.5])
    return 100 * sums.sum() / counts.sum(), low, high


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    whole = [row for row in rows if len(row['ways']) == len(WAYS)]
    print(f"{len(rows)} attempts, {sum('error' in row for row in rows)} errors, {len(rows) - len(whole)} without all five ways")
    for group in sorted({row['group'] for row in whole}):
        for rest in (False, True):
            for outcome in (None, False, True):
                some = [row for row in whole if row['group'] == group and ('whole' in row['kind']) == rest and outcome in (None, row['success'])]
                if not some:
                    continue
                print(f"\n{group}, {'from rest' if rest else 'late'}, {({None: 'all', False: 'failed', True: 'succeeded'})[outcome]}: {len(some)} attempts, {len({row['pile'] for row in some})} piles")
                for way in WAYS:
                    hits = sum(row['ways'][way]['success'] for row in some)
                    won = sum(row['ways'][way]['success'] and not row['ways']['as it is']['success'] for row in some)
                    lost = sum(row['ways']['as it is']['success'] and not row['ways'][way]['success'] for row in some)
                    mean, low, high = change(some, way, np.random.default_rng(0))
                    print(f"  {way:<11} {hits:>4} ({100 * hits / len(some):3.0f}%)  won {won:>3} lost {lost:>3}  {mean:+5.1f} [{low:+.1f}, {high:+.1f}]")


if __name__ == '__main__':
    main()
