"""What what_lacked.py found: share of failures that each way rescues, with 95% ranges over piles. usage: what_lacked_table.py OUT"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

WAYS = ('close', 'open', 'turn', 'level', 'height', 'place', 'both')
rows = [json.loads(path.read_text()) for path in sorted(Path(sys.argv[1]).glob('*.json'))]
print(len(rows), 'failures;', len(list(Path(sys.argv[1]).glob('*.failed'))), 'could not be repeated')


def worked(row, way, when):
    return any(one['success'] and one['way'] == way and (when == 'ever' or one['nearest']) for one in row['tries'])


def ranged(rows, value):
    """Mean over failures, and its 95% range when piles are drawn again."""
    piles = defaultdict(list)
    for row in rows:
        piles[row['pile']].append(float(value(row)))
    sums, sizes = np.array([sum(v) for v in piles.values()]), np.array([len(v) for v in piles.values()])
    drawn = np.random.default_rng(1).integers(len(sums), size=(4000, len(sums)))
    low, high = np.percentile(sums[drawn].sum(1) / sizes[drawn].sum(1), [2.5, 97.5])
    return f'{sums.sum() / sizes.sum():4.0%} [{low:.0%}, {high:.0%}]'


groups = dict(late670=['670-late106'], lateB=['B-late106'], late670training=['670-latetrain'], rest670training=['670-rest'], rest670_of_106=['670-rest106'], restB_of_106=['B-rest106'],
              ALL_LATE_670=['670-late106', '670-latetrain'], ALL_REST_670=['670-rest', '670-rest106'])
for name, names in groups.items():
    some = [row for row in rows if row['group'] in names]
    if not some:
        continue
    near = [row for row in some if row['near']]
    best = [min(row['looks'], key=lambda look: look['cost_mm']) for row in near]
    print(f"\n===== {name}: {len(some)} failures on {len({row['pile'] for row in some})} piles; hand never within 40 mm of a fitting grasp: {len(some) - len(near)}")
    print('  off when nearest (25/50/75%): turn', np.percentile([abs(look['turn_deg']) for look in best], [25, 50, 75]).round(1), 'deg; level', np.percentile([look['level_mm'] for look in best], [25, 50, 75]).round(1), 'mm; height', np.percentile([look['height_mm'] for look in best], [25, 50, 75]).round(1),
          'mm; over 15 deg', sum(abs(look['turn_deg']) > 15 for look in best), '; jaws too narrow', sum(look['needs_jaw_deg'] > look['jaw_deg'] + 1 for look in best))
    for when in ('nearest', 'ever'):
        print(f'  {when:8}', '; '.join(f'{way} {ranged(some, lambda row: worked(row, way, when))}' for way in WAYS))
        print('          beyond the control "open":', '; '.join(f'{way} {ranged(some, lambda row: worked(row, way, when) - worked(row, "open", when))}' for way in ('turn', 'level', 'height', 'place', 'both')), '; place minus turn', ranged(some, lambda row: worked(row, 'place', when) - worked(row, 'turn', when)))
    needs = Counter()
    for row in near:
        done = {way for way in WAYS if worked(row, way, 'nearest')}
        needs['closing or opening is enough' if done & {'close', 'open'} else 'either turn or place is enough' if {'turn', 'place'} <= done else 'only the turn' if 'turn' in done else 'only the place' if 'place' in done else 'turn AND place' if 'both' in done else 'nothing of these'] += 1
    print('  what it lacked when nearest:', {key: f'{n} ({n / len(some):.0%})' for key, n in needs.most_common()})
    for words, fits in (('turn over 15 deg off', lambda look: abs(look['turn_deg']) > 15), ('turn within 15', lambda look: abs(look['turn_deg']) <= 15)):
        part = [row for row, look in zip(near, best) if fits(look)]
        if part:
            print(f'    {words}, {len(part)}:', {way: f"{np.mean([worked(row, way, 'nearest') for row in part]):.0%}" for way in WAYS})
