"""Height at closing by weights and by correction set, from place_error.py. usage: height_sets_table.py BASE.json ROWS.json ...

BASE has the ordinary recordings. All in mm above the nearest fitting grasp, means over piles with 95% ranges; ``order`` is where the last order would put the hand.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np


def mean(pairs):
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    m = np.array([np.mean(v) for v in piles.values()])
    drawn = m[np.random.default_rng(1).integers(len(m), size=(4000, len(m)))].mean(1)
    return f'{m.mean():+5.1f} [{np.percentile(drawn, 2.5):+5.1f}, {np.percentile(drawn, 97.5):+5.1f}]'


rows = [row for row in json.loads(Path(sys.argv[1]).read_text()) if row['group'] == 'ordinary recordings']
for path in sys.argv[2:]:
    rows += json.loads(Path(path).read_text())
print(sum('error' in row for row in rows), 'errors')
groups = defaultdict(list)
for row in rows:
    if 'error' in row:
        continue
    if 'success' in row:
        where = 'near' if 'near' in row['kind'] else 'rest' if 'whole' in row['kind'] or 'rest' in row['kind'] else 'late'
        groups[row['group'].replace('EVALUATION-ONLY-', ''), where].append(row)
        groups[row['group'].replace('EVALUATION-ONLY-', ''), where + (', success' if row['success'] else ', failed')].append(row)
    else:
        groups[row['group'], 'data'].append(row)
print(f"{'':<62} closes/all  piles  hand                    order                   level  over 3 mm high")
for (name, what), some in groups.items():
    shut = [row for row in some if row['at_shut']]
    if len(shut) < 5:
        print(f'{name + ", " + what:<62} {len(shut)}/{len(some)}')
        continue
    high, order = ([(row['pile'], pick(row['at_shut'])) for row in shut] for pick in (lambda a: a['high'], lambda a: a['told']['high']))
    level = np.median([np.hypot(row['at_shut']['along'], row['at_shut']['across']) for row in shut])
    print(f"{name + ', ' + what:<62} {len(shut):>4}/{len(some):<4} {len({row['pile'] for row in shut}):>4}  {mean(high)}  {mean(order)}  {level:4.1f}  {np.mean([v > 3 for _, v in high]):.0%}")
