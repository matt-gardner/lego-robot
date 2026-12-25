"""What closing at the right moment would have been worth. usage: closing_table.py FILE [FILE ...]   (from closing_there.py)"""
import json
from pathlib import Path
import sys

import numpy as np

rows, broken = [], 0
for path in sys.argv[1:]:
    for row in json.loads(Path(path).read_text()):
        broken += 'error' in row
        if 'error' not in row:
            rows.append(row)
looks = [look for row in rows for look in row['tried']]
some = [row for row in rows if any(look['works'] for look in row['tried'])]
won = [row for row in rows if row['success']]
print(f'{len(rows)} attempts from rest, {broken} not studied, {len(looks)} moments near the piece with open jaws')
print(f'  succeeded themselves {len(won)}; closing would have worked at some moment in {len(some)}, of these failed {sum(not row["success"] for row in some)}')
if some:
    print('  how many moments of such an attempt work, 25/50/75%', np.percentile([sum(look['works'] for look in row['tried']) for row in some], [25, 50, 75]).tolist())
    print('  attempts in which it works at two looks in a row', sum(any(a['works'] and b['works'] and b['s'] - a['s'] < .6 for a, b in zip(row['tried'], row['tried'][1:])) for row in some))
for name, limits in (('turn', (0, 5, 10, 15, 20, 30, 45, 90.1)), ('mm', (0, 3, 5, 8, 12, 20, 41))):
    print(f'  works by {name}:', ', '.join(f'{a}-{b:.0f}: {sum(look["works"] for look in part)}/{len(part)}' for a, b in zip(limits, limits[1:]) if (part := [look for look in looks if a <= look[name] < b])))
close = [look for look in looks if look['mm'] < 5]
print('  within 5 mm in space, by turn:', ', '.join(f'{a}-{b:.0f}: {sum(look["works"] for look in part)}/{len(part)}' for a, b in zip((0, 10, 20, 30, 45), (10, 20, 30, 45, 90.1)) if (part := [look for look in close if a <= look['turn'] < b])))
last = [row['tried'][-1] for row in rows if row['tried']]
print('  at the last look: works', sum(look['works'] for look in last), 'of', len(last))
