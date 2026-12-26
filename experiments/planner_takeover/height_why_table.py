"""Tables from height_why.py. usage: height_why_table.py ROWS.json"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

rows = [row for row in json.loads(Path(sys.argv[1]).read_text()) if 'error' not in row]
line = lambda v: '/'.join(f'{x:.1f}' for x in np.percentile(v, [25, 50, 75])) if len(v) else '-'


def mean(pairs):
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    m = np.array([np.mean(v) for v in piles.values()])
    drawn = m[np.random.default_rng(1).integers(len(m), size=(4000, len(m)))].mean(1)
    return f'{m.mean():+.1f} [{np.percentile(drawn, 2.5):+.1f}, {np.percentile(drawn, 97.5):+.1f}]'


base = [row for row in rows if row['group'] == 'ordinary recordings' and 'hand' in row]
B = {key: float(np.mean([row[key] for row in base])) for key in ('hand', 'order')}
print(f"ordinary recordings ({len(base)}): hand {line([row['hand'] for row in base])}, order {line([row['order'] for row in base])}, hand above order {line([row['hand'] - row['order'] for row in base])}")
groups = defaultdict(list)
for row in rows:
    if 'kind' in row and 'hand' in row:
        groups[('B' if 'test-b' in row['group'] else '670') + (' from rest' if 'whole' in row['kind'] else ' late')].append(row)
for name, some in groups.items():
    for words, part in (('ALL', some), ('failures', [row for row in some if not row['success']]), ('successes', [row for row in some if row['success']])):
        if len(part) < 8:
            continue
        print(f'\n===== {name}, {words}: {len(part)} attempts, {len({row["pile"] for row in part})} piles')
        print('  hand', mean([(r['pile'], r['hand']) for r in part]), line([r['hand'] for r in part]), '; order', mean([(r['pile'], r['order']) for r in part]), '; hand above order', mean([(r['pile'], r['hand'] - r['order']) for r in part]))
        over = np.mean([r['hand'] for r in part]) - B['hand']
        orders = np.mean([r['order'] for r in part]) - B['order']
        print(f"  too high against recordings {over:+.1f} mm = order too high {orders:+.1f} + sag different {over - orders:+.1f}; over 3 mm too high {sum(r['hand'] - B['hand'] > 3 for r in part)} of {len(part)}")
        for back in (1, 2, 3, 4):
            aims = [(r, r['aims'][-back]) for r in part if len(r['aims']) >= back]
            shut = [(r['pile'], a['shut'] - B['order']) for r, a in aims if a['shut'] is not None]
            follows = [a['hand'] - 0 for r, a in aims]
            print(f"  plan {back} before closing ({line([a['before_s'] for _, a in aims])} s): closes in it {len(shut)} of {len(aims)}, height of its order when it closes, against recordings {mean(shut) if len(shut) > 7 else '-'}; its lowest order {mean([(r['pile'], a['low'] - B['order']) for r, a in aims])}; hand at its start {np.mean(follows):+.1f}")
        kinds = Counter('+'.join(sorted(r['touching'])) or 'nothing' for r in part)
        print('  touching:', {key: f"{n}, hand {np.mean([r['hand'] for r in part if ('+'.join(sorted(r['touching'])) or 'nothing') == key]):+.1f}, sag {np.mean([r['hand'] - r['order'] for r in part if ('+'.join(sorted(r['touching'])) or 'nothing') == key]):.1f}" for key, n in kinds.most_common()})
    for key, edges in (('place_mm', (-9, 6, 10, 15, 25, 99)), ('piece_mm', (0, 5, 9, 14, 25, 200)), ('lifted_mm', (-9, 1, 5, 12, 99)), ('level', (0, 2, 4, 8, 40)), ('top_mm', (-20, 2, 4, 8, 60))):
        print(f'  by {key}:', '; '.join(f"{a}-{b}: {len(v)}, hand {np.median([r['hand'] for r in v]):+.1f} (mean {np.mean([r['hand'] for r in v]):+.1f}), order against rec. {np.mean([r['order'] for r in v]) - B['order']:+.1f}, succeed {np.mean([r['success'] for r in v]):.0%}" for a, b in zip(edges, edges[1:]) if (v := [r for r in some if a <= r[key] < b])))
print('\nrecordings by height of the place above the table:', '; '.join(f"{a}-{b}: {len(v)}, hand {np.median([r['hand'] for r in v]):+.1f}, order {np.median([r['order'] for r in v]):+.1f}" for a, b in zip((-9, 6, 10, 15, 25), (6, 10, 15, 25, 99)) if (v := [r for r in base if a <= r['place_mm'] < b])))
