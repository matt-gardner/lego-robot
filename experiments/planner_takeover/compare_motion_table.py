"""Table from compare_motion.py's rows. usage: compare_motion_table.py ROWS

Per pile the mean of the corrections minus the mean of the ordinary grasps, then the mean over piles with a 95% interval
from resampling piles. The second part compares only grasps of the very same piece.
"""
from collections import defaultdict
import json
import sys

import numpy as np

rows = json.loads(open(sys.argv[1]).read())
rng = np.random.default_rng(0)
for row in rows:
    row['tilt_deg'] = 90 - row['axes'][2]
    row['second_lift'] = float(row['lift_s'] > 2.5)
    for a, b in ((100, 50), (50, 10)):
        if f'left_{a}' in row and f'left_{b}' in row:
            row[f'time_{a}_{b}'] = row[f'left_{a}'] - row[f'left_{b}']
names = [f'{what}_{mm}' for what in ('speed', 'height', 'turn', 'jaw', 'left') for mm in (100, 80, 60, 50, 40, 30, 20, 10, 5)]
names += ['slowest_on_the_way', 'time_100_50', 'time_50_10', 'pause_s', 'tilt_deg', 'above_centre_mm', 'aside_mm', 'jaw_open_deg', 'jaw_shut_deg', 'jaw_done_s', 'jaw_fastest_deg_s',
          'close_to_lift_s', 'first_lift_mm', 'second_lift', 'lift_s', 'lift_mm', 'lift_fastest_mm_s']


def table(chosen, key, title):
    print(f'\n## {title}: {len(chosen)} corrections, {sum(r["kind"] == "ordinary" for r in rows)} ordinary')
    print(f'{"":20s}{"piles/pieces":>12s}{"ordinary":>10s}{"mine":>10s}{"difference":>12s}  95%')
    for name in names:
        sides = defaultdict(lambda: ([], []))
        for row in rows:
            if row['kind'] == 'ordinary' and row.get(name) is not None:
                sides[key(row)][0].append(row[name])
        for row in chosen:
            if row.get(name) is not None:
                sides[key(row)][1].append(row[name])
        pairs = np.array([[np.mean(a), np.mean(b)] for a, b in sides.values() if a and b])
        if len(pairs) < 10:
            continue
        gap = pairs[:, 1] - pairs[:, 0]
        low, high = np.percentile(gap[rng.integers(0, len(gap), (2000, len(gap)))].mean(1), [2.5, 97.5])
        print(f'{name:20s}{len(pairs):12d}{pairs[:, 0].mean():10.2f}{pairs[:, 1].mean():10.2f}{gap.mean():+12.2f}  {low:+.2f} to {high:+.2f}{"  *" if low * high > 0 else ""}')


mine = [row for row in rows if row['kind'] != 'ordinary']
table(mine, lambda r: r['pile'], 'all corrections, same piles')
table(mine, lambda r: (r['pile'], r['target']), 'all corrections, same piece in the same pile')
for kind in ('attempts', 'groups'):
    table([r for r in mine if r['kind'] == kind], lambda r: r['pile'], kind)

at = defaultdict(lambda: ([], []))
for row in rows:
    at[row['pile'], row['target']][row['kind'] != 'ordinary'].append(row)
def apart(a, b):
    turn = np.degrees(np.arccos(np.clip((np.trace(np.array(a['hand_on_piece']).T @ np.array(b['hand_on_piece'])) - 1) / 2, -1, 1)))
    return np.linalg.norm(np.subtract(a['on_piece_mm'], b['on_piece_mm'])), turn
between = np.array([apart(a, b) for old, new in at.values() for a in old for b in new])
among = np.array([apart(a, b) for old, _ in at.values() for i, a in enumerate(old) for b in old[:i]])
for name, pairs in (('mine against ordinary', between), ('ordinary against ordinary', among)):
    if len(pairs):
        print(f'\nsame piece, {name}: {len(pairs)} pairs; grip point apart mm (25/50/75%)', np.percentile(pairs[:, 0], [25, 50, 75]).round(1), ' hand turned deg', np.percentile(pairs[:, 1], [25, 50, 75]).round(1))
