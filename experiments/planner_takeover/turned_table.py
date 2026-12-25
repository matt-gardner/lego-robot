"""Tables from turned_near_piece.py. usage: turned_table.py NAME=FILE [NAME=FILE ...]

One number an attempt, so that long waits do not count more: the middle over its moments with open jaws near the piece, and
the last such moment before the jaws were first told to close (or the last at all).
"""
import json
from pathlib import Path
import sys

import numpy as np

GROUPS = (('all', lambda row: True), ('failed', lambda row: not row['success']), ('succeeded', lambda row: row['success']))


def line(words, rows, value):
    values = np.array([value(row) for row in rows], float)
    print(f'    {words}: 25/50/75% {np.percentile(values, [25, 50, 75]).round(1).tolist()}, under 10 deg {np.mean(values < 10):.0%}, over 30 deg {np.mean(values > 30):.0%}')


for item in sys.argv[1:]:
    name, _, path = item.partition('=')
    rows = json.load(open(path))
    good = []
    folder = Path('/mnt/data/lego-planner-takeover') / name
    begins = {Path(row['attempt']).name: 'from rest' if 'whole' in row['kind'] or 'rest' in row['kind'] else 'on its way' if row['kind'] == 'grasp near' else 'brought close by a recording'
              for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())} if (folder / 'attempts.jsonl').exists() else {}
    for row in rows:
        row['began'] = next((kind for attempt, kind in begins.items() if row['name'].endswith(attempt)), 'recording')
        if 'error' in row:
            continue
        near = []
        for look in row['looks']:
            if not look['open']:
                if near:
                    break  # What follows the first closing is another try.
                continue
            if 'turn' in look:
                near.append(look)
        if near:
            good.append(dict(row, near=near, last=near[-1], close=[look for look in near if look['flat_mm'] <= 15]))
    print(f"{name}: {len(rows)} attempts, {sum('error' in row for row in rows)} not studied, {len(good)} with open jaws within 40 mm of the piece where a grasp fits")
    for began, words, wanted in [(began, *group) for began in sorted({row['began'] for row in good}) for group in GROUPS]:
        same = [row for row in good if row['began'] == began]
        some = [row for row in same if wanted(row)]
        if not some or words != 'all' and len(some) == len(same):
            continue
        print(f'  {began}, {words}: {len(some)}')
        change = [row['last']['turn'] - row['near'][0]['turn'] for row in some if len(row['near']) > 2]
        if change:
            print(f'    from the first to the last look: turned better by over 10 deg {sum(c < -10 for c in change)}, worse by over 10 {sum(c > 10 for c in change)}, about the same {sum(abs(c) <= 10 for c in change)}')
        line('least turn, middle of the attempt', some, lambda row: np.median([look['turn'] for look in row['near']]))
        line('least turn, last moment before closing', some, lambda row: row['last']['turn'])
        line('a hand turned at random, same moments', some, lambda row: row['last']['chance'])
        print('    least turn at the first look near the piece, middle', round(float(np.median([row['near'][0]['turn'] for row in some])), 1),
              '; distance to the nearest grasp at the last, middle', round(float(np.median([row['last']['flat_mm'] for row in some])), 1), 'mm level')
        both = [(row['last']['turn'] < 15, row['last']['flat_mm'] < 8) for row in some]
        print('    at the last moment: turned right (15 deg) and near a grasp (8 mm level)', sum(a and b for a, b in both), '; only turned right', sum(a and not b for a, b in both), '; only near', sum(b and not a for a, b in both), '; neither', sum(not a and not b for a, b in both))
