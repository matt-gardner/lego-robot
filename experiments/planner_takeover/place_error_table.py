"""Tables from place_error.py. usage: place_error_table.py ROWS.json"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

rows = [row for row in json.loads(Path(sys.argv[1]).read_text()) if 'error' not in row]
KEYS = ('high', 'far', 'left', 'along', 'across')
line = lambda values: '/'.join(f'{v:.1f}' for v in np.percentile(values, [25, 50, 75]))


def over_piles(pairs):
    """Mean of ``(pile, value)`` with every pile counting the same, and its 95% range."""
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    means = np.array([np.mean(v) for v in piles.values()])
    drawn = means[np.random.default_rng(1).integers(len(means), size=(4000, len(means)))].mean(1)
    return f'{means.mean():+.1f} [{np.percentile(drawn, 2.5):+.1f}, {np.percentile(drawn, 97.5):+.1f}]'


print('RULER: hand minus nearest fitting grasp when the jaws begin to close, mm: mean over piles [95%], and 25/50/75%')
for name in dict.fromkeys(row['group'] for row in rows if 'looks' not in row):
    some = [row for row in rows if row['group'] == name and row['at_shut']]
    print(f"  {name} ({len(some)}):", '; '.join(f"{key} {over_piles([(row['pile'], row['at_shut'][key]) for row in some])} ({line([row['at_shut'][key] for row in some])})" for key in KEYS),
          '; level', line([np.hypot(row['at_shut']['along'], row['at_shut']['across']) for row in some]), '; turn', line([abs(row['at_shut']['turn']) for row in some]))
    planned = [row for row in some if 'from_plan' in row]
    if planned:
        print('      from its own planned grasp:', '; '.join(f"{key} {line([row['from_plan'][key] for row in planned])}" for key in ('high', 'along', 'across')))
groups = {}
for row in rows:
    if 'looks' in row:
        weight = 'B' if 'test-b' in row['group'] else 'round four' if 'r4' in row['group'] else 'more B' if 'more-b' in row['group'] else '670'
        rest = 'whole' in row['kind']
        groups.setdefault(f"{weight} {'from rest' if rest else 'late'}{', the 106' if 'EVAL' in row['group'] else ', training piles'}", []).append(row)
for name, some in groups.items():
    print(f"\n===== {name}: {len(some)} attempts, {sum(row['success'] for row in some)} succeed, {len({row['pile'] for row in some})} piles")
    for words, part in (('failures', [row for row in some if not row['success']]), ('successes', [row for row in some if row['success']])):
        seen = [(row, min(row['looks'], key=lambda at: at['cost'])) for row in part if row['looks']]
        if len(seen) < 5:
            continue
        print(f'  {words} ({len(seen)}), nearest look: 3D', line([np.linalg.norm([at['along'], at['across'], at['high']]) for _, at in seen]), 'mm; level', line([np.hypot(at['along'], at['across']) for _, at in seen]), '; |high|', line([abs(at['high']) for _, at in seen]), '; turn', line([abs(at['turn']) for _, at in seen]))
        print('     direction:', '; '.join(f"{key} {over_piles([(row['pile'], at[key]) for row, at in seen])}, spread {np.std([at[key] for _, at in seen]):.1f}" for key in KEYS))
        print('     of the order:', '; '.join(f"{key} {over_piles([(row['pile'], at['told'][key]) for row, at in seen])}" for key in ('high', 'far', 'left')), '; |level| of the order', line([np.hypot(at['told']['along'], at['told']['across']) for _, at in seen]))
    fails = [row for row in some if not row['success']]
    # Over time: the look at which the hand first comes within 15 mm, and later ones.
    course = defaultdict(list)
    for row in fails:
        first = next((at['s'] for at in row['looks'] if np.linalg.norm([at['along'], at['across'], at['high']]) < 15), None)
        for at in row['looks']:
            if first is not None and at['s'] - first in (0, 1, 2, 4, 6):
                course[at['s'] - first].append((np.hypot(at['along'], at['across']), at['high'], abs(at['turn']), at['narrow']))
    print('  failures, seconds after first within 15 mm: (attempts; level, high: middle; jaws narrow)', {s: (len(v), round(float(np.median([a for a, *_ in v])), 1), round(float(np.median([b for _, b, *_ in v])), 1), f'{np.mean([n for *_, n in v]):.0%}') for s, v in sorted(course.items())})
    # When the jaws are first too narrow, and when they are first told to shut.
    for words, part in (('failures', fails), ('successes', [row for row in some if row['success']])):
        narrow = [(row, next((at for at in row['looks'] if at['narrow']), None)) for row in part]
        narrow = [(row, at) for row, at in narrow if at]
        shut = [(row, row['at_shut']) for row in part if row['at_shut']]
        good = lambda at: np.hypot(at['along'], at['across']) < 4 and abs(at['high']) < 4 and abs(at['turn']) < 10
        if part:
            print(f"  {words}: jaws too narrow at some look {len(narrow)} of {len(part)}; when first: level {line([np.hypot(at['along'], at['across']) for _, at in narrow]) if narrow else '-'}, high {line([at['high'] for _, at in narrow]) if narrow else '-'} mm; "
                  f"told to shut at all {sum(row['shut_s'] is not None for row in part)}; then level {line([np.hypot(at['along'], at['across']) for _, at in shut]) if shut else '-'}, high {line([at['high'] for _, at in shut]) if shut else '-'}, turn {line([abs(at['turn']) for _, at in shut]) if shut else '-'}; within 4 mm, 4 mm, 10 deg then {sum(good(at) for _, at in shut)} of {len(shut)}")
    print('  failures that stand still near the piece, jaws not told shut: over 1 s', sum(row['still_open_s'] > 1 for row in fails), ', over 2 s', sum(row['still_open_s'] > 2 for row in fails), ', over 4 s', sum(row['still_open_s'] > 4 for row in fails), '; whatever the jaws, over 2 s', sum(row['still_s'] > 2 for row in fails), 'of', len(fails), '; successes over 2 s', sum(row['still_open_s'] > 2 for row in some if row['success']))
    # How much of the error belongs to the start: attempts from the same start with other seeds.
    same = defaultdict(list)
    for row in some:
        if row['looks']:
            at = min(row['looks'], key=lambda at: at['cost'])
            same[row['start']].append([at['high'], at['far'], at['left']])
    pairs = [np.array(v) for v in same.values() if len(v) > 1]
    if len(pairs) > 5:
        inside = np.sqrt(np.mean([v.var(0, ddof=1) for v in pairs], 0))
        whole = np.concatenate(pairs).std(0, ddof=1)
        print(f'  same start, other seed ({len(pairs)} starts): spread within a start high/far/left', inside.round(1).tolist(), 'of', whole.round(1).tolist(), 'in all')
