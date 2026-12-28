"""Shares of the first errors, and of the corrections that come from such attempts. usage: error_shares.py FIRST_ERROR_DIR CORRECTIONS.json

As ``verdict`` of first_error.py, with limits that success supports: 30 degrees and 5 mm (seen on 28 Dec AFTER the first rows; the ones fixed before, 10 degrees and 4 mm, also hold 89% of the successes).
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from first_error import verdict

folder, taught = Path(sys.argv[1]), json.loads((Path(sys.argv[1]) / 'taught.json').read_text())
rows = [row for name in ('rounds', 'round-1', 'places') if (folder / f'{name}.jsonl').exists() for row in map(json.loads, (folder / f'{name}.jsonl').read_text().splitlines()) if 'error' not in row]


def named(row):
    letter, detail = verdict(row, 5., 30., 4.)
    return {'a': f'a {detail}'}.get(letter, letter)


by = {f"{row['run']}/{row['attempt']}": row for row in rows}
whole = [row for row in rows if row['command'] == 'grasp' and row['kind'] == 'whole' and row['run'] in ('dagger-2', 'dagger-3')]
for run in ('dagger-2', 'dagger-3', None):
    some = [row for row in whole if run in (None, row['run'])]
    lost = [row for row in some if not row['success']]
    print(run or 'both', len(some), 'failed', len(lost), {name: f'{count} ({count / len(lost):.0%})' for name, count in Counter(map(named, lost)).most_common()})
closed = [row for row in whole if row['closings'] and row['close']]
for name, some in (('failed', [row for row in closed if not row['success']]), ('succeeded', [row for row in closed if row['success']])):
    print(name, len(some), 'at the first closing: over 30 degrees off', sum(abs(row['close']['turn']) > 30 for row in some), ', over 5 mm beside', sum(row['close']['level'] > 5 for row in some), ', both', sum(abs(row['close']['turn']) > 30 and row['close']['level'] > 5 for row in some), ', neither', sum(abs(row['close']['turn']) <= 30 and row['close']['level'] <= 5 for row in some))
for turned in (False, True):
    for beside in (False, True):
        some = [row for row in closed if (abs(row['close']['turn']) > 30) == turned and (row['close']['level'] > 5) == beside]
        print(f"{'over' if turned else 'up to'} 30 degrees, {'over' if beside else 'up to'} 5 mm: {sum(row['success'] for row in some)} of {len(some)} succeed")
q = lambda values: '/'.join(f'{v:.0f}' for v in np.percentile(values, [25, 50, 75])) if len(values) else '-'
for name, some in (('failed', [row for row in closed if not row['success']]), ('succeeded', [row for row in closed if row['success']])):
    looks = [(next((look for look in row['looks'] if look['pixels'] >= 150 and look['aim']), None), max((look for look in row['looks'] if look['pixels'] >= 150 and look['aim'] and look['shuts'] is not None), key=lambda look: look['pixels'], default=None), row['looks'][-1]) for row in some]
    for k, when in enumerate(('first seen', 'best seen that shuts', 'last')):
        aims = [look[k]['aim'] for look in looks if look[k] and look[k]['aim']]
        print(f"{name}, plan {when} ({len(aims)}): beside {q([aim['level'] for aim in aims])} mm, turn {q([abs(aim['turn']) for aim in aims])}; over 30 degrees {np.mean([abs(aim['turn']) > 30 for aim in aims]):.0%}, over 5 mm {np.mean([aim['level'] > 5 for aim in aims]):.0%}")
corrections = json.loads(Path(sys.argv[2]).read_text())
print('corrections', len(corrections), Counter(row['part'].split('/')[1] for row in corrections).most_common())
known = [row for row in corrections if row['part'].split('/')[1].startswith('before') and row['attempt'] in by]
print('before the lift', sum(row['part'].split('/')[1].startswith('before') for row in corrections), ', attempt measured', len(known))
for command in ('grasp', 'place'):
    some = [named(by[row['attempt']]) for row in known if row['command'] == command]
    print(command, len(some), {name: f'{count} ({count / len(some):.0%})' for name, count in Counter(some).most_common()} if some else '')
turns = np.abs([row['did'] for row in taught])
print(f'corrections before the lift turn after the piece is seen: {q(turns)}; 15 degrees or more {np.mean(turns >= 15):.0%}, 30 or more {np.mean(turns >= 30):.0%}')
