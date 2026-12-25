"""Tables of turn_trial.py. usage: turn_table.py OUT"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

jobs = [json.loads(path.read_text()) for path in sorted((Path(sys.argv[1]) / 'states').glob('*.json'))]
kinds = defaultdict(list)
for job in jobs:
    kinds[job['what'] + ' ' + (job['kind'] if job['what'] == 'A' else 'moving' if job['moving'] else 'standing')].append(job)


def shares(rows, key='after_half_s'):
    """Middle and quarters of the share of the turn done."""
    return np.percentile([row[key] / row['turns_deg'] for row in rows], [25, 50, 75]).round(2).tolist() if rows else None


for kind, some in kinds.items():
    rows = [row for job in some for row in job['rows']]
    good = [row for row in rows if row['result'] == 'works']
    print(f'== {kind}: {len(some)} moments, {len(rows)} variants, {len(good)} work;', dict(Counter(row['result'] for row in rows if row['result'] != 'works').most_common()))
    if kind[0] == 'A':
        print('   variants that work in one group:', dict(sorted(Counter(sum(row['result'] == 'works' for row in job['rows']) for job in some).items())))
        apart = [abs((a - b + 90) % 180 - 90) for job in some for turns in [[row['turns_deg'] for row in job['rows'] if row['result'] == 'works']] for i, a in enumerate(turns) for b in turns[:i]]
        if apart:
            print('   answers of one group differ by, degrees (10, 50, 90%):', np.percentile(apart, [10, 50, 90]).round().tolist(), '; under 15:', f'{np.mean(np.array(apart) < 15):.0%}')
        print('   near-square pieces:', sum(bool(job['rows'][0].get('square')) for job in some), '; can be gripped both ways:', sum(bool(job['rows'][0].get('both')) for job in some))
    turning = [row for row in good if abs(row['least_deg']) > 15]
    print(f'   needs over 15 degrees: {len(turning)}; share done after 0.5 s', shares(turning), 'after 1 s', shares(turning, 'after_one_s'), '; wrong way at 0.5 s', sum(row['after_half_s'] * row['turns_deg'] < 0 for row in turning), '; middle closing time', np.median([row['closes_after_s'] for row in turning]) if turning else None)
    both = [row for row in rows if 'soft' in row and abs(row.get('least_deg', 0)) > 15 and 'turns_deg' in row]
    pairs = [row for row in both if row['soft']['success'] and abs(row['soft']['turns_deg'] - row['least_deg']) < 15 and row['result'] == 'works']
    if pairs:
        print(f'   moving faster than 20 mm/s, soft start against early start, same {len(pairs)} states: share after 0.5 s', shares([row['soft'] for row in pairs]), 'against', shares(pairs), '; wrong way', sum(row['soft']['after_half_s'] * row['soft']['turns_deg'] < 0 for row in pairs), 'against', sum(row['after_half_s'] * row['turns_deg'] < 0 for row in pairs))
    tried = [row for row in rows if 'soft' in row]
    if tried:
        print(f'   of {len(tried)} tried both ways the grasp works: soft', sum(row['soft']['success'] for row in tried), ', early', sum('turns_deg' in row for row in tried))
print('minutes of one process:', round(sum(job['seconds'] for job in jobs) / 60, 1))
