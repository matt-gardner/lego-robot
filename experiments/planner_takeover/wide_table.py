"""What a --wide run of turn_data.py gives: yield by source, variety, how the answers turn. usage: wide_table.py DATA OUT"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from so101.trajectory_data import load_trajectory

data, out = map(Path, sys.argv[1:3])
jobs = [json.loads(path.read_text()) for path in (out / 'states').glob('*.json')]
command, by, found, good, seconds = {}, defaultdict(Counter), [], [], 0.
for job in jobs:
    own = command.setdefault(job['recording'], json.loads((data / 'trajectories' / job['recording'] / 'trajectory.json').read_text())['command'])
    works = [row for row in job['rows'] if row['result'] == 'works']
    kind = ('attempt ' if job.get('motion') else 'recording ') + own['phrase']
    by[kind]['states'] += 1
    by[kind]['no piece'] += bool('none' in job or not job['rows'] or job['rows'][0]['result'] == 'no piece to turn')
    by[kind]['scenes with 2+'] += len(works) > 1
    by[kind]['answers'] += len(works) if len(works) > 1 else 0
    seconds += job['seconds']
    if len(works) > 1:
        found.append((job, works))
        good += works
for kind, counts in sorted(by.items()):
    print(f'{kind:18}', dict(counts))
print('why not:', dict(Counter(row['result'][:45] for job in jobs for row in job['rows'] if row['result'] not in ('works', 'no piece to turn')).most_common(9)))
if found:
    parts = Counter(load_trajectory(data / 'trajectories' / job['recording']).parts[job['target']]['part_id'] for job, _ in found)
    print(len(found), 'scenes,', len(good), 'answers,', len({job['recording'].split('/')[0] for job, _ in found}), 'piles,', len({(job['recording'].split('/')[0], job['target']) for job, _ in found}), 'pile and piece,', len(parts), 'different part shapes; most often', parts.most_common(3))
    print('answers a scene', dict(sorted(Counter(len(works) for _, works in found).items())), '; near-square', sum(works[0]['square'] for _, works in found), '; standing', sum(job['kind'] == 'standing' for job, _ in found))
    print('hand from the piece, mm (10, 50, 90%)', np.percentile([job['from_piece_mm'] for job, _ in found], [10, 50, 90]).round().tolist())
    turning = [row for row in good if abs(row['least_deg']) > 15]
    half = np.array([row['after_half_s'] / row['turns_deg'] for row in turning])
    print('share of the turn after 0.5 s', np.percentile(half, [25, 50, 75]).round(2).tolist(), '; first the wrong way', int((half < -.05).sum()), 'of', len(half))
print('minutes of one process', round(seconds / 60), '; errors', sum('trace' in row for job in jobs for row in job['rows']))
