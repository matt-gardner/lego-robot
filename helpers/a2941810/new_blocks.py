"""05e6eddd's new starts (pieces never recorded for a command) as my blocks: names of three digits, every block a mix of the commands, no pile twice in a block. Training piles only.
usage: new_blocks.py FIRST_BLOCK   CPU; writes rollouts-d<n>/starts.json"""
from collections import Counter, defaultdict, deque
import json
import os
from pathlib import Path
import sys

import numpy as np

W = Path(__file__).parent
sys.path[:0] = ['/Users/matt/lego-robot-play/src']
from so101.sft_view import SftView, current, upcoming_piles

data, P, first = Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER']), int(sys.argv[1])
F = P / 'other-commands/new-starts'
report, upcoming = SftView(data / 'sft/revisions' / current(data / 'sft')).report, upcoming_piles(data / 'sft')
held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
names = {n.split('/')[0] for n in held} | set(report.get('validation_piles', {})) | set(upcoming)
blocked = {r['pile_sha256'] for r in report['reserved_entries']} | {r['pile_sha256'] for r in report['recordings'].values() if r['trajectory'] in held} | set(report.get('validation_piles', {}).values()) | set(upcoming.values())
names |= {r['trajectory'].split('/')[0] for r in report['recordings'].values() if r['pile_sha256'] in blocked}
judged = set()
for f in (W / 'wide-starts.json', W / 'fair.json', W / 'drift-validation.json', W / 'wide-pushes-from-rest.json'):
    judged |= {part for r in json.loads(f.read_text()) for part in str(r.get('trajectory', '')).split('/') if part.startswith('pile_')}
for f in P.glob('*EVALUATION-ONLY*/attempts.jsonl'):
    judged |= {r['pile'] for r in map(json.loads, open(f)) if r.get('pile')}
judged |= {f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*') for f in P.glob(f'{g}/trajectories/pile_*')}
judged |= {json.loads(l)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for l in open(f)}
rng, queue, refused = np.random.default_rng(20261226), {}, Counter()
for command in ('grasp', 'place', 'push', 'view'):
    rows = json.loads((F / f'night-{command}.json').read_text())
    good = []
    for r in rows:
        pile = r['trajectory'].split('/')[0]
        if pile in names or pile in judged:
            refused[f'{command}: judged or reserved pile'] += 1
        elif not (F / 'data/trajectories' / r['trajectory'] / 'trajectory.json').exists():
            refused[f'{command}: no recording'] += 1
        else:
            assert r['command'] == command and not r.get('for_score'), r['name']
            good.append(r)
    queue[command] = deque(good[i] for i in rng.permutation(len(good)))
total = {c: len(q) for c, q in queue.items()}
blocks = max(1, round(sum(total.values()) / 100))
print('usable', total, 'left out', dict(refused), '|', blocks, 'blocks')
for b in range(blocks):
    n, taken, rows = first + b, set(), []
    for command, q in queue.items():
        want = round(total[command] * (b + 1) / blocks) - round(total[command] * b / blocks)
        for _ in range(len(q)):
            if want and q[0]['trajectory'].split('/')[0] not in taken:
                rows.append(q.popleft())
                taken.add(rows[-1]['trajectory'].split('/')[0])
                want -= 1
            else:
                q.rotate(-1)
            if not want:
                break
    rows = [rows[i] for i in rng.permutation(len(rows))][:100]
    out = W / f'rollouts-d{n}'
    assert not (out / 'attempts.jsonl').exists(), 'this block has begun'
    out.mkdir(exist_ok=True)
    base = 100 * ((n - 6) % 10)
    rows = [dict(r, origin=r['name'], name=f'd{base + i:03}a', place=base + i) for i, r in enumerate(rows)]
    (out / 'starts.json').write_text(json.dumps(rows, indent=1))
    print('block', n, len(rows), dict(Counter(f"{r['command']} {r['kind']}" for r in rows)), '| shifted', sum('joint_offset' in r['late'] for r in rows))
print('not placed', {c: len(q) for c, q in queue.items()})
