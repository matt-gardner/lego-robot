"""The practice list for lessons-1's own failures (coordinator, Dec 30 01:40Z): ~300 training tasks, one try each, never a score. -> other-commands/practice-1/STARTS.json
Tasks not played by the RL runs first; at most two a pile; from rest where the task is a whole one. usage: practice_list.py"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch

from rl_tasks import Tasks
from so101.trajectory_data import load_trajectory

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
DATA = P / 'other-commands/rl-starts-1/data'
rows = json.loads((W / 'rl-starts-mixed.json').read_text())
used = torch.load(ROOT / 'outputs/rl-sft-2/state.pt', map_location='cpu', weights_only=False, mmap=True)['tasks']['used']
barred, probe = set(json.loads((W / 'barred-piles.json').read_text())['barred']), set(json.loads((P / 'results/unused-piles/probe.json').read_text()))
pile = lambda r: r['trajectory'].split('/')[0]
size = lambda r: '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else '<40'
tasks = Tasks(lambda row: load_trajectory(DATA / 'trajectories' / row['trajectory']), lambda row: None)
pools = defaultdict(list)
for r in rows:
    if r['name'] in used or pile(r) in barred | probe or int(sha256(pile(r).encode()).hexdigest(), 16) % 5 == 0 or r.get('part') == 'finish':
        continue
    pools[r['command'], size(r)].append(r)
    tasks.add(r)
rng = np.random.default_rng(30)
for own in pools.values():
    rng.shuffle(own)
print('not played yet', {' '.join(k): len(v) for k, v in pools.items()})
WANTED = [('grasp', '80+', 4, 60), ('grasp', '40-79', 4, 55), ('grasp', '<40', 4, 20), ('place', '80+', 4, 18), ('place', '40-79', 4, 15), ('place', '80+', 1, 17), ('place', '40-79', 1, 15), ('place', '<40', 1, 10),
          ('push', '80+', 4, 25), ('push', '40-79', 4, 20), ('push', '<40', 4, 15), ('grasp', '80+', 1, 15), ('grasp', '40-79', 1, 15)]  # Step 4: from rest; 1: as listed.
found, piles, short = defaultdict(list), Counter(), {}
for command, group, step, count in WANTED:
    own, pool = found[command, group, step], pools[command, group]
    for r in list(pool):
        if len(own) == count:
            break
        if piles[pile(r)] >= 2:
            continue
        row = tasks.variant(r['name'], step)
        if row is None:
            continue
        pool.remove(r)
        piles[pile(r)] += 1
        kind = 'whole' if step == 4 else 'late'
        own.append(dict(row, kind=kind, test_kind=kind, number=0))
    if len(own) < count:
        short[f'{command} {group} {step}'] = len(own)
order = sorted(((i + .5) / len(own), k, r) for k, own in enumerate(found.values()) for i, r in enumerate(own)) if False else sorted((((i + .5) / len(own), k, i) for k, own in enumerate(found.values()) for i in range(len(own))))
lists = list(found.values())
out = [dict(lists[k][i], seed=520000 + n) for n, (_, k, i) in enumerate(order)]  # Mixed, so that a play that ends early has all kinds.
assert len({r['name'] for r in out}) == len(out) and all(r['use'] == 'training' for r in out)
folder = P / 'other-commands/practice-1'
folder.mkdir(exist_ok=True)
(folder / 'STARTS.json').write_text(json.dumps(out, indent=1))
print(len(out), 'tasks on', len(piles), 'piles', dict(Counter((r['command'], r['kind'], size(r)) for r in out)), 'too few', short, '| 40 and more', sum(r['pieces'] >= 40 for r in out))
