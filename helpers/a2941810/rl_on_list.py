"""The tasks of the RL run after the test (coordinator, Dec 30 15:2xZ): grasps, of every 20 nine in piles of 80 and more, nine in piles of 40 to 79, two in smaller ones. Least played first; piles take turns. None of the 40 fixed tasks and nothing on their piles, no barred and no ask-only pile.
usage: rl_on_list.py      writes rl-starts-on.json"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import torch

W, P, O = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_ROOT']) / 'outputs'
pile = lambda row: row['trajectory'].split('/')[0]
size = lambda row: 2 if row['pieces'] >= 80 else 1 if row['pieces'] >= 40 else 0
fixed = {pile(row) for row in json.loads((P / 'rl-measure-1/STARTS.json').read_text())}
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
used = Counter()
for run in ('rl-sft-2', 'rl-test-1'):
    used.update(torch.load(O / run / 'state.pt', map_location='cpu', weights_only=False)['tasks']['used'])
rows = [row for row in json.loads((W / 'rl-starts-mixed.json').read_text()) if row['command'] == 'grasp' and row['late']['phase'] == 'close' and -2.55 <= row['late']['offset_s'] <= -1.45 and row['use'] == 'training'
        and pile(row) not in fixed | barred and int(sha256(pile(row).encode()).hexdigest(), 16) % 5]
random.Random(6).shuffle(rows)
turn, groups = Counter(), defaultdict(list)
for row in sorted(rows, key=lambda row: used[row['name']]):
    turn[pile(row)] += 1
    groups[size(row)].append((used[row['name']], turn[pile(row)], len(groups[size(row)]), row))
groups = {g: [row for *_, row in sorted(own, key=lambda x: x[:3])] for g, own in groups.items()}
print('to choose from', {('<40', '40-79', '80+')[g]: len(own) for g, own in groups.items()}, 'never played', {('<40', '40-79', '80+')[g]: sum(not used[row['name']] for row in own) for g, own in groups.items()})
order, found = [2, 1] * 4 + [0] + [2, 1] * 5 + [0], []
for i in range(1200):
    if not groups[order[i % 20]]:
        break
    found.append(groups[order[i % 20]].pop(0))
(W / 'rl-starts-on.json').write_text(json.dumps(found))
print(len(found), 'tasks', Counter(('<40', '40-79', '80+')[size(row)] for row in found), 'piles', len({pile(row) for row in found}), 'played before', sum(used[row['name']] > 0 for row in found))
