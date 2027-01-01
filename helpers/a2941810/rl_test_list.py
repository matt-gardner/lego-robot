"""The tasks of the RL test (rl-plan.md): grasps only, one a pile, none on a pile of the 40 fixed tasks, listed 1.5 to 2.5 s before the jaws close. Least played first; of every 20 four in small piles, nine in piles of 40 to 79, seven in larger ones.
usage: rl_test_list.py [N=300]     writes rl-starts-test.json"""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

import torch

W, P, count = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'other-commands', int(sys.argv[1]) if len(sys.argv) > 1 else 300
pile = lambda row: row['trajectory'].split('/')[0]
size = lambda row: 2 if row['pieces'] >= 80 else 1 if row['pieces'] >= 40 else 0
fixed = {pile(row) for row in json.loads((P / 'rl-measure-1/STARTS.json').read_text())}
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
used = Counter(torch.load(Path(os.environ['LEGO_ROOT']) / 'outputs/rl-sft-2/state.pt', map_location='cpu', weights_only=False)['tasks']['used'])
rows = [row for row in json.loads((W / 'rl-starts-mixed.json').read_text()) if row['command'] == 'grasp' and row['late']['phase'] == 'close' and -2.55 <= row['late']['offset_s'] <= -1.45 and row['use'] == 'training'
        and pile(row) not in fixed | barred and int(sha256(pile(row).encode()).hexdigest(), 16) % 5]
random.Random(5).shuffle(rows)
rows.sort(key=lambda row: used[row['name']])
seen, groups = set(), ([], [], [])
for row in rows:
    if pile(row) not in seen:
        seen.add(pile(row))
        groups[size(row)].append(row)
print('to choose from', [len(group) for group in groups])
order = [1, 2, 1, 0, 1, 2, 1, 2, 0, 1, 2, 1, 2, 1, 0, 2, 1, 2, 0, 1]
found = [groups[g].pop(0) for i in range(count) for g in [order[i % 20]] if groups[g]]
(W / 'rl-starts-test.json').write_text(json.dumps(found))
print(len(found), 'tasks', Counter(size(row) for row in found), 'played before', sum(used[row['name']] > 0 for row in found))
