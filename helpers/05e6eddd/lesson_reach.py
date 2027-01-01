"""lesson_reach.py   How far from the robot the told piece lies at the start, and the goal, in the grasp and place lessons of the loop's two lists, and in the loop's tasks and Matt's own plays. Read only."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B = Path('/mnt/data/lego-planner-takeover')
L = B / 'loop'
lines = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
gone = {row.get('trajectory') for path in L.glob('withdrawn*.jsonl') for row in lines(path)}
piece, goal = defaultdict(list), defaultdict(list)
for name, whose in (('answered-held.jsonl', 'mine'), ('answered.jsonl', '21f1f7ff')):
    for row in lines(L / name):
        folder = L / 'answered/trajectories' / row['trajectory']
        if row['trajectory'] in gone or not folder.exists():
            continue
        doc = json.loads((folder / 'trajectory.json').read_text())
        command = doc['command']
        if command['phrase'] not in ('grasp', 'place'):
            continue
        with np.load(folder / 'motion.npz') as file:
            k = min(int(np.searchsorted(file['time_s'], doc['correction']['decision_tick'] * .002 - 1e-6)), len(file['time_s']) - 1)
            at = file['body_poses_xyz_wxyz'][k, command['target_index'], :2].astype(float)
        key = f"{whose} {command['phrase']}"
        piece[key].append(np.hypot(*at))
        if command.get('goal_xy'):
            goal[key].append(np.hypot(*command['goal_xy']))
for what, found in (('PIECE', piece), ('GOAL', goal)):
    for key, values in sorted(found.items()):
        v = np.array(values) * 1e3
        print(what, key, len(v), 'median', round(np.median(v)), 'most', round(v.max()), '| beyond 30/33/35 cm:', *(f'{(v > m).sum()} ({(v > m).mean() * 100:.1f} %)' for m in (300, 330, 350)))
