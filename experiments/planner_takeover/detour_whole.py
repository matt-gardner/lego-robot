"""How long is the hand's way in ordinary whole grasps, over the straight one, from the start at joints 0 to the closing? usage: detour_whole.py DATA COUNT"""
import json
from pathlib import Path
import sys

import new_starts
import numpy as np

data, rng = Path(sys.argv[1]), np.random.default_rng(1)
arm, paths, rows = new_starts.begin(data), sorted((data / 'trajectories').glob('*/*/trajectory.json')), []
for k in rng.permutation(len(paths)):
    doc = json.loads(paths[k].read_text())
    if doc['command']['phrase'] != 'grasp' or doc.get('correction'):
        continue
    with np.load(paths[k].parent / 'motion.npz') as file:
        if 'tick_joint_positions_rad' not in file:
            continue
        q, phase = file['tick_joint_positions_rad'].astype(float), file['tick_phase']
    begin, close = int(np.flatnonzero(phase == 'approach')[0]), int(np.flatnonzero(phase == 'close')[0])
    hands = np.array([arm.site(row)[:3] for row in q[begin:close + 1:10]])
    straight = np.linalg.norm(hands[-1] - hands[0])
    pan = abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(*hands[-1][1::-1]) - np.arctan2(*hands[0][1::-1]))))))
    rows.append((np.linalg.norm(np.diff(hands, axis=0), axis=1).sum() / straight, pan, straight * 1e3))
    if len(rows) == int(sys.argv[2]):
        break
rows = np.array(rows)
print(len(rows), 'grasps; way over straight 10/50/90/100%', np.percentile(rows[:, 0], [10, 50, 90, 100]).round(2), 'over 1.4:', int((rows[:, 0] > 1.4).sum()), '; swing about the base, deg', np.percentile(rows[:, 1], [10, 50, 90]).round())
for low, high in ((0, 30), (30, 60), (60, 90), (90, 181)):
    some = rows[(rows[:, 1] >= low) & (rows[:, 1] < high)]
    print(f'swing {low}-{high}:', len(some), 'over 1.4:', int((some[:, 0] > 1.4).sum()))
