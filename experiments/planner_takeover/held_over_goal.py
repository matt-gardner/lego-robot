"""How many corrections begin with the piece held over its goal but still up. usage: held_over_goal.py DATA FOLDER ...

FOLDER holds ``trajectories``. For each place: how far the held piece is off its goal (level, middle of its box) and how high its lowest
point is over the table at the decision, and how far it has sunk 0.5 s later. Held: over 2 mm up and moving with the hand.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

data = Path(sys.argv[1])
for folder in map(Path, sys.argv[2:]):
    rows, places, states = [], 0, set()
    for path in sorted((folder / 'trajectories').glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        if doc['command']['phrase'] != 'place' or not doc.get('correction'):
            continue
        places += 1
        recording = load_trajectory(path.parent, piles=data / 'piles', robots=data / 'robot')
        target, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
        cloud, poses = planner.surface_points(recording.pile.part_bytes[target]), recording['body_poses_xyz_wxyz'][:, target].astype(float)
        first = int(np.searchsorted(recording.observation_ticks, doc['correction']['decision_tick']))

        def lies(i):
            pose = poses[min(i, len(poses) - 1)]
            points = cloud @ planner.rotation(pose[3:]).T + pose[:3]
            return np.linalg.norm((points.min(0) + points.max(0))[:2] / 2 - goal) * 1e3, (points[:, 2].min() - planner.TABLE_Z) * 1e3
        off, up = lies(first)
        rests = np.array(poses[0, :3])
        if up > 2 and np.linalg.norm(poses[first, :3] - rests) > .003:
            before, after = (np.linalg.norm(poses[max(0, first + k), :3] - poses[max(0, first + k - 1), :3]) * 30e3 for k in (0, -3))
            rows.append((off, up, up - lies(first + 15)[1], max(before, after)))
            states.add((doc['correction'].get('same_state') or {}).get('id') or doc['correction']['attempt'])
    rows = np.array(rows)
    print(f'{folder.name}: {places} places; held in the air {len(rows)} from {len(states)} states')
    if len(rows):
        near = rows[(rows[:, 0] <= 10) & (rows[:, 1] >= 5) & (rows[:, 1] <= 40)]
        still = near[near[:, 3] < 10]
        print(f'   over the goal (within 10 mm) and 5-40 mm up: {len(near)}, of them the piece nearly still (under 10 mm/s) {len(still)}, {np.sum(near[:, 0] <= 6)} within 6 mm')
        for words, some in (('all of these', near), ('nearly still', still)):
            if len(some):
                print(f'   {words}: sinks in the first 0.5 s by', np.percentile(some[:, 2], [10, 50, 90]).round(1).tolist(), 'mm; heights', np.percentile(some[:, 1], [10, 50, 90]).round(1).tolist())
