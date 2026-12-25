"""Whether answers on the way down are nearer AND lower after the 0.5 s a policy carries out. usage: lowering_first_half.py OUT [OUT ...]"""
import json
from pathlib import Path
import sys

import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

DATA = Path('/mnt/data/lego-planner-takeover/data')
for out in map(Path, sys.argv[1:]):
    rows, bad = [], []
    for path in sorted((out / 'trajectories').glob('*/*/trajectory.json')):
        recording = load_trajectory(path.parent, piles=DATA / 'piles', robots=DATA / 'robot')
        target, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'])
        cloud = planner.surface_points(recording.pile.part_bytes[target])
        start = int(np.searchsorted(recording.observation_ticks, recording.doc['correction']['decision_tick']))

        def where(i):
            pose = recording['body_poses_xyz_wxyz'][min(i, len(recording.observation_ticks) - 1), target].astype(float)
            points = cloud @ planner.rotation(pose[3:]).T + pose[:3]
            return np.linalg.norm((points.min(0) + points.max(0))[:2] / 2 - goal) * 1e3, (points[:, 2].min() - planner.TABLE_Z) * 1e3
        rows.append((*where(start - 3), *where(start), *where(start + 15), *where(start + 30)))
        if rows[-1][2] > 5 and not (rows[-1][4] < rows[-1][2] - .5 and rows[-1][5] < rows[-1][3] - .5):
            bad.append(path.parent.name)
    rows = np.array(rows)
    far = rows[rows[:, 2] > 5]
    print(f'{out.name}: {len(rows)} answers, {len(far)} beginning over 5 mm off; nearer and lower after 0.5 s: {len(far) - len(bad)}; not: {bad[:5]}')
    print('  of those over 5 mm, middle: off', np.median(far[:, [2, 4, 6]], axis=0).round(1).tolist(), 'mm at 0, 0.5, 1 s; height', np.median(far[:, [3, 5, 7]], axis=0).round(1).tolist(), '; sinking before', round(float(np.median(far[:, 1] - far[:, 3])) * 10), 'mm/s, in the first 0.5 s', round(float(np.median(far[:, 3] - far[:, 5])) * 2), 'mm/s')
