"""where_ends.py WORK TRAJ...   For answers in which the piece is not seen at the end: its error, its height over the table, and how near the closest other piece is, from the motion. Read only."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
for name in sys.argv[2:]:
    for folder in (B / 'other-commands' / sys.argv[1]).glob(f'trajectories/*/traj_{name}*'):
        t = load_trajectory(folder, piles=B / 'data/piles', robots=B / 'data/robot')
        i, goal, P = t.command['target_index'], np.asarray(t.command['goal_xy']), t['body_poses_xyz_wxyz'][-1].astype(float)
        X = [planner.surface_points(part) @ planner.rotation(p[3:]).T + p[:3] for part, p in zip(t.pile.part_bytes, P)]
        gap = min((cKDTree(x).query(X[i])[0].min(), k) for k, x in enumerate(X) if k != i)
        over = [k for k, x in enumerate(X) if k != i and ((np.abs(x[:, :2] - planner.box_centre(X[i])[:2]) < .004).all(1) & (x[:, 2] > X[i][:, 2].max())).any()]
        print(folder.parent.name, folder.name[:13], 'off mm', round(float(np.linalg.norm(planner.box_centre(X[i])[:2] - goal)) * 1e3, 1), 'lowest over the table mm', round((X[i][:, 2].min() - planner.TABLE_Z) * 1e3, 2), 'nearest other piece mm', round(gap[0] * 1e3, 1), 'pieces over it', over)
