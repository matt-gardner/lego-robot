"""The 60 tasks of the three ways, begun from poses like those Matt's arm stood in (Dec 31): the poses of his tries with the hand 4.5 cm or higher, and the same mirrored; per task the first, in a random order, whose hand is 7 cm or more from every piece (6 on the way there). The arm is moved there by the player (rollouts.py, moves). usage: anywhere_starts.py -> ways-d/STARTS.json"""
import json
import os
from pathlib import Path

import numpy as np

from push_panel import hand
from so101.trajectory_data import load_trajectory

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
POSES = [[19, -26, 26, 0, 0, 22], [36, -20, 31, 58, -66, 22], [-6, 14, -13, 46, -44, -1], [23, 48, -53, 69, -132, 8]]
POSES += [[-q[0], *q[1:4], -q[4], q[5]] for q in POSES]
rows, out, used = json.loads((P / 'ways-a/STARTS.json').read_text()), [], []
for i, row in enumerate(rows):
    t = load_trajectory(P / 'rl-starts-1/data/trajectories' / row['trajectory'])
    pieces, start, limits = np.asarray(t['body_poses_xyz_wxyz'])[0, :, :3], np.asarray(t['joint_positions_rad'])[0], np.asarray(t.joint_limits)
    for k in np.random.default_rng([31, i]).permutation(len(POSES)):
        pose = np.clip(np.radians(POSES[k]), limits[:, 0], limits[:, 1])
        way = min(np.linalg.norm(pieces - hand(start + (pose - start) * u), axis=1).min() for u in np.linspace(0, 1, 21))  # Also on the way there.
        if np.linalg.norm(pieces - hand(pose), axis=1).min() >= .07 and way >= .06:
            used.append(int(k))
            out.append(dict(row, pose=POSES[k]))
            break
(P / 'ways-d').mkdir(exist_ok=True)
(P / 'ways-d/STARTS.json').write_text(json.dumps(out))
print(len(out), 'of', len(rows), 'tasks, poses used', np.bincount(used, minlength=len(POSES)).tolist())
