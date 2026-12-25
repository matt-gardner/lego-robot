"""Checks a set of same-state groups independently of the code that made them. usage: check_groups.py SET_FOLDER

In each group, everything up to the decision must be equal to the bit; pieces must differ; at least 53 camera frames must follow.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

groups, bad = defaultdict(list), Counter()
for path in sorted(Path(sys.argv[1]).glob('trajectories/*/*/trajectory.json')):
    doc = json.loads(path.read_text())
    groups[doc['correction']['same_state']['id']].append((doc, path.parent / 'motion.npz'))
visible, ids, sizes = [], Counter(), Counter(len(g) for g in groups.values())
for name, members in groups.items():
    first, tick = None, members[0][0]['correction']['decision_tick']
    targets = [doc['command']['target_index'] for doc, _ in members]
    bad['a piece twice'] += len(set(targets)) != len(targets)
    bad['without the original piece'] += members[0][0]['correction']['same_state']['original_target'] not in targets
    for doc, file in members:
        ids[doc['recording_sha256']] += 1
        visible.append(doc['correction']['same_state']['target_pixels'] > 0)
        with np.load(file) as z:
            frames = int(np.flatnonzero(np.rint(z['time_s'] / .002) == tick)[0])
            before = [z['requested_joint_targets_rad'][:tick], z['applied_joint_targets_rad'][:tick], z['tick_joint_positions_rad'][:tick + 1], z['tick_joint_velocities_rad_s'][:tick + 1],
                      z['body_poses_xyz_wxyz'][:frames + 1], z['arm_poses_xyz_wxyz'][:frames + 1]]
            bad['too short'] += len(z['time_s']) - frames < 53
            bad['not a success'] += not doc['success']
            lift = z['body_poses_xyz_wxyz'][-1, doc['command']['target_index'], 2] - z['body_poses_xyz_wxyz'][frames, doc['command']['target_index'], 2]
            bad['piece not lifted 1 cm at the end'] += lift < .01
        if first is None:
            first = before
        bad['differs before the decision'] += any(a.shape != b.shape or a.tobytes() != b.tobytes() for a, b in zip(first, before))
print(len(groups), 'groups', len(visible), 'recordings', 'sizes', dict(sizes), 'in the image', round(float(np.mean(visible)), 2), 'same identity twice', sum(n > 1 for n in ids.values()))
print('problems:', {key: int(n) for key, n in bad.items() if n} or 'none')
