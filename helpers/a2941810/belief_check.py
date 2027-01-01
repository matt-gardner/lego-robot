"""How often is the robot's own belief about holding right, over whole recordings? CPU, light. usage: belief_check.py"""
import collections
import json
from pathlib import Path
import sys

sys.path[:0] = ['/Volumes/App Storage/lego-robot-data/outputs/scratch-a2941810/code-seen/src']
import numpy as np
from so101.control_model.seen_command import Belief, between_jaws
from so101.trajectory_data import load_trajectory

R = Path('/Volumes/App Storage/lego-robot-data/data')
rig = json.loads(np.load(sys.path[0] + '/so101/renderer_profiles/dense_arm_visual_v1.npz')['meta'].item())['camera']
cur = lambda s: json.loads((s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
rng = np.random.default_rng(1)
sets = {'ordinary': (cur(R / 'sft'), R / 'trajectories')}
C = cur(R / 'corrections/all-corrections-1/sft')
sets['corrections'] = C, R / 'corrections/all-corrections-1/trajectories'
for name, (report, root) in sets.items():
    kinds = {}
    for rid, row in report['recordings'].items():
        kind = row['command'] if name == 'ordinary' else f"{row['command']} {report['corrections'][rid].get('newest', 'older')}"
        kinds.setdefault(kind, []).append(row['trajectory'])
    for kind, rows in sorted(kinds.items()):
        table, first = collections.Counter(), collections.Counter()
        for i in rng.choice(len(rows), min(25, len(rows)), replace=False):
            t = load_trajectory(root / rows[i])
            links, b = t['arm_poses_xyz_wxyz'], t['body_poses_xyz_wxyz'][:, t.command['target_index']]
            told = t['applied_joint_targets_rad'][np.maximum(t.observation_ticks, 1) - 1, 5]
            jaw, belief = t['joint_positions_rad'][:, 5], Belief()
            for f in range(len(links)):
                hand = between_jaws(links[f, rig['link']], rig)
                belief.step(b[f], hand, jaw[f], told[f])
                # The truth, roughly: well above its resting height and near the jaws.
                near = np.linalg.norm(b[f, :3] - hand) < .035
                lifted = b[f, 2] > min(b[:, 2].min(), b[0, 2]) + .015 and near
                table['held' if lifted else 'on the table', 'believed' if belief.held else 'not'] += 1
        n = lambda a, x: table[a, x]
        up, down = n('held', 'believed') + n('held', 'not'), n('on the table', 'believed') + n('on the table', 'not')
        print(f"{name:12} {kind:44} lifted: believed {n('held', 'believed') / max(up, 1):5.1%} of {up:5} | on the table: believed {n('on the table', 'believed') / max(down, 1):5.1%} of {down}")
