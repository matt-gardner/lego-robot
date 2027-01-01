"""Is there an easier sign than the distance? Hand gone (10+ cm): how the hand has been moving in the last 4 pictures the model gets, in windows with the piece short and with the piece done; in the set and in the push panel. Speed along the line to the piece, mm a picture: over 0 away from it. And how far into the recording. CPU.
usage: motion_sign.py rlN"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.trajectory_data import load_trajectory
from push_panel import hand

W, C = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}'
s = Snapshot(C / 'sft')
E, R = s.view.report['corrections'], s.view.report['recordings']
frames = {}
for key, (_, _, segment, _, _) in s.data.items():
    rid = s.segments[segment][0]['recording_id']
    if R[rid]['command'] == 'push' and E[rid].get('newest') in ('rl1-short', 'rl1-own', 'rl1'):
        frames.setdefault(rid, []).append(int(key.rsplit(':', 1)[1]))
rng, found = np.random.default_rng(1), {}
chosen = sorted(frames)
chosen = [chosen[i] for i in rng.permutation(len(chosen))[:500]]
for rid in chosen:
    t = load_trajectory(C / 'trajectories' / R[rid]['trajectory'])
    joints, piece, goal = np.asarray(t['joint_positions_rad']), np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :3], np.asarray(t.command['goal_xy'], float)
    left = 1000 * np.linalg.norm(piece[:, :2] - goal, axis=1)
    group = {'done': [], 'short': []}
    for f in sorted(frames[rid]):
        far = np.linalg.norm(hand(joints[f]) - piece[f])
        if far >= .10 and (left[f] <= 8 or 8 < left[f] <= 25):
            group['done' if left[f] <= 8 else 'short'].append(f)
    for name, own in group.items():
        for f in own if len(own) <= 4 else rng.choice(own, 4, replace=False):
            low = max(f - 3, 0)
            speed = (np.linalg.norm(hand(joints[f]) - piece[f]) - np.linalg.norm(hand(joints[low]) - piece[f])) / max(f - low, 1) * 1000
            found.setdefault(name, []).append((speed, f, len(own)))
for name, own in found.items():
    own = np.array(own)
    print(f'{name}: {len(own)} windows | hand away from the piece, mm a picture: 10/50/90%', np.percentile(own[:, 0], [10, 50, 90]).round(2).tolist(), f'| leaving (> .5) {(own[:, 0] > .5).mean():.0%}, still {(abs(own[:, 0]) <= .5).mean():.0%}, approaching {(own[:, 0] < -.5).mean():.0%} | picture number', np.percentile(own[:, 1], [10, 50, 90]).tolist(), f'| within the first 4 pictures {(own[:, 1] < 4).mean():.0%}')
rows = [r for r in pickle.loads((W / 'push-panel.pkl').read_bytes()) if r['moment'] == 'gone' and r['state'] == 'done']
norm = json.loads((Path(os.environ['LEGO_ROOT']) / 'outputs/night-1/weights-1500-mean/metadata.json').read_text())['normalization']
from so101.trajectory_data import decode_joints
own = []
for r in rows:
    past = [hand(decode_joints((np.asarray(h) * np.asarray(norm['state_std']) + np.asarray(norm['state_mean'])).astype(np.float32), r['limits'])) for h in r['sample']['history_state']]
    own.append((np.linalg.norm(past[-1] - r['piece']) - np.linalg.norm(past[0] - r['piece'])) / 3 * 1000)
print('PANEL, both states the same motion:', len(own), '10/50/90%', np.percentile(own, [10, 50, 90]).round(2).tolist(), f'| leaving {np.mean(np.array(own) > .5):.0%}')
