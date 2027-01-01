"""Which stored push corrections of mix-windows come from recordings to be left out? Found by what they hold: the arm's last four states and the 50 orders that follow, both as the recording has them. CPU, one file at a time.
-> leave-out-stored.json {file: {part: [rows]}}"""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.trajectory_data import decode_actions, encode_joints, load_trajectory

torch.set_num_threads(1)
s = json.loads((ROOT / 'outputs/clean-corrections/training/averaged/metadata.json').read_text())['normalization']
mean, std, amean, astd = (np.asarray(s[k], float) for k in ('state_mean', 'state_std', 'action_mean', 'action_std'))
listed = [line.split()[0] for x in 'GE' for line in (P / f'results/push-goal/leave-out-moved-early-{x}.txt').read_text().splitlines() if line.strip()]
at, no_folder = defaultdict(list), []
for n, name in enumerate(listed):
    folders = sorted({f.resolve() for f in (ROOT / 'data/corrections').glob(f"*/trajectories/{name.split('-')[0]}/traj_{name.split('-')[-1]}*")})
    if not folders:
        no_folder.append(name)
        continue
    t = load_trajectory(folders[0])
    states, orders, ticks = encode_joints(np.asarray(t['joint_positions_rad']), t.joint_limits), encode_joints(np.asarray(t['requested_joint_targets_rad']), t.joint_limits), np.asarray(t.observation_ticks)
    states = np.asarray(states, float)  # The same type as the stored ones, or the rounded keys differ.
    for i, tick in enumerate(ticks):
        rows = np.minimum(np.round(tick + np.arange(50) / 30 / .002).astype(int), len(orders) - 1)
        at[tuple(np.round(states[i], 1))].append((name, states[i], orders[rows]))
print(len(listed), 'listed, without a folder here', len(no_folder), '| frames', sum(map(len, at.values())), flush=True)
found, windows, only_state, names, off = {}, 0, 0, Counter(), []
for file in sorted((W / 'mix-windows').glob('[0-9]*.pt')):
    for part, b in torch.load(file, weights_only=False).items():
        if part == 'ordinary':
            continue
        for i, task in enumerate(b['task']):
            if task != 'push':
                continue
            windows += 1
            state = b['history_state'][i, -1].numpy() * std + mean
            last = (b['history_action'][i, -1].numpy() * astd + amean).astype(np.float32)
            keys = [np.round(state + d, 1) for d in (0, -.03, .03)]
            near = [x for k in {tuple(k) for k in keys} for x in at.get(k, ()) if np.abs(x[1] - state).max() < .01]
            if not near:
                continue
            plan, valid = decode_actions(b['actions'][i].numpy(), last, s), ~b['action_is_pad'][i].numpy()
            gaps = [(float(np.abs(x[2] - plan)[valid].max()) if valid.any() else 0., x[0]) for x in near]
            gap, name = min(gaps)
            off.append(gap)
            if gap < .5:
                found.setdefault(file.name, {}).setdefault(part, []).append(i)
                names[name] += 1
            else:
                only_state += 1
print('push corrections stored', windows, '| from listed recordings', sum(names.values()), 'windows of', len(names), 'recordings | same state, other orders', only_state)
print('largest difference of the orders, percentiles 5/50/95', np.percentile(off, (5, 50, 95)).round(3).tolist() if off else None)
(W / 'leave-out-stored.json').write_text(json.dumps(found))
