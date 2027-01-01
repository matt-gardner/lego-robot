"""at_goal_lessons.py   Taught lessons (not withdrawn) that begin with the told piece in the hand within 25 mm of its goal and under 20 mm high, or opened beside it: how many, and how many with goals at 27 cm or more. Reads the START of each lesson. Read only."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

returns.begin()
arm = returns.tools['arm']
B = Path('/mnt/data/lego-planner-takeover')
D, C = B / 'data', Counter()
for work in sorted((B / 'other-commands').glob('elsewhere-place-*')):
    for f in sorted(work.glob('trajectories/*/traj_*')):
        try:
            t = load_trajectory(f, piles=D / 'piles', robots=D / 'robot')
        except Exception:
            C['unreadable'] += 1
            continue
        c = t.command
        if c.get('phrase') != 'place':
            continue
        doc = json.loads((f / 'trajectory.json').read_text())
        k0 = min(int(np.searchsorted(t['time_s'], doc.get('correction', {}).get('policy_from_tick', 0) * .002 - 1e-6)), len(t['time_s']) - 1)
        p, q = t['body_poses_xyz_wxyz'][k0, c['target_index']].astype(float), t['joint_positions_rad'][k0].astype(float)
        x = planner.surface_points(t.pile.part_bytes[c['target_index']]) @ planner.rotation(p[3:]).T + p[:3]
        off, low = np.linalg.norm(planner.box_centre(x)[:2] - c['goal_xy'][:2]) * 1e3, (x[:, 2].min() - planner.TABLE_Z) * 1e3
        tip = np.linalg.norm(x - arm.site(q)[:3], axis=1).min() * 1e3
        C['all places'] += 1
        if off > 25 or low > 20:
            continue
        phases = [str(doc.get('correction', {}).get('made', 'loop or Matt'))]
        closing = np.degrees(t['joint_positions_rad'][k0:, 5].astype(float))
        opens = closing.max() - closing[0]
        state = 'hand away' if tip > 20 else 'jaw opening wide' if opens < 3 else 'at the piece'
        where = 'at goal (<5)' if off < 5 else '5-8 mm off' if off < 8 else '8-25 mm off'
        C[('GOAL >=27 cm ' if np.hypot(*c['goal_xy'][:2]) >= .27 else 'nearer ') + where + ', ' + ('on table' if low < 2 else 'over it') + ', ' + state + ', first phase ' + phases[0]] += 1
for key, n in sorted(C.items(), key=lambda v: -v[1]):
    print(n, key)
