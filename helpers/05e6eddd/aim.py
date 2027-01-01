"""aim.py   Where the told piece is set down relative to its goal, as seen from the robot: outward (+) / inward (-) and sideways (left +), mm. For the policy's plays at the moment of opening, and for taught places at their end. Read only."""
import json
import random
import sys
from pathlib import Path

import numpy as np

import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

returns.begin()
arm = returns.tools['arm']
B = Path('/mnt/data/lego-planner-takeover')
D = B / 'data'


def split(centre, goal):
    goal, d = np.asarray(goal, float)[:2], (np.asarray(centre)[:2] - np.asarray(goal)[:2]) * 1e3
    out = goal / np.linalg.norm(goal)
    return d @ out, d @ np.array([-out[1], out[0]])


def show(name, E):
    E = np.array(E)
    if len(E):
        print(f'{name:44s} {len(E):4d}  outward mean {E[:, 0].mean():5.1f} sd {E[:, 0].std():4.1f}   left mean {E[:, 1].mean():5.1f} sd {E[:, 1].std():4.1f}   error median {np.median(np.hypot(*E.T)):4.1f}, over 8 mm {np.mean(np.hypot(*E.T) > 8):.0%}')


for F, name in ((B / 'other-commands/standard-loop921/attempts', 'standard-loop921'), (B / 'loop/plays', 'loop-plays')):
    opened = {r['attempt']: r for r in map(json.loads, Path(f'/tmp/audit/ret/letting-go-{name}.jsonl').read_text().splitlines()) if r['open_s'] is not None}
    sets = {'nearer': [], 'goal beyond 27 cm': []}
    hover = {'nearer': [], 'goal beyond 27 cm': []}
    for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
        if r['attempt'] not in opened:
            continue
        o = opened[r['attempt']]
        t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
        with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
            T, P = m['time_s'].astype(float), m['body_poses_xyz_wxyz'][:, r['target']].astype(float)
        cloud = planner.surface_points(t.pile.part_bytes[r['target']])
        place = lambda k: cloud @ planner.rotation(P[k, 3:]).T + P[k, :3]
        k = int(np.searchsorted(T, o['open_s']))
        far = 'goal beyond 27 cm' if o['goal'] >= .27 else 'nearer'
        sets[far].append(split(planner.box_centre(place(k)), r['goal']))
        high = [j for j in range(max(0, k - 120), k) if place(j)[:, 2].min() - planner.TABLE_Z > .015]
        if high:
            hover[far].append(split(planner.box_centre(place(high[-1])), r['goal']))
    for far in sets:
        show(f'{name}, {far}: at opening', sets[far])
        show(f'{name}, {far}: last at 15 mm high', hover[far])
random.seed(3)
for pattern in sys.argv[1:]:
    files = sorted((B / 'other-commands').glob(pattern + '/trajectories/*/traj_*'))
    E, far = [], []
    for f in random.sample(files, min(150, len(files))):
        try:
            t = load_trajectory(f, piles=D / 'piles', robots=D / 'robot')
        except Exception:
            continue
        c = t.command
        goal = c.get('goal_xy') if c.get('phrase') == 'place' else None
        if goal is None:
            continue
        p = t['body_poses_xyz_wxyz'][-1, c['target_index']].astype(float)
        x = planner.surface_points(t.pile.part_bytes[c['target_index']]) @ planner.rotation(p[3:]).T + p[:3]
        (far if np.hypot(*goal[:2]) >= .27 else E).append(split(planner.box_centre(x), goal))
    show('taught ' + pattern + ', nearer', E)
    show('taught ' + pattern + ', beyond 27 cm', far)
