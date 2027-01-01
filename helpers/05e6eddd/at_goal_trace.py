"""at_goal_trace.py FOLDER ATTEMPT_END...   What goes on at the goal, every 1.5 s from 2 s before the piece is first near it (30 mm): time, error and height of the told piece (mm), nearest fingertip (mm), jaw (deg), which other pieces move. Read only."""
import json
import sys
from pathlib import Path

import numpy as np

import returns
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

returns.begin()
arm = returns.tools['arm']
B = Path('/mnt/data/lego-planner-takeover')
D, F = B / 'data', Path(sys.argv[1])
for r in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()):
    if r['command'] != 'place' or not r['attempt'].endswith(tuple(sys.argv[2:])):
        continue
    t = load_trajectory(B / r['recordings'] / 'trajectories' / r['trajectory'], piles=D / 'piles', robots=D / 'robot')
    with np.load(F / 'motion' / (r['attempt'] + '.npz')) as m:
        T, Q, A = m['time_s'].astype(float), m['joint_positions_rad'].astype(float), m['body_poses_xyz_wxyz'].astype(float)
    P = A[:, r['target']]
    cloud = planner.surface_points(t.pile.part_bytes[r['target']])
    X = [cloud @ planner.rotation(p[3:]).T + p[:3] for p in P]
    off = np.array([np.linalg.norm(planner.box_centre(x)[:2] - r['goal']) for x in X]) * 1e3
    low = np.array([x[:, 2].min() - planner.TABLE_Z for x in X]) * 1e3
    tip = np.array([np.linalg.norm(x - arm.site(q)[:3], axis=1).min() for x, q in zip(X, Q)]) * 1e3
    near = np.flatnonzero((off < 30) & (low < 30))
    start = int(near[0]) if len(near) else 0
    moved = np.linalg.norm(A[-1, :, :3] - A[0, :, :3], axis=1) * 1e3
    others = [(int(i), round(float(moved[i]))) for i in np.argsort(-moved) if i != r['target'] and moved[i] > 20][:5]
    print(r['attempt'][-6:], r.get('start'), 'pieces', r.get('pieces'), 'goal at', round(float(np.hypot(*r['goal'])) * 1e3), 'mm; others moved', others, '| furthest', r['outcome'].get('furthest'), '| lift', round(r['outcome']['progress']['most_lift_mm']))
    step = max(1, int(round(1.5 / np.median(np.diff(T)))))
    for k in range(max(0, start - step), len(T), step):
        print('   %5.1f s  off %5.1f  low %5.1f  tip %5.1f  jaw %4.0f' % (T[k], off[k], low[k], tip[k], np.degrees(Q[k, 5])))
