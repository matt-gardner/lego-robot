"""The whole course of the model's own pushes and places, for labelling (262ce8a1, Dec 30). Training piles only. CPU.
Writes FOLDER-courses.json: per attempt, ten times a second, the piece's middle to the goal, the hand to the piece, its height and speed, contacts; and what each plan wants over its 1.7 s.
usage: courses.py FOLDER"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import mitsuba as mi

mi.set_variant('metal_ad_rgb')  # The part library wants one; nothing is rendered.
from push_panel import W, hand
from so101.trajectory_data import load_trajectory
from so101.wrist_renderer import PartLibrary

name, library = sys.argv[1], PartLibrary()
P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
out, found = P / name / 'attempts', []
for r in map(json.loads, (out / 'attempts.jsonl').read_text().splitlines()):
    where = next(d for d in (P / 'rl-starts-1/data', Path(os.environ['LEGO_ROOT']) / 'data') if (d / 'trajectories' / r['trajectory']).exists())
    hull = library.hull(load_trajectory(where / 'trajectories' / r['trajectory']).parts[r['target']])
    with np.load(out / 'motion' / f"{r['attempt']}.npz", allow_pickle=True) as m:
        pose, joints, times = m['body_poses_xyz_wxyz'][:, r['target']].astype(float), m['joint_positions_rad'], m['time_s'].astype(float)
    turn = Rotation.from_quat(np.roll(pose[:, 3:], -1, axis=1))
    middle, goal = pose[:, :3] + turn.apply((hull.min(0) + hull.max(0)) / 2), np.asarray(r['goal'], float)[:2]
    hands = np.array([hand(j) for j in joints])
    way = goal - middle[0, :2]
    need = float(np.linalg.norm(way))
    along = way / need
    side = np.array([-along[1], along[0]])
    # Contacts: [tick, [[link of the hand, piece (-1 the table), newtons], ...]] whenever they change.
    rows, ticks = r['outcome']['touches']['rows'], times / .002
    at = np.searchsorted([row[0] for row in rows], ticks + .5) - 1
    touch = [rows[i][1] if i >= 0 else [] for i in at]
    pick = np.unique(np.searchsorted(times, np.arange(times[0], times[-1], .1)).clip(0, len(times) - 1))
    speed = np.r_[0, np.linalg.norm(np.diff(hands, axis=0), axis=1) / np.diff(times)]
    with np.load(out / 'decisions' / f"{r['attempt']}.npz", allow_pickle=True) as d:
        plans = []
        for t, plan in zip(d['time_s'], d['plan_rad']):
            f = min(int(np.searchsorted(times, t - 1e-6)), len(times) - 1)
            path = np.array([hand(q) for q in plan[[0, 15, 30, 49]]])
            plans.append(dict(t=float(t), toward_goal=1000 * float((path[-1] - path[0])[:2] @ along), aside=1000 * float((path[-1] - path[0])[:2] @ side), up=1000 * float(path[-1, 2] - path[0, 2]), length=1000 * float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                              piece_now=1000 * float(np.linalg.norm(hands[f] - middle[f])), piece_then=1000 * float(np.linalg.norm(path[-1] - middle[f]))))
    found.append(dict(attempt=r['attempt'], start=r['start'], command=r['command'], success=bool(r['success']), pieces=r['pieces'], failure=r['outcome'].get('failure'), furthest=r['outcome'].get('furthest'), progress=r['outcome']['progress'], limit_s=r['outcome']['late_start']['remaining_s'], need_mm=1000 * need, half_mm=(500 * np.ptp(hull, axis=0)).round(1).tolist(),
                      t=times[pick].round(2).tolist(), off=(1000 * np.linalg.norm(middle[pick, :2] - goal, axis=1)).round(1).tolist(), along=(1000 * (middle[pick, :2] - middle[0, :2]) @ along).round(1).tolist(), aside=(1000 * (middle[pick, :2] - middle[0, :2]) @ side).round(1).tolist(), lift=(1000 * (middle[pick, 2] - middle[0, 2])).round(1).tolist(),
                      tip=np.degrees((turn[pick] * turn[0].inv()).magnitude()).round(0).tolist(), away=(1000 * np.linalg.norm(hands - middle, axis=1)[pick]).round(0).tolist(), high=(1000 * (hands[pick, 2] + .003)).round(0).tolist(), behind=(1000 * (hands[pick, :2] - middle[pick, :2]) @ along).round(0).tolist(),
                      speed=[round(1000 * float(np.median(speed[max(0, i - 3):i + 4])), 0) for i in pick], jaw=np.degrees(joints[pick, 5]).round(0).tolist(),
                      own=[round(sum(c[2] for c in touch[i] if c[1] == r['target']), 1) if any(c[1] == r['target'] for c in touch[i]) else -1 for i in pick], table=[round(sum(c[2] for c in touch[i] if c[1] == -1), 1) for i in pick], other=[round(sum(c[2] for c in touch[i] if c[1] not in (-1, r['target'])), 1) for i in pick], plans=plans))
(W / f'{name}-courses.json').write_text(json.dumps(found))
off = [abs(c['off'][-1] - c['progress']['final_goal_error_mm']) for c in found if 'final_goal_error_mm' in c['progress'] and c['command'] == 'push']
print(name, len(found), 'courses | my last distance against the measured one, mm, median / worst', np.median(off).round(2), max(off))
