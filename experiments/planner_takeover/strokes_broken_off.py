"""Where the hand is when a policy's stroke breaks off. usage: strokes_broken_off.py DATA COURSE.json   (from pushes_course.py)

Late pushes that failed after moving the piece over 5 mm, at the frame at which the piece moved for the last time and 0.5 s
before. ``past`` is along the way from the piece to the goal, from the middle of the piece's box to the point between the
fingertips, positive toward the goal; ``aside`` across that way; ``over`` the hand's height above the piece's top.
"""
import json
from pathlib import Path
import sys

import numpy as np

from pushes_course import ROBOT, Scene, demo_recorder, load_trajectory, planner

DATA, ROOT = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover')
demo_recorder.engine(wheels=DATA / 'engine')
arm, rows = planner.Arm(str(DATA / 'robot' / ROBOT)), []
for row in json.loads(Path(sys.argv[2]).read_text())['rows']:
    if row['kind'] == 'whole' or row['success'] or row['most_moved'] <= 5:
        continue
    attempt = next(a for a in map(json.loads, (ROOT / row['folder'] / 'attempts.jsonl').read_text().splitlines()) if a['attempt'] == row['attempt'])
    recording = load_trajectory(DATA / 'trajectories' / attempt['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
    scene = Scene(arm, recording)
    with np.load(ROOT / row['folder'] / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, times = file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, scene.target], file['time_s']
    first = int(np.searchsorted(times, attempt['outcome']['late_start']['time_s'] - 1e-6))
    looks = [scene.look(q, body) for q, body in zip(joints[first:], bodies[first:])]
    centres = np.array([look['centre'] for look in looks]) * 1e3
    last = min(len(looks) - 1, int(np.flatnonzero(np.linalg.norm(centres[3:] - centres[:-3], axis=1) > .5)[-1]) + 3)
    out = dict(attempt=row['attempt'])
    for name, i in (('end', last), ('before', max(0, last - 15))):
        look, pose = looks[i], bodies[first + i].astype(float)
        way = (scene.goal - look['centre']) / np.linalg.norm(scene.goal - look['centre'])
        from_middle = (look['hand'][:2] - look['centre']) * 1e3
        points = scene.cloud @ planner.rotation(pose[3:]).T + pose[:3]
        out[name] = dict(past=float(from_middle @ way), aside=float(abs(from_middle @ [-way[1], way[0]])), height=look['height'], over=look['height'] - float(points[:, 2].max() - planner.TABLE_Z) * 1e3, long=float(np.ptp(points[:, :2] @ way) * 1e3), left=look['left'])
    rows.append(out)
past = [row for row in rows if row['end']['past'] > 0]
for words, some in ((f'{len(past)} with the fingertips past the middle', past), (f'{len(rows) - len(past)} others', [row for row in rows if row['end']['past'] <= 0])):
    print(words)
    for name in ('end', 'before'):
        print('  ', 'at the last move' if name == 'end' else '0.5 s before', {key: np.percentile([row[name][key] for row in some], [10, 50, 90]).round(1).tolist() for key in some[0][name]})
for row in rows:
    print('  ', row['attempt'], {key: round(value, 1) for key, value in row['end'].items()})
