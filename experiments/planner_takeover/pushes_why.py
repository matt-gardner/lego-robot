"""Two questions about a policy's pushes. usage: pushes_why.py DATA COURSE.json   (from pushes_course.py)

From rest: at the closest look, on which side of the piece is the hand, seen from the arm's base and seen from the goal?
Pushes that move the piece over 5 mm: what does the hand do in the second after the piece moved for the last time?
"""
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

from pushes_course import ROBOT, Scene, demo_recorder, load_trajectory, planner

DATA, ROOT = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover')
doc = json.loads(Path(sys.argv[2]).read_text())
limits, rows = doc['limits'], doc['rows']
demo_recorder.engine(wheels=DATA / 'engine')
arm = planner.Arm(str(DATA / 'robot' / ROBOT))
sides, stops = [], []
for row in rows:
    attempt = next(a for a in map(json.loads, (ROOT / row['folder'] / 'attempts.jsonl').read_text().splitlines()) if a['attempt'] == row['attempt'])
    recording = load_trajectory(DATA / 'trajectories' / attempt['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
    scene = Scene(arm, recording)
    with np.load(ROOT / row['folder'] / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, times = file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, scene.target], file['time_s']
    first = int(np.searchsorted(times, attempt['outcome']['late_start']['time_s'] - 1e-6))
    looks = [scene.look(q, body) for q, body in zip(joints[first:], bodies[first:])]
    if row['kind'] == 'whole':
        k = min(range(len(looks)), key=lambda i: looks[i]['gap'] + max(0, looks[i]['height'] - limits['height']))
        level = looks[k]['hand'][:2] - looks[k]['centre']
        out = looks[k]['centre'] / np.linalg.norm(looks[k]['centre'])
        toward = scene.goal - looks[k]['centre']
        angle = lambda a, b: math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a @ b))
        sides.append((row['attempt'], round(float(np.linalg.norm(level) * 1e3)), round(angle(out, level)), round(angle(-toward, level)), round(looks[k]['height'], 1), row['in_place_s'] > 0))
    elif row['most_moved'] > 5 and not row['success']:
        centres = np.array([look['centre'] for look in looks]) * 1e3
        steps = np.linalg.norm(centres[3:] - centres[:-3], axis=1)
        last = int(np.flatnonzero(steps > .5)[-1]) + 3
        at, later = looks[min(last, len(looks) - 1)], looks[min(last + 30, len(looks) - 1)]
        travel = float(np.linalg.norm(later['hand'][:2] - at['hand'][:2]) * 1e3)
        rise = later['height'] - at['height']
        does = 'rises' if rise > 8 else 'leaves sideways' if travel > 10 else 'stands'
        stops.append(dict(attempt=row['attempt'], phase=row['phase'], left=round(at['left']), moved=row['along'], of=row['start_left'], angle=round(at['angle']), gap=round(at['gap'], 1), height=round(at['height'], 1), does=does, rise=round(rise), travel=round(travel), then_s=round((len(looks) - last) / 30, 1)))
print('FROM REST, closest look: attempt, hand to middle of piece mm, side seen from the base (0 beyond the piece, 180 nearer), degrees from the right side, height, ever in place')
for side in sides:
    print('  ', *side)
off = np.array([abs(side[3]) for side in sides])
print(f'  {len(sides)}: within {limits["angle"]:.0f} deg of the right side {(off <= limits["angle"]).sum()} (at random {limits["angle"] / 180 * len(sides):.1f}); over 90 deg {(off > 90).sum()} (at random {len(sides) / 2:.1f}); middle {np.median(off):.0f}')
base = np.array([side[2] for side in sides])
print('  seen from the base: beyond', (abs(base) < 45).sum(), ', nearer', (abs(base) > 135).sum(), ', left', ((base >= 45) & (base <= 135)).sum(), ', right', ((base <= -45) & (base >= -135)).sum(), '; middle distance from the middle of the piece', np.median([side[1] for side in sides]))
print('MOVED THE PIECE, began late, failed:')
for stop in stops:
    print('  ', ' '.join(f'{key}={value}' for key, value in stop.items()))
print('  ', len(stops), 'of', sum(row['kind'] != 'whole' for row in rows), 'late;', Counter(stop['does'] for stop in stops), '; share of the way done, middle', round(float(np.median([stop['moved'] / stop['of'] for stop in stops])), 2), '; went past the goal', sum(stop['moved'] > stop['of'] + 8 for stop in stops))
