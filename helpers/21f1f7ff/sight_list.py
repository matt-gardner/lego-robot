"""List of the finished sets on one line of sight: work/sight-sets/sets.jsonl, one line an answer. usage: sight_list.py SEED...
depth_mm: along the optical axis of the wrist camera to the origin of the told piece's body at the decision; camera_mm: straight to the grasp the answer closes at. A set counts from 3 answers, one of them the hand that stands right."""
from collections import defaultdict
import json
import sys

import numpy as np

import loop_worker as W
import place_error
from so101 import arm_planner as planner

W.begin()
arm, root, sets = place_error.ARM, W.DATA / 'work/sight-sets', defaultdict(list)
out = root / 'sets.jsonl'
known = {row['trajectory']: row for row in W.lines(out)} if out.exists() else {}
for seed in sys.argv[1:]:
    for path in sorted((root / f'seed-{seed}/states').glob('*.json')):
        for row in json.loads(path.read_text())['rows']:
            if 'saved' in row and 'line' in row:
                sets[row['line']].append((seed, row))
lines, wrong = [], 0
for name, rows in sets.items():
    if len(rows) < 3 or not any(row['place'] == 'stands right' for _, row in rows):
        continue
    for seed, row in rows:
        folder = root / f'seed-{seed}/all/trajectories' / '/'.join(str(row['saved']).rstrip('/').split('/')[-2:])
        key = '/'.join(folder.parts[-2:])
        if key not in known:
            entry = json.loads((folder / 'trajectory.json').read_text())
            correction = entry['correction']
            with np.load(folder / 'motion.npz') as file:
                tick = correction['decision_tick']
                joints = file['tick_joint_positions_rad'][tick].astype(float)
                poses = file['body_poses_xyz_wxyz'][int(np.searchsorted(file['time_s'], tick * .002 - 1e-6))].astype(float)
            camera, hand, grasp = arm.site(joints, 'wrist_cam'), arm.site(joints), np.asarray(correction['tries'][-1].get('grasp', arm.site(joints))[:3], float)  # A hand that stands right closes where it is.
            depth = -((poses[row['piece'], :3] - camera[:3]) @ planner.rotation(camera[3:]))[2]
            wanted = row['wanted']
            known[key] = dict(trajectory=key, folder=str(folder), line=name, piece=row['piece'], place=row['place'], depth_mm=round(depth * 1e3, 1), camera_mm=round(float(np.linalg.norm(grasp - camera[:3])) * 1e3, 1), short_mm=round(float(np.linalg.norm(grasp - hand[:3])) * 1e3, 1),
                              wanted_short_mm=wanted['short_mm'], picture_step=wanted.get('picture_step'), across_mm=wanted.get('across_mm'), turned_deg=wanted['turned_deg'], lean_deg=wanted['lean_deg'], moving='comes down' in row['place'],
                              grasp=[round(float(x), 5) for x in correction['tries'][-1].get('grasp', hand)[:7]])
        known[key]['away_mm'] = row['off']['away_mm']  # From the robot's base to the told piece's middle, seen from above.
        lines.append(known[key])
def same(one, other):
    """Within 4 mm and 12 degrees: the answers of a set must close at one grasp."""
    one, other = np.array(one), np.array(other)
    return np.linalg.norm(one[:3] - other[:3]) <= .004 and np.degrees(2 * np.arccos(min(1., abs(one[3:] @ other[3:])))) <= 12


by_line, kept, strays = defaultdict(list), [], 0
for line in lines:
    by_line[line['line']].append(line)
for some in by_line.values():
    right = next(line for line in some if line['place'] == 'stands right')
    fit = [line for line in some if same(line['grasp'], right['grasp'])]
    strays += len(some) - len(fit)
    if len(fit) >= 3:
        kept += fit
print('answers that closed at another grasp than the rest of their set, left out:', strays, 'of', len(lines), '; sets', len(by_line), '->', len({line['line'] for line in kept}))
lines = kept
out.write_text(''.join(json.dumps(line) + '\n' for line in lines))
off = [abs(line['short_mm'] - line['wanted_short_mm']) for line in lines]
print(len({line['line'] for line in lines}), 'sets', len(lines), 'answers; short as wanted, mm off 50/90/max', np.percentile(off, [50, 90, 100]).round(1))
for key in ('depth_mm', 'camera_mm'):
    for name, some in (('right', [line for line in lines if line['place'] == 'stands right']), ('short', [line for line in lines if line['place'] != 'stands right'])):
        values = np.array([line[key] for line in some])
        print(key, name, len(some), '10/50/90', np.percentile(values, [10, 50, 90]).round(), 'at 90-130:', int(((values >= 90) & (values <= 130)).sum()))
