"""rested_pick.py WORK STANDING HOME [--do]   Of a from-rest folder (all looked at): refuses answers that carry another piece along or start within 95 mm (standing ones), then keeps STANDING + HOME, at most 2 a pile, each pile once before any twice. The others go into audit/left-out.txt with --do."""
import collections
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
D, work = B / 'data', B / 'other-commands' / sys.argv[1]
wanted = dict(standing=int(sys.argv[2]), home=int(sys.argv[3]))
left = work / 'audit/left-out.txt'
already = set(left.read_text().split())
print('left out already:', len(already))
found, bad = [], []
for path in sorted((work / 'trajectories').glob('*/traj_*')):
    name = f'{path.parent.name}/{path.name}'
    if name in already or path.name in already:
        continue
    t = load_trajectory(path, piles=D / 'piles', robots=D / 'robot')
    i, tick = t.command['target_index'], (t.doc.get('correction') or {}).get('decision_tick') or 0
    k = min(int(np.searchsorted(t.observation_ticks, tick)), len(t['time_s']) - 1)
    q, poses = t['joint_positions_rad'][k].astype(float), t['body_poses_xyz_wxyz'][k:].astype(float)
    hand = np.asarray(arm.world.arm_fk(list(map(float, q)))[4], float)
    far = np.linalg.norm(planner.box_centre(planner.Scene(t.pile.part_bytes, poses[0], t.static_boxes).clouds[i]) - np.asarray(arm.camera.centre(hand), float)) * 1e3
    moved = np.linalg.norm(poses[-1, :, :3] - poses[0, :, :3], axis=1) * 1e3
    moved[i] = 0
    kind = 'home' if np.abs(q[:5] - np.asarray(arm.home)[:5]).max() < .05 else 'standing'
    why = 'another piece moved over 30 mm' if moved.max() > 30 else 'camera within 95 mm' if far < 95 else None
    (bad if why else found).append((name, kind, round(far), why, round(moved.max())))
print('not wanted:', *bad, sep='\n  ')
print('good:', collections.Counter(row[1] for row in found), 'on', len({row[0].split('/')[0] for row in found}), 'piles')
often, kept = collections.Counter(), []
for kind, number in wanted.items():
    rows = [row for row in found if row[1] == kind]
    for _ in range(number):
        rows = [row for row in rows if often[row[0].split('/')[0]] < 2]
        if not rows:
            break
        row = min(rows, key=lambda row: often[row[0].split('/')[0]])
        rows.remove(row)
        kept.append(row)
        often[row[0].split('/')[0]] += 1
print('kept:', collections.Counter(row[1] for row in kept), 'on', len(often), 'piles; camera mm standing', np.percentile([row[2] for row in kept if row[1] == 'standing'], [0, 50, 100]), 'home', np.percentile([row[2] for row in kept if row[1] == 'home'], [0, 50, 100]))
if '--do' in sys.argv:
    out = [row[0] for row in [*bad, *found] if row not in kept]
    with left.open('a') as file:
        file.writelines(name.split('/')[1] + '\n' for name in out)
    print(len(out), 'put into', left)
