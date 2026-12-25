"""Does a hand in the middle of a recording's own way down simply go on? usage: mid_descent.py DATA OUT starts|check

starts: 48 ordinary training grasps, one a pile, stopped 0.45, 0.6 or 0.75 s after the way down began, as starts for other_targets.py.
check:  how far the hand rises from there, where it closes and when, against the recording.
"""
import json
from pathlib import Path
import random
import sys

import numpy as np

import compare_motion
from other_targets import reserved_piles

data, out, task = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if task == 'starts':
    names, _ = reserved_piles(data)
    random.seed(11)
    piles = [p for p in sorted((data / 'trajectories').iterdir()) if p.name not in names]
    random.shuffle(piles)
    starts = []
    for pile in piles:
        for folder in sorted(pile.glob('traj_*')):
            doc = json.loads((folder / 'trajectory.json').read_text())
            if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc.get('sft_exclusion') and doc['source'] == 'scripts/collect_trajectories.py':
                offset = (.45, .6, .75)[len(starts) % 3]
                starts.append(dict(name=f'{pile.name}-down{len(starts) % 3}', recording=f'{pile.name}/{folder.name}', moment='descending', decision=1, motion=None, late=dict(phase='descend', offset_s=offset, occurrence=0)))
                break
        if len(starts) == 48:
            break
    out.write_text(json.dumps(starts))
    print(len(starts), 'starts')
else:
    compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
    site, rows = compare_motion.ROBOT.site, []
    for path in sorted((out / 'all/trajectories').glob('*/traj_*')):
        doc = json.loads((path / 'trajectory.json').read_text())
        tick = doc['correction']['decision_tick']
        with np.load(path / 'motion.npz') as file:
            q, phase = file['tick_joint_positions_rad'], file['tick_phase']
        with np.load(data / 'trajectories' / doc['correction']['recording'] / 'motion.npz') as file:
            q0, phase0 = file['tick_joint_positions_rad'], file['tick_phase']
        close, close0 = (int(np.flatnonzero(p == 'close')[0]) for p in (phase, phase0))
        way, end, end0 = np.array([site(x) for x in q[tick:close:5]]), site(q[close]), site(q0[close0])
        turned = np.degrees(2 * np.arccos(min(1., abs(end[3:] @ end0[3:]))))
        rows.append((doc['pile_id'], doc['correction']['kind'], (way[0, 2] - end0[2]) * 1e3, np.linalg.norm(way[0, :2] - end0[:2]) * 1e3, (way[:, 2].max() - way[0, 2]) * 1e3, np.linalg.norm(way[0, :2] - end[:2]) * 1e3, np.linalg.norm(end[:3] - end0[:3]) * 1e3, turned, (close - close0) * .002))
    print('pile, kind, mm above the recorded grasp, mm beside it, RISE mm, moves sideways mm, grasp differs mm, deg, closes later s')
    for row in sorted(rows, key=lambda r: -r[4]):
        print(row[0], row[1], *(f'{v:.1f}' for v in row[2:]))
