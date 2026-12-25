"""Where a policy's hand stands near the told piece without closing. usage: stops.py DATA ATTEMPTS OUT.json

For each grasp attempt every spell of at least 0.5 s in which the hand moves under 20 mm/s, the jaws are not told to close,
and the hand is within 60 mm of the grasp that the start's recording used. Measured at the spell's middle, against that
grasp, in the piece's own surroundings: sideways towards and across the arm, height, turn, jaw, how far the order is ahead
and in which direction. Nothing is simulated; the pieces are taken as they lay at the start.
"""
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion
from planner_takeover import read_attempts
from so101 import arm_planner as planner
from so101 import grasp_continuation as continuation

data, folder, out = map(Path, sys.argv[1:4])
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
site, rows, attempts = compare_motion.ROBOT.site, [], read_attempts(folder)
near = 0
for attempt in attempts:
    recording = data / 'trajectories' / attempt['recording']
    doc = json.loads((recording / 'trajectory.json').read_text())
    with np.load(recording / 'motion.npz') as file:
        phase, q0 = file['tick_phase'], file['tick_joint_positions_rad']
    grasp = site(q0[int(np.flatnonzero(phase == 'close')[0])])
    with np.load(attempt['motion'], allow_pickle=False) as file:
        q, told = file['tick_joint_positions_rad'], file['requested_joint_targets_rad']
    with np.load(attempt['plans'], allow_pickle=False) as file:
        first = round(float(file['time_s'][0]) / .002)
    ticks = np.arange(first + 25, len(told), 25)
    if not len(ticks):
        continue
    sites = np.array([site(q[t]) for t in ticks])
    before = np.array([site(q[t - 25])[:3] for t in ticks])
    speed = np.linalg.norm(sites[:, :3] - before, axis=1) / .05
    still = (speed < .02) & (told[ticks, 5] > continuation.SHUT) & (np.linalg.norm(sites[:, :3] - grasp[:3], axis=1) < .06)
    near += bool(still.any())
    k = 0
    while k < len(ticks):
        if not still[k]:
            k += 1
            continue
        end = k
        while end + 1 < len(ticks) and still[end + 1]:
            end += 1
        if end - k + 1 >= 10:
            m = (k + end) // 2
            hand, order = sites[m], site(told[ticks[m]])
            outward = np.r_[grasp[:2] / np.linalg.norm(grasp[:2]), 0.]
            across = np.array([-outward[1], outward[0], 0.])
            split = lambda v: [float(v @ axis * 1e3) for axis in (outward, across, np.array([0., 0., 1.]))]
            rows.append(dict(name=attempt['name'], pile=doc['pile_id'], success=attempt.get('success'), seconds=(end - k + 1) * .05, starts_s=float((ticks[k] - first) * .002), off_mm=split(hand[:3] - grasp[:3]),
                             turn_deg=float(np.degrees(continuation.turn_between(hand[3:], grasp[3:]))), jaw_deg=float(np.degrees(q[ticks[m], 5])), jaw_recorded_deg=float(np.degrees(q0[int(np.flatnonzero(phase == 'close')[0]), 5])),
                             ahead_mm=split(order[:3] - hand[:3]), drift_mm=float(np.linalg.norm(sites[end, :3] - sites[k, :3]) * 1e3)))
        k = end + 1
out.write_text(json.dumps(rows))
print(len(attempts), 'grasp attempts,', near, 'stand near the grasp at some time,', len(rows), 'spells of 0.5 s or more in', len({r['name'] for r in rows}))
if rows:
    show = lambda name, values: print(f'{name:34s}', np.percentile(values, [5, 25, 50, 75, 95]).round(1).tolist())
    off, ahead = np.array([r['off_mm'] for r in rows]), np.array([r['ahead_mm'] for r in rows])
    show('seconds', [r['seconds'] for r in rows])
    show('sideways from the grasp mm', np.linalg.norm(off[:, :2], axis=1))
    for i, name in enumerate(('outward', 'across', 'above')):
        show(f'   {name}', off[:, i])
    show('turn deg', [r['turn_deg'] for r in rows])
    show('jaw deg', [r['jaw_deg'] for r in rows])
    show('jaw against the recording deg', [r['jaw_deg'] - r['jaw_recorded_deg'] for r in rows])
    show('order ahead mm', np.linalg.norm(ahead, axis=1))
    for i, name in enumerate(('outward', 'across', 'up')):
        show(f'   {name}', ahead[:, i])
    print('order more than 10 mm ahead:', round(float(np.mean(np.linalg.norm(ahead, axis=1) > 10)), 2), '; of these mostly downward:', round(float(np.mean([a[2] < -.7 * np.linalg.norm(a) for a in ahead if np.linalg.norm(a) > 10] or [0])), 2))
    show('drift during the spell mm', [r['drift_mm'] for r in rows])
