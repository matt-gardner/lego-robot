"""How much of the way is done after half a second, for hands that stand. usage: early_progress.py DATA SET ...

By kind of answer and by how far the hand is from where the jaws begin to close. The way is measured along the path the hand takes, turn
included as in so101.grasp_continuation (0.9 mm a degree). Only answers that move at least 2 mm or 2 degrees are counted.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion
from so101 import grasp_continuation as continuation

data = Path(sys.argv[1])
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
site, rows = compare_motion.ROBOT.site, defaultdict(list)
for root in map(Path, sys.argv[2:]):
    for path in root.glob('trajectories/*/traj_*/trajectory.json'):
        correction = json.loads(path.read_text())['correction']
        tick = correction['decision_tick']
        with np.load(path.parent / 'motion.npz') as file:
            q, phase = file['tick_joint_positions_rad'], file['tick_phase']
        here = site(q[tick])
        if np.linalg.norm(here[:3] - site(q[max(0, tick - 25)])[:3]) / .05 >= .02 or correction['kind'] == 'carry on':
            continue
        close = np.flatnonzero(phase[tick:] == 'close')
        if not len(close):
            continue
        sites = np.array([site(q[t]) for t in range(tick, tick + int(close[0]) + 1, 10)])
        steps = np.linalg.norm(np.diff(sites[:, :3], axis=0), axis=1) + continuation.LEVER * np.array([continuation.turn_between(a, b) for a, b in zip(sites[:, 3:], sites[1:, 3:])])
        way = np.r_[0., np.cumsum(steps)]
        if way[-1] < .002:
            continue
        far = np.linalg.norm(sites[-1, :3] - here[:3]) * 1e3
        done = [float(np.interp(at, np.arange(len(way)) * .02, way)) for at in (.25, .5, 1.)]
        rows[correction['kind'], next(name for limit, name in ((10, '  0-10'), (20, ' 10-20'), (40, ' 20-40'), (80, ' 40-80'), (9e9, ' 80- ')) if far < limit)].append((*(100 * d / way[-1] for d in done), done[1] * 1e3, close[0] * .002, way[-1] * 1e3))
print('kind          mm from the grasp     n   way done after .25 / .5 / 1.0 s   under 10% after .5 s   mm after .5 s   closes after s   whole way mm')
for key in sorted(rows):
    v = np.array(rows[key])
    print(f"{key[0]:13s} {key[1]:12s} {len(v):8d}   {np.median(v[:, 0]):5.0f}% {np.median(v[:, 1]):5.0f}% {np.median(v[:, 2]):5.0f}%   {100 * (v[:, 1] < 10).mean():14.0f}%   {np.median(v[:, 3]):14.1f}   {np.median(v[:, 4]):12.2f}   {np.median(v[:, 5]):10.0f}")
