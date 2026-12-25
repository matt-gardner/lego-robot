"""Hands that stand at the decision: how many hardly do anything in the first 0.5 s? usage: standstill.py DATA TRAJECTORIES ...

Standing: under 20 mm/s. Hardly anything: the hand moves under 2 mm and the jaw under 2 degrees. Distance to where closing begins.
"""
import json
from pathlib import Path
import sys

import numpy as np

import compare_motion

data = Path(sys.argv[1])
compare_motion.begin(str(data / 'robot' / compare_motion.ROBOT_FILE))
site = compare_motion.ROBOT.site
for root in sys.argv[2:]:
    rows = []
    for path in sorted(Path(root).glob('*/traj_*/trajectory.json')):
        correction = json.loads(path.read_text())['correction']
        with np.load(path.parent / 'motion.npz') as file:
            q, phase = file['tick_joint_positions_rad'], file['tick_phase']
        tick = correction['decision_tick']
        here, before, later = (site(q[t])[:3] for t in (tick, max(0, tick - 25), tick + 250))
        if np.linalg.norm(here - before) / .05 >= .02:
            continue
        closing = np.flatnonzero(np.isin(phase[tick:], ('close', 'lift')))  # A hand that is told to close already may lift at once.
        close = tick + int(closing[0])
        rows.append((np.linalg.norm(here - site(q[close])[:3]) * 1e3, np.linalg.norm(later - here) * 1e3, abs(np.degrees(q[tick + 250, 5] - q[tick, 5])), correction['kind']))
    print(Path(root).parent.name)
    for name, low, high in (('within 20 mm', 0, 20), ('further away', 20, 1e9)):
        some = [r for r in rows if low <= r[0] < high]
        if some:
            idle = [r for r in some if r[1] < 2 and r[2] < 2]
            print(f'   {name}: {len(some)} standing, hardly anything {len(idle)} ({len(idle) / len(some):.0%}) {sorted(r[3] for r in idle)[:8]}, median hand {np.median([r[1] for r in some]):.1f} mm, jaw {np.median([r[2] for r in some]):.1f} deg')
