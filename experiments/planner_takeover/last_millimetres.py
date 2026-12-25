"""How the correction sets cover the last millimetres before a grasp. usage: last_millimetres.py SET [SET ...]

For each correction: how far the hand is, at the decision, from where this correction closes its jaws, and how much of that
distance and how many millimetres it covers in the 0.5 s that a policy carries out before it plans again.
"""
import json
import math
from pathlib import Path
import sys

from planner_takeover import EVERY  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder

DATA, ROOT = Path('/mnt/dockyard/lego-robot-data/data'), Path('/mnt/data/lego-planner-takeover/corrections')
LIMITS = 0, 3, 8, 15, 40, 80

demo_recorder.engine(wheels=DATA / 'engine')
arm = planner.Arm(str(DATA / 'robot' / ROBOT))
for name in sys.argv[1:]:
    rows = []
    for path in sorted((ROOT / name / 'trajectories').glob('*/*/trajectory.json')):
        tick = json.loads(path.read_text())['correction']['decision_tick']
        with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
            joints, phases, times = file['joint_positions_rad'], file['phase'], file['time_s']
        start = int(np.searchsorted(times, tick * demo_recorder.DT - 1e-6))
        closing = np.flatnonzero(phases[start:] == 'close')
        if len(closing):
            end = start + int(closing[0])
            now, there, soon = (arm.site(joints[i])[:3] for i in (start, end, min(end, start + EVERY)))
            whole = np.linalg.norm(there - now) * 1e3
            rows.append((whole, whole - np.linalg.norm(there - soon) * 1e3, (end - start) / 30))
    rows = np.array(rows)
    print(f'{name}: {len(rows)}')
    for a, b in zip(LIMITS, LIMITS[1:]):
        some = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
        if len(some):
            print(f'   {a}-{b} mm to go: {len(some)}; nearer after 0.5 s, middle {np.median(some[:, 1]):.1f} mm = {np.median(some[:, 1] / np.maximum(some[:, 0], .1)):.0%}; closes after {np.median(some[:, 2]):.1f} s')
