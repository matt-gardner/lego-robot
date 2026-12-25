"""How soon the answers of published correction sets turn the hand. usage: turn_onset.py DATA SETS NAME ... [--each N]

For each recording: the turn (closing way seen from above) from the decision to the first closing, and the share of it done after 0.5 and 1 s.
"""
import argparse
import json
import math
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from turned_near_piece import closing_way

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('sets', type=Path)
parser.add_argument('names', nargs='+')
parser.add_argument('--each', type=int, default=400)
args = parser.parse_args()
demo_recorder.engine(wheels=args.data / 'engine')
arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(1)
signed = lambda a, b: (b - a + math.pi / 2) % math.pi - math.pi / 2
everything = []
for name in args.names:
    folders, found = sorted((args.sets / name / 'trajectories').glob('*/*/trajectory.json')), []
    for k in rng.permutation(len(folders))[:args.each]:
        doc = json.loads(folders[k].read_text())
        with np.load(folders[k].with_name('motion.npz'), allow_pickle=False) as file:
            time, phases, joints = file['time_s'], file['phase'], file['joint_positions_rad']
        first = int(np.searchsorted(np.rint(time / .002), doc['correction']['decision_tick']))
        closes = np.flatnonzero(phases[first:] == 'close')
        if not len(closes):
            continue
        seen = joints[first:first + int(closes[0]) + 1]
        sites = [arm.site(q) for q in seen]
        ways = [closing_way(planner.rotation(site[3:])) for site in sites]
        course = np.degrees(np.cumsum([0., *(signed(a, b) for a, b in zip(ways, ways[1:]))]))
        before = arm.site(joints[max(0, first - 2)])[:3]
        found.append((course[-1], course[min(15, len(course) - 1)], course[min(30, len(course) - 1)], np.linalg.norm(sites[0][:3] - before) * 15e3, np.linalg.norm(sites[-1][:3] - sites[0][:3]) * 1e3))
    rows = np.array(found)
    everything.append(rows)
    for words, some in (('all', rows), ('standing', rows[rows[:, 3] < 20]), ('moving', rows[rows[:, 3] >= 20]), ('within 80 mm', rows[rows[:, 4] < 80])):
        turning = some[np.abs(some[:, 0]) > 15]
        if len(turning) > 9:
            half, one = turning[:, 1] / turning[:, 0], turning[:, 2] / turning[:, 0]
            print(f'{name[:42]:42} {words:12} {len(turning):4} of {len(some):4} turn over 15 deg; share after 0.5 s', np.percentile(half, [25, 50, 75]).round(2).tolist(), f'; after 1 s {np.median(one):.2f}; first the wrong way {np.mean(half < -.05):.0%}', flush=True)
