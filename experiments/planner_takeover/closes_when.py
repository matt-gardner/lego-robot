"""How soon an answer closes the jaws when the hand is at its grasp already. usage: closes_when.py DATA SETS NAME ... [--near-mm 20] [--near-deg 10]

For each recording: how far the hand is, at the decision, from where the jaws begin to close, by place and by turn, and how many seconds until then. By set: how many begin near,
and when those close. "Turned" counts scenes and answers that need (nearly) no turn.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from turned_near_piece import between, closing_way

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('sets', type=Path)
parser.add_argument('names', nargs='+')
parser.add_argument('--near-mm', type=float, default=20)
parser.add_argument('--near-deg', type=float, default=10)
args = parser.parse_args()
demo_recorder.engine(wheels=args.data / 'engine')
arm, every = planner.Arm(str(args.data / 'robot' / ROBOT)), []


def tell(name, rows):
    rows = np.array([row[:3] for row in rows])
    near = rows[(rows[:, 0] < args.near_mm) & (rows[:, 1] < args.near_deg)]
    print(f'{name[:46]:46} {len(rows):6} {len(near):6}', *((f'{np.median(near[:, 2]):6.2f} {np.mean(near[:, 2] <= .5):6.0%} {np.mean(near[:, 2] <= 1):6.0%}',) if len(near) else ('     -',)), f'  all: middle {np.median(rows[:, 2]):.2f} s, within 0.5 s {np.mean(rows[:, 2] <= .5):.0%}', flush=True)


print(f"{'set':46} answers  near  closes  <=0.5s  <=1s")
for name in args.names:
    rows = []
    for path in sorted((args.sets / name / 'trajectories').glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
            time, phases, joints = file['time_s'], file['phase'], file['joint_positions_rad']
        first = int(np.searchsorted(np.rint(time / .002), doc['correction']['decision_tick']))
        closes = np.flatnonzero(np.isin(phases[first:], ('close', 'lift', 'hold')))
        if not len(closes):
            continue
        here, there = arm.site(joints[first]), arm.site(joints[first + int(closes[0])])
        turn = math.degrees(between(closing_way(planner.rotation(here[3:])), closing_way(planner.rotation(there[3:]))))
        rows.append((float(np.linalg.norm(here[:3] - there[:3]) * 1e3), turn, float(time[first + int(closes[0])] - time[first]), (doc['correction'].get('turned') or {}).get('id')))
    tell(name, rows)
    every += rows
    scenes = defaultdict(list)
    for row in rows:
        if row[3]:
            scenes[row[3]].append(row[1])
    if scenes:
        still = [own for own in scenes.values() if min(own) < args.near_deg]
        print(f'     turned: {len(still)} of {len(scenes)} scenes have a lie that needs under {args.near_deg:.0f} degrees, {sum(max(own) > 15 for own in still)} of them beside one that needs over 15; answers under {args.near_deg:.0f}: {sum(turn < args.near_deg for own in scenes.values() for turn in own)} of {sum(map(len, scenes.values()))}')
tell('together', every)
