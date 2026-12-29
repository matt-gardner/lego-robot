"""Of a list of rest_pick.py keep the tries whose hand still has to turn. usage: rest_turns.py DATA ROUND_FOLDER RECORDINGS_FOLDER [--least 10]

The turn that is left 2 to 4 s before the first closing (or before the hand came to where it stood last), against the hand at the closing of the recording that the try started from: how far the way in which the jaws close, seen from
above, is from the recording's, 0 to 90 degrees. Rewrites ROUND_FOLDER/only.txt: tries with --least degrees or more keep all their moments, the others only their first rank, and only if they never close (they may stand ready). The old list is kept as only-all.txt.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import new_starts
import own_attempts
from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turn_data import closing_way

parser = argparse.ArgumentParser()
parser.add_argument('data', type=Path)
parser.add_argument('round', type=Path)
parser.add_argument('recordings', type=Path)
parser.add_argument('--least', type=float, default=10.)
args = parser.parse_args()
arm, turns, never = new_starts.begin(args.data), {}, set()
rows = [line.split() for line in (args.round / 'only.txt').read_text().splitlines()]
lines = {line['attempt']: line for line in map(json.loads, (args.round / 'attempts/attempts.jsonl').read_text().rpartition('\n')[0].splitlines())}
way = lambda joints: closing_way(planner.rotation(arm.site(joints)[3:]))
for name in dict.fromkeys(attempt for attempt, _ in rows):
    line = lines[name]
    recording = load_trajectory(args.recordings / 'trajectories' / line['trajectory'], piles=args.data / 'piles', robots=args.data / 'robot')
    phases = recording['tick_phase']
    if not (phases == 'close').any():
        continue
    right = way(recording['tick_joint_positions_rad'][int(np.flatnonzero(phases == 'close')[0])].astype(float))
    motion, taken = own_attempts.files(args.round / 'attempts', name)
    told, joints, first = motion['requested_joint_targets_rad'].astype(float), motion['tick_joint_positions_rad'].astype(float), line['outcome']['late_start']['tick']
    shut = told[:, 5] < grasping.SHUT
    closes = next((t for t in range(first + 1, len(told)) if shut[t] and not shut[t - 1]), None)
    if closes is None:
        never.add(name)
        closes, here = len(told) - 1, arm.site(joints[-1])[:3]
        while closes - 25 > first and np.linalg.norm(arm.site(joints[closes - 25])[:3] - here) < .005:
            closes -= 25
    left = [abs((math.degrees(way(joints[tick]) - right) + 90) % 180 - 90) for tick, _ in taken if 2 <= (closes - tick) * DT <= 4 and tick >= first]
    turns[name] = float(np.median(left)) if left else 0.
kept = [(attempt, rank) for attempt, rank in rows if turns.get(attempt, 0.) >= args.least or attempt in never and rank == '1']
if not (args.round / 'only-all.txt').exists():
    (args.round / 'only-all.txt').write_text((args.round / 'only.txt').read_text())
(args.round / 'only.txt').write_text(''.join(f'{attempt} {rank}\n' for attempt, rank in kept))
(args.round / 'turns.json').write_text(json.dumps(turns, indent=1))
print(len(turns), 'tries, turn left', np.percentile(list(turns.values()), [25, 50, 75]).round(1), ';', sum(turn >= args.least for turn in turns.values()), 'with', args.least, 'degrees or more; never close', len(never), ';', len(rows), 'moments ->', len(kept))
