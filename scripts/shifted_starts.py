"""Starts with the hand in a realistic wrong place, for measuring planner_takeover.py on many piles without a policy.

usage: shifted_starts.py DATA OUT.json [--piles 200] [--seed 1]

Draws one successful grasp recording from each of ``--piles`` training piles. Each gives one start for every shift in
SHIFTS_MM, in a random horizontal direction, at a random moment of the last seconds before the jaws close. DATA is only read.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.grasp_continuation import move_hand
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

SHIFTS_MM = (0, 5, 10, 20)
MOMENTS_S = (-2.25, -1.5, -.75)  # Before the jaws begin to close: still above the piece, halfway down, nearly there.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(args.seed)
    names, hashes = reserved_piles(args.data)
    folders = sorted(path for path in (args.data / 'trajectories').glob('pile_*') if path.name not in names)
    starts, piles = [], 0
    for i in rng.permutation(len(folders)):
        docs = [(path.parent, json.loads(path.read_bytes())) for path in sorted(folders[i].glob('traj_*/trajectory.json'))]
        docs = [path for path, doc in docs if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion']
                and doc['robot_sha256'] == arm.robot.sha256 and doc['pile_sha256'] not in hashes]
        if not docs:
            continue
        path, moment = docs[rng.integers(len(docs))], float(rng.choice(MOMENTS_S))
        recording = load_trajectory(path)
        try:
            tick = start_tick(recording, 'close', moment)
        except ValueError:
            continue
        joints = recording['requested_joint_targets_rad'][tick - 1]
        for shift in SHIFTS_MM:
            angle = rng.uniform(0, 2 * math.pi)
            moved = move_hand(arm, joints, np.array([math.cos(angle), math.sin(angle), 0.]) * shift / 1e3)
            if moved is None:
                continue
            offset = [*(moved - joints[:5]).tolist(), 0.] if shift else [0.] * 6
            starts.append(dict(name=f'{folders[i].name}-{shift}mm', recording=f'{path.parent.name}/{path.name}', shift_mm=shift, moment_s=moment,
                               late=dict(phase='close', offset_s=moment, occurrence=0, joint_offset=offset), motion=None))
        piles += 1
        if piles == args.piles:
            break
    args.out.write_text(json.dumps(starts))
    print(len(starts), 'starts from', piles, 'piles')


if __name__ == '__main__':
    sys.exit(main())
