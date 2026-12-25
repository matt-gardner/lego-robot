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
LOW_MOMENT_S, LOW_BESIDE_MM, LOW_OVER_MM = -.5, (10., 60.), (3., 20.)  # With the hand down at the grasp, moved beside it and somewhat up.
HOVER_FROM_S, HOVER_BESIDE_MM, HOVER_OVER_MM = -1.6, (20., 60.), (5., 18.)  # As a policy hovers: typically 34 mm beside and 11 mm above.
WAY_MOMENTS_S = -3., -1.  # From well above the pile to halfway down.


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--low', type=int, default=0, metavar='N', help='instead, N starts a pile with the hand low and LOW_BESIDE_MM beside the grasp, as a policy that stopped at the wrong place')
    parser.add_argument('--mixed', action='store_true', help='instead, for other_targets.py, three starts a pile: arm at rest, somewhere on the way down, and low beside the grasp')
    parser.add_argument('--any-command', action='store_true', help='instead, for other_targets.py, up to three moments of an approach a pile, from recordings of view, place and push')
    parser.add_argument('--hovering', action='store_true', help='with --low: 20 to 60 mm beside and 5 to 18 mm above the grasp, as the policy hovers, and marked as made')
    parser.add_argument('--evaluation', action='store_true', help='from validation piles, for an evaluation; never to be trained on')
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(args.seed)
    names, hashes = reserved_piles(args.data)
    if args.evaluation:
        from other_targets import evaluation_piles  # It imports the planner's runner.
        names, hashes = {path.name for path in (args.data / 'trajectories').glob('pile_*')} - evaluation_piles(args.data), set()
    folders = sorted(path for path in (args.data / 'trajectories').glob('pile_*') if path.name not in names)
    starts, piles = [], 0
    beside, over = (HOVER_BESIDE_MM, HOVER_OVER_MM) if args.hovering else (LOW_BESIDE_MM, LOW_OVER_MM)
    if args.any_command:
        for folder in folders:
            docs = [(path.parent, json.loads(path.read_bytes())) for path in sorted(folder.glob('traj_*/trajectory.json'))]
            docs = [path for path, doc in docs if doc['command']['phrase'] != 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == arm.robot.sha256 and 'engine' in doc]
            if not docs or folder.name in names:
                continue
            path = docs[rng.integers(len(docs))]
            recording = load_trajectory(path)
            for number, (moment, late) in enumerate((('rest', dict(phase='approach', offset_s=0.)), ('on the way', dict(phase='approach', offset_s=float(rng.uniform(.6, 1.4)))), ('further on', dict(phase='approach', offset_s=float(rng.uniform(1.6, 2.4)))))):
                try:
                    start_tick(recording, **late)
                except ValueError:
                    continue
                starts.append(dict(name=f"{folder.name}-{recording.command['phrase']}{number}", recording=f'{path.parent.name}/{path.name}', moment=moment, decision=min(number, 1), motion=None, late=dict(late, occurrence=0)))
            piles += 1
        args.out.write_text(json.dumps(starts))
        return print(len(starts), 'starts from', piles, 'piles')
    for i in rng.permutation(len(folders)):
        docs = [(path.parent, json.loads(path.read_bytes())) for path in sorted(folders[i].glob('traj_*/trajectory.json'))]
        docs = [path for path, doc in docs if doc['command']['phrase'] in (('grasp', 'place') if args.evaluation and args.low else ('grasp',)) and doc['success'] and not doc['sft_exclusion']
                and doc['robot_sha256'] == arm.robot.sha256 and doc['pile_sha256'] not in hashes and 'engine' in doc]
        if not docs:
            continue
        path, moment = docs[rng.integers(len(docs))], LOW_MOMENT_S if args.low or args.mixed else float(rng.choice(MOMENTS_S))
        recording = load_trajectory(path)
        try:
            tick = start_tick(recording, 'close', moment)
            if args.mixed:
                way = float(rng.uniform(*WAY_MOMENTS_S))
                start_tick(recording, 'close', way)
                start_tick(recording, 'approach')
        except ValueError:
            continue
        if args.mixed:
            of = dict(recording=f'{path.parent.name}/{path.name}', motion=None)
            starts.append(dict(of, name=f'{folders[i].name}-rest', moment='rest', decision=0, late=dict(phase='approach', offset_s=0., occurrence=0)))
            starts.append(dict(of, name=f'{folders[i].name}-way', moment='on the way', decision=1, late=dict(phase='close', offset_s=way, occurrence=0)))
        joints = recording['requested_joint_targets_rad'][tick - 1]
        down = np.zeros(3)
        if args.hovering:  # Straight down beside the piece from above, rather than sideways out from around it.
            low, moment = arm.site(joints)[:3], HOVER_FROM_S
            try:
                joints = recording['requested_joint_targets_rad'][start_tick(recording, 'close', moment) - 1]
            except ValueError:
                continue
            down = low - arm.site(joints)[:3]
        for number, shift in enumerate(rng.uniform(*beside, args.low or 1).round(1).tolist() if args.low or args.mixed else SHIFTS_MM):
            angle, up = rng.uniform(0, 2 * math.pi), rng.uniform(*over) if args.low or args.mixed else 0.
            moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, up]) / 1e3 + down)
            if moved is None:
                continue
            offset = [*(moved - joints[:5]).tolist(), 0.] if shift else [0.] * 6
            starts.append(dict(name=f'{folders[i].name}-low{number}' if args.low or args.mixed else f'{folders[i].name}-{shift}mm', recording=f'{path.parent.name}/{path.name}',
                               shift_mm=shift, up_mm=up, angle=angle, moment_s=moment, moment='low beside', decision=2, **(dict(made='made hovering', hold_frames=15) if args.hovering else {}),
                               late=dict(phase='close', offset_s=moment, occurrence=0, joint_offset=offset), motion=None))
        piles += 1
        if piles == args.piles:
            break
    args.out.write_text(json.dumps(starts))
    print(len(starts), 'starts from', piles, 'piles')


if __name__ == '__main__':
    sys.exit(main())
