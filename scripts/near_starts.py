"""Starts with the hand near its piece, for other_targets.py: standing, standing with the order run ahead, or arriving slowly.

usage: near_starts.py DATA OUT.json [--piles 600] [--skip EARLIER.json ...] [--spread SPREAD.json] [--seed 1] [--evaluation]

One start a pile, from a successful grasp or place recording: from above the piece the hand goes down to a place 5 to 25 mm
beside the recorded grasp in any direction, 0 to 12 mm above it, turned up to 20 degrees, with the jaws about as open as
recorded or up to 6 degrees wider. Then

- half: the order goes on inward and down for 12 to 45 mm, as policies do whose hand is held up, and stays there;
- a quarter: the hand just stands;
- a quarter: it comes 8 to 15 mm nearer at 20 to 40 mm/s and is still moving at the decision.

The first two stand for 0.5 to 3 s. ``--spread`` replaces the even spread of places by those in a file: a list of dicts with
``off_mm`` (outward, across, above), ``turn_deg``, ``jaw_deg`` against the recording, from training piles only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.grasp_continuation import move_hand
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

FROM_S = -1.6  # Before the jaws begin to close: still above the piece, so that the hand comes down beside it.
BESIDE, ABOVE, TURN = (.005, .025), (0., .012), math.radians(20)
JAW = math.radians(-1), math.radians(6)
STILL_FRAMES, AHEAD, WIND_SPEED = (15, 90), (.012, .045), .06
ARRIVES, ARRIVAL_SPEED = (.008, .015), (.02, .04)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=int, default=600)
    parser.add_argument('--skip', type=Path, nargs='*', default=[])
    parser.add_argument('--spread', type=Path)
    parser.add_argument('--wound-up', type=float, default=.5, help='share of hands whose order has run ahead; a quarter always arrives, the rest stands')
    parser.add_argument('--suffix', default='', help='of the names, for a second start on the same piles')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--evaluation', action='store_true')
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(args.seed)
    names, hashes = reserved_piles(args.data)
    if args.evaluation:
        names, hashes = {path.name for path in (args.data / 'trajectories').glob('pile_*')} - evaluation_piles(args.data), set()
    used = {row['recording'].split('/')[0] for path in args.skip for row in json.loads(path.read_text())}
    spread = json.loads(args.spread.read_text()) if args.spread else None
    folders = sorted(path for path in (args.data / 'trajectories').glob('pile_*') if path.name not in names and path.name not in used)
    starts = []
    for i in rng.permutation(len(folders)):
        docs = [(path.parent, json.loads(path.read_bytes())) for path in sorted(folders[i].glob('traj_*/trajectory.json'))]
        docs = [path for path, doc in docs if doc['command']['phrase'] in ('grasp', 'place') and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == arm.robot.sha256
                and doc['pile_sha256'] not in hashes and 'engine' in doc]
        if not docs:
            continue
        path = docs[rng.integers(len(docs))]
        recording = load_trajectory(path)
        try:
            told = recording['requested_joint_targets_rad']
            grasp, high = (told[start_tick(recording, 'close', moment) - 1] for moment in (0., FROM_S))
        except ValueError:
            continue
        low = arm.site(grasp)[:3]
        outward = np.r_[low[:2] / np.linalg.norm(low[:2]), 0.]
        across = np.array([-outward[1], outward[0], 0.])
        if spread:
            like = spread[rng.integers(len(spread))]
            off = np.asarray(like['off_mm']) / 1e3
            place, turn, jaw = off[0] * outward + off[1] * across + [0., 0., off[2]], math.radians(like['turn_deg']) * rng.choice((-1, 1)), math.radians(like['jaw_deg'])
        else:
            angle, away = rng.uniform(0, 2 * math.pi), rng.uniform(*BESIDE)
            place, turn, jaw = away * (math.cos(angle) * outward + math.sin(angle) * across) + [0., 0., rng.uniform(*ABOVE)], rng.uniform(-TURN, TURN), rng.uniform(*JAW)
        how = rng.choice(('wound up', 'standing', 'arriving'), p=(args.wound_up, .75 - args.wound_up, .25))
        move, speed, hold = np.zeros(3), WIND_SPEED, int(rng.integers(*STILL_FRAMES, endpoint=True))
        if how == 'wound up':
            way = -rng.uniform(.2, 1.) * outward + rng.uniform(-.3, .3) * across - [0., 0., rng.uniform(.4, 1.)]
            move = way / np.linalg.norm(way) * rng.uniform(*AHEAD)
        elif how == 'arriving':
            side = place * [1., 1., 0.]
            move, speed, hold = -side / max(np.linalg.norm(side), 1e-6) * rng.uniform(*ARRIVES), rng.uniform(*ARRIVAL_SPEED), 0
        moved = move_hand(arm, high, low + place - (move if how == 'arriving' else 0.) - arm.site(high)[:3])
        if moved is None:
            continue
        offset = np.r_[moved - high[:5], jaw]
        offset[4] += turn
        starts.append(dict(name=f'{folders[i].name}-near{args.suffix}', recording=f'{path.parent.name}/{path.name}', moment='low beside', decision=2, motion=None, made='near the piece, ' + how, place_mm=(place * 1e3).round(1).tolist(),
                           turn_deg=round(math.degrees(turn), 1), move=move.tolist(), move_speed=float(speed), hold_frames=hold, late=dict(phase='close', offset_s=FROM_S, occurrence=0, joint_offset=offset.tolist())))
        if len(starts) == args.piles:
            break
    args.out.write_text(json.dumps(starts))
    print(len(starts), 'starts, one a pile')


if __name__ == '__main__':
    main()
