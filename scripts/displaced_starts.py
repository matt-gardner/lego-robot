"""Starts with the hand displaced from a right grasp by a stated amount, for other_targets.py --others 0: what policies get wrong when they close. Geometry only, no simulation.

usage: displaced_starts.py DATA HEAPS.json OUT.json --pieces LOW HIGH --count N [--kinds heap|loose] [--per-pile 2] [--seed 1]

HEAPS: ``{pile: {pieces, recordings: [[trajectory, target, command]]}}`` of training piles. Every start takes another recorded grasp (an ordinary grasp or the grasp of a place), and piles take turns.
Kinds of a heap, drawn independently of how the hand came there, how long it stands, how far its jaws are open and how it stands on the piece, so that none of these tells the answer:
side    20%   5 to 20 mm sideways in any direction, 0 to 2 mm high
high    20%   4 to 10 mm high, 0 to 2 mm sideways
both    40%   the two together
right   20%   0 to 1.5 mm sideways, 0 to 1 mm high, 0 to 2 degrees: only closing is missing
Of the first three 40% are also turned 15 to 40 degrees, the rest 0 to 5. Loose piles: high 75% (never turned), right 25%.
Jaws from as open as recorded to 15 degrees wider. The hand stands for 0.3 to 2 s (60%), stands with its order run ahead 8 to 25 mm (20%), or still comes on at 20 to 40 mm/s (20%).
A start is kept if the hand meets nothing there and on the way down, and the told piece shows at least 150 pixels of 320x240. Otherwise another offset of the same kind is drawn, up to TRIES times; the kinds therefore
are fixed before and what heaps make impossible is counted, not hidden.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.grasp_continuation import SOFT, move_hand
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory

FROM_S, TRIES, PIXELS = -1.6, 14, 600  # Pixels of 640x480.
KINDS = dict(heap=(('side', .2), ('high', .2), ('both', .4), ('right', .2)), loose=(('high', .75), ('right', .25)))
TURNED, JAW = .4, (0., 15.)
COMES = ('standing', .6), ('order run ahead', .2), ('arriving', .2)


def drawn(kind, rng, loose):
    """Millimetres sideways and up, and degrees."""
    far = rng.uniform(5, 20) if kind in ('side', 'both') else rng.uniform(0, 1.5 if kind == 'right' else 2)
    up = rng.uniform(4, 10) if kind in ('high', 'both') else rng.uniform(0, 1 if kind == 'right' else 2)
    return far, up


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('heaps', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pieces', type=int, nargs=2, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--kinds', choices=KINDS, default='heap')
    parser.add_argument('--per-pile', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(args.seed)
    names, hashes = reserved_piles(args.data)
    piles = {pile: row for pile, row in json.loads(args.heaps.read_text()).items() if args.pieces[0] <= row['pieces'] <= args.pieces[1] and pile not in names}
    order = []
    for pile in sorted(piles):  # Another piece before the same one again.
        rows, seen = [piles[pile]['recordings'][i] for i in rng.permutation(len(piles[pile]['recordings']))], Counter()
        ranked = []
        for row in rows:
            ranked.append((seen[row[1]], row))
            seen[row[1]] += 1
        ranked = [row for _, row in sorted(ranked, key=lambda item: item[0])]
        order += [(turn, rng.random(), pile, ranked[turn % len(ranked)]) for turn in range(args.per_pile)]
    starts, lost, asked = [], Counter(), Counter()
    kinds, shares = zip(*KINDS[args.kinds])
    for number, (turn_number, _, pile, (trajectory, target, command)) in enumerate(sorted(order)):
        if len(starts) == args.count:
            break
        recording = load_trajectory(args.data / 'trajectories' / pile / trajectory)
        if recording.doc['pile_sha256'] in hashes or recording.doc['robot_sha256'] != arm.robot.sha256:
            continue
        kind = str(rng.choice(kinds, p=shares))
        how = str(rng.choice([name for name, _ in COMES], p=[share for _, share in COMES]))
        turned = kind != 'right' and args.kinds == 'heap' and rng.random() < TURNED
        asked[kind, turned] += 1
        try:
            told = recording['requested_joint_targets_rad'].astype(float)
            grasp, high = (told[start_tick(recording, 'close', moment) - 1] for moment in (0., FROM_S))
        except ValueError:
            lost['no such moment in the recording'] += 1
            continue
        frame = int(np.searchsorted(recording.observation_ticks, start_tick(recording, 'close', FROM_S), side='right')) - 1
        poses = recording['body_poses_xyz_wxyz'][frame].astype(float)
        scene = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes)
        others, own = cKDTree(scene.others(target)), cKDTree(scene.clouds[target])
        low, view, why = arm.site(grasp), planner.WristViewAside(arm, scene), 'out of reach'
        for _ in range(TRIES):
            far, up = drawn(kind, rng, args.kinds == 'loose')
            angle, degrees = rng.uniform(0, 2 * math.pi), (rng.uniform(15, 40) if turned else rng.uniform(0, 2 if kind == 'right' else 5)) * rng.choice((-1, 1))
            place = np.array([far * math.cos(angle), far * math.sin(angle), up]) / 1e3
            joints = move_hand(arm, grasp, place)
            if joints is None:
                continue
            jaw = min(grasp[5] + math.radians(rng.uniform(*JAW)), arm.opened + .1)
            joints = np.r_[joints, jaw]
            joints[4] += math.radians(degrees)
            above = np.r_[high[:4], high[4] + math.radians(degrees), jaw]
            way = [above + (joints - above) * u for u in np.linspace(0, 1, 9)]
            near = [np.linalg.norm(arm.site(q)[:3] - arm.site(joints)[:3]) < SOFT for q in way]  # There the fingers may come as close to loose pieces as in recordings; whether they touch, the engine tells.
            if any(arm.hits(q, others, touch=bool(close)) for q, close in zip(way, near)) or any(arm.hits(q, own, touch=True) for q in way) or not arm.passes_itself([above, joints]) or not arm.camera_clear(way, others):
                why = 'meets a piece or itself'
                continue
            move, speed, hold = np.zeros(3), .06, int(rng.integers(9, 60, endpoint=True))
            if how == 'order run ahead':
                ahead = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), -rng.uniform(.4, 1.)])
                move = ahead / np.linalg.norm(ahead) * rng.uniform(.008, .025)
            elif how == 'arriving':
                beside = np.array([math.cos(b := rng.uniform(0, 2 * math.pi)), math.sin(b), -rng.uniform(.2, 1.)])
                move, speed, hold = beside / np.linalg.norm(beside) * rng.uniform(.006, .012), rng.uniform(.02, .04), 0
            begin = joints
            if how == 'arriving':  # It begins farther back, so that it is at the drawn place at the decision.
                back = move_hand(arm, joints, -move)
                if back is None or arm.hits(np.r_[back, jaw], others, touch=True) or arm.hits(np.r_[back, jaw], own, touch=True):
                    why = 'meets a piece or itself'
                    continue
                begin = np.r_[back, jaw]
            if view.seen(joints, poses)[target] < PIXELS:
                why = 'too little of the piece in view'
                continue
            starts.append(dict(name=f'{pile}-displaced-{args.kinds}-{args.seed}-{turn_number}', recording=f'{pile}/{trajectory}', target=int(target), moment='low beside', start_kind=kind + (' and turned' if turned else ''), decision=2, motion=None,
                               made=f'displaced, {kind}' + (', turned' if turned else ''), untouched=True, how=how, place_mm=(place * 1e3).round(1).tolist(), turn_deg=round(float(degrees), 1), jaw_deg=round(math.degrees(jaw - grasp[5]), 1), pieces=piles[pile]['pieces'],
                               move=move.tolist(), move_speed=float(speed), hold_frames=hold, late=dict(phase='close', offset_s=FROM_S, occurrence=0, joint_offset=(begin - high).tolist())))
            break
        else:
            lost[f'{kind}{" and turned" if turned else ""}: {why}'] += 1
    args.out.write_text(json.dumps(starts))
    print(len(starts), 'starts on', len({row['recording'].split('/')[0] for row in starts}), 'piles;', Counter(row['start_kind'] for row in starts).most_common(), Counter(row['how'] for row in starts))
    print('drawn', sum(asked.values()), ', no start:', lost.most_common())


if __name__ == '__main__':
    main()
