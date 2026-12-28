"""The signed turn to the nearest fitting grasp for a list of decisions, and whether models' plans turn that way. usage: near_right_need.py DATA NEAR_RIGHT.json OUT.json --runs NAME=FOLDER ... [--hands HANDS.json ...] [--plans PLANS.npz ...]

OUT: [{run, attempt, decision, need_deg, need_from_order_deg, turn_deg}]
need_deg              change of the wrist roll from where it IS to the nearest fitting grasp with the jaws about the piece; sign as need_deg in r4_scenes.py; within half a turn, as the two jaws are alike
need_from_order_deg   the same from the order in force (a plan's roll is measured against that)
turn_deg              jaws' closing way against the grasp's, seen from above, unsigned: what HANDS holds
All three are null where nothing fits. HANDS (compare_runs.py) only checks turn_deg. PLANS: plans-157.npz, ``plan <model>`` (n, 50, 6), ``applied`` (n, 6).
"""
import argparse
import json
from pathlib import Path

import place_error
import numpy as np

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way


def half_turn(degrees):
    return (degrees + 90) % 180 - 90


def nearest(arm, scene, target, joints):
    """``(roll at the grasp in degrees, turn of the jaws)``, or None."""
    hand, obstacles = arm.site(joints), grasping.Obstacles(scene, target)
    for option in grasping.nearest_grasps(arm, scene, target, hand, joints):
        found = grasping.fit(arm, obstacles, option, joints)
        if found is not None:
            return float(np.degrees(found['grip'][4])), float(np.degrees(between(closing_way(planner.rotation(hand[3:])), closing_way(option[2]))))
    return None


def compare(rows, plans, applied, name):
    """How a model's roll at the end of its plan goes with what is needed."""
    some = [k for k, row in enumerate(rows) if row['need_from_order_deg'] is not None]
    need, roll = np.array([rows[k]['need_from_order_deg'] for k in some]), np.degrees(plans[some, -1, 4] - applied[some, 4])
    print(f'{name}: mean size {np.abs(roll).mean():.1f}, slope on need {np.polyfit(need, roll, 1)[0]:.2f}, correlation {np.corrcoef(need, roll)[0, 1]:.2f}; left to turn, mean {np.abs(need).mean():.1f} before, {np.abs(half_turn(need - roll)).mean():.1f} after')
    for least in (2, 5):
        moves = (np.abs(roll) > least) & (np.abs(need) > least)
        print(f'  both over {least} degrees: {moves.sum()}, the right way {(np.sign(roll) == np.sign(need))[moves].sum()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('near', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--hands', nargs='*', type=Path, default=[])
    parser.add_argument('--plans', nargs='*', type=Path, default=[])
    args = parser.parse_args()
    place_error.begin(args.data)
    folders, rows = dict(item.split('=', 1) for item in args.runs), []
    for run, attempts in json.loads(args.near.read_text()).items():
        folder = Path(folders[run])
        lines = {line['attempt']: line for line in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())}
        for name, decisions in attempts.items():
            recording = load_trajectory(args.data / 'trajectories' / lines[name]['trajectory'], piles=args.data / 'piles', robots=args.data / 'robot')
            with np.load(folder / 'motion' / f'{name}.npz') as motion, np.load(folder / 'decisions' / f'{name}.npz') as plans:
                times, poses, joints, told, starts = motion['time_s'], motion['body_poses_xyz_wxyz'].astype(float), motion['tick_joint_positions_rad'].astype(float), motion['requested_joint_targets_rad'].astype(float), plans['time_s']
            for decision in decisions:
                tick = round(float(starts[decision]) / DT)
                now = poses[min(len(times) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))]
                found = nearest(place_error.ARM, planner.Scene(recording.pile.part_bytes, now, recording.static_boxes), lines[name]['target'], joints[tick])
                roll, turn = found or (None, None)
                rows.append(dict(run=run, attempt=name, decision=decision, need_deg=found and round(half_turn(roll - float(np.degrees(joints[tick, 4]))), 2),
                                 need_from_order_deg=found and round(half_turn(roll - float(np.degrees(told[max(tick - 1, 0), 4]))), 2), turn_deg=found and round(turn, 1)))
    args.out.write_text(json.dumps(rows, indent=0))
    need = np.array([row['need_deg'] for row in rows if row['need_deg'] is not None])
    print(f'{len(rows)} decisions, {len(need)} with a fitting grasp; need: mean size {np.abs(need).mean():.1f}, positive {(need > 0).mean():.0%}, over 5 degrees {(np.abs(need) > 5).sum()}, over 15 {(np.abs(need) > 15).sum()}')
    if args.hands:
        known = {(row['run'], row['attempt']): row['plans'] for path in args.hands for row in json.loads(path.read_text())}
        off = [abs(known[row['run'], row['attempt']][row['decision']]['hand']['turn'] - row['turn_deg']) for row in rows if row['turn_deg'] is not None]
        print(f'turn_deg against the hands files: {len(off)} compared, greatest difference {max(off):.1f} degrees')
    for path in args.plans:
        with np.load(path) as file:
            at = {key: k for k, key in enumerate(zip(file['run'].tolist(), file['attempt'].tolist(), file['decision'].tolist()))}
            order = [at[row['run'], row['attempt'], row['decision']] for row in rows]
            for name in file.files:
                if name.startswith('plan '):
                    compare(rows, file[name][order], file['applied'][order], name[5:])


if __name__ == '__main__':
    main()
