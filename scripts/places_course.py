"""What becomes of a policy's places: how near the piece came to its goal while in the hand, how low, and when it was let go.

usage: places_course.py DATA ATTEMPTS [ATTEMPTS ...] [--out FILE.json]

From stored motion only. The piece counts as in the hand while it moves with it: its place in the hand's frame changes by
less than 1 mm in 0.1 s and the jaws are no more open than 3 degrees beyond where they were when the policy took over.
Distances are level ones, from the middle of the piece's box to the goal; the check allows 10 mm.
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
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder

OPENS = math.radians(3)


def course(arm, args, folder, row):
    recording = load_trajectory(recording_folder(args, row['trajectory']), piles=args.data / 'piles', robots=args.data / 'robot')
    target, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud = planner.surface_points(recording.pile.part_bytes[target])
    with np.load(folder / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, times, told = (file[key] for key in ('joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s', 'requested_joint_targets_rad'))
    first = int(np.searchsorted(times, row['outcome']['late_start']['time_s'] - 1e-6)) if row['outcome'].get('late_start') else 0
    rows, outward = [], goal / np.linalg.norm(goal)
    ways = np.array([outward, [-outward[1], outward[0]]])  # Away from the arm's base, and to the left of that.
    for i in range(first, len(joints)):
        pose, site = bodies[i, target].astype(float), arm.site(joints[i])
        points = cloud @ planner.rotation(pose[3:]).T + pose[:3]
        centre = (points.min(0) + points.max(0)) / 2
        rows.append((*(planner.rotation(site[3:]).T @ (pose[:3] - site[:3])), np.linalg.norm(centre[:2] - goal) * 1e3, (points[:, 2].min() - planner.TABLE_Z) * 1e3, joints[i, 5], *(ways @ (centre[:2] - goal) * 1e3)))
    rows = np.array(rows)
    moved = np.array([np.linalg.norm(rows[i, :3] - rows[max(0, i - 3), :3]) * 1e3 for i in range(len(rows))])
    in_hand = (moved < 1) & (rows[:, 5] < rows[0, 5] + OPENS) & (np.linalg.norm(rows[:, :3] - rows[0, :3], axis=1) < .02)
    away = np.flatnonzero(~in_hand)
    until = int(away[0]) if len(away) else len(rows)
    ticks = np.minimum(np.rint(times[first:] / demo_recorder.DT).astype(int), len(told) - 1)
    opened = np.flatnonzero(told[ticks, 5] > told[ticks[0], 5] + OPENS)
    held = rows[:max(1, until)]
    down = held[held[:, 4] < 5]
    return dict(attempt=row['attempt'], pile=row['pile'] if 'pile' in row else row['trajectory'].split('/')[0], success=row['success'], phase=(row['late'] or {}).get('phase'), seconds=round(len(rows) / 30, 1), held_at_first=bool(rows[0, 4] > 2 or in_hand[:5].all()),
                held_s=round(until / 30, 1), start_error=round(rows[0, 3], 1), start_height=round(rows[0, 4], 1), least_error=round(held[:, 3].min(), 1), error_last_held=round(held[-1, 3], 1), height_last_held=round(held[-1, 4], 1),
                least_height=round(held[:, 4].min(), 1), least_error_when_low=round(down[:, 3].min(), 1) if len(down) else None, near_s=round(float((held[:, 3] <= 8).sum()) / 30, 1), near_and_low_s=round(float(((held[:, 3] <= 8) & (held[:, 4] <= 5)).sum()) / 30, 1),
                told_open_s=round(float(opened[0]) / 30, 1) if len(opened) else None, end_error=round(rows[-1, 3], 1), end_height=round(rows[-1, 4], 1), out_last_held=round(held[-1, 6], 1), left_last_held=round(held[-1, 7], 1), furthest=row['outcome']['furthest'], failure=row['outcome']['failure'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check', action='store_true', help='print only the standing check: places that began while the recording was lowering the piece, how many succeed and where the piece is off')
    parser.add_argument('--sets', type=Path, default=Path('/mnt/data/lego-planner-takeover/corrections'), help='where starts from evaluation sets are looked up')
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rows = planner.Arm(str(args.data / 'robot' / ROBOT)), []
    for folder in args.attempts:
        for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
            if row['command'] == 'place' and row['motion'] and 'whole' not in row['kind'] and 'rest' not in row['kind']:
                rows.append(dict(course(arm, args, folder, row), folder=folder.name, kind=row['kind']))
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    down = [row for row in rows if row['phase'] == 'place']
    if args.check:
        middle = lambda key: round(float(np.median([row[key] for row in down])), 1)
        print(json.dumps(dict(places_begun_while_lowering=len(down), succeeded=sum(bool(row['success']) for row in down), within_10_mm_at_last_moment_held=sum(bool(row['error_last_held'] <= 10) for row in down), ended_outward=sum(bool(row['out_last_held'] > 0) for row in down),
                              middle_outward_mm=middle('out_last_held'), middle_left_mm=middle('left_last_held'), middle_off_mm=middle('error_last_held')), indent=1))
        return
    for row in sorted(rows, key=lambda row: (row['success'], row['least_error'])):
        print(' '.join(f'{key}={row[key]}' for key in ('folder', 'attempt', 'success', 'phase', 'start_error', 'start_height', 'held_s', 'least_error', 'least_height', 'least_error_when_low', 'near_s', 'near_and_low_s', 'told_open_s', 'error_last_held', 'height_last_held', 'end_error', 'end_height', 'seconds')))


if __name__ == '__main__':
    main()
