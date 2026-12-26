"""Does a policy come to its piece from the side that the push's goal asks for?

usage: push_side_score.py DATA ATTEMPTS [ATTEMPTS ...] [--out FILE.json]

Fixed on 26 December 2026, before anything was trained on opposite goals. From stored motion only, for every push in ATTEMPTS:

came    the hand comes from behind: when the hand is first down at the piece (at most 30 mm above the table and 40 mm from the
        middle of the piece, level), the way hand to piece and the way piece to goal differ by less than 45 degrees. A hand that is
        down there when the policy begins is judged when it first touches the piece, or after 3 s. By chance one in four.
moved   the first 3 mm that the piece moves lead less than 45 degrees off the way to its goal. By chance one in four.

An attempt in which that never happens counts as a miss. Pushes that begin with less than 20 mm to go are left out: they tell
nothing. With several goals for the same start, ``groups`` counts the starts in which every goal was come to from behind, and those in
which the hand came from the same side (within 45 degrees) whatever the goal. Results are counted by pile as well.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder

LOW, NEAR, BEHIND, LEAST, MOVED, TOUCH, LATER = .03, .04, 45., .02, .003, .002, 90


def between(a, b):
    return math.degrees(math.acos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1)))


def score(arm, args, folder, row):
    recording = load_trajectory(recording_folder(args, row['trajectory']), piles=args.data / 'piles', robots=args.data / 'robot')
    asked = recording.command
    target, goal = asked['target_index'], np.asarray(row.get('goal') or asked['goal_xy'], float)
    with np.load(folder / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, times = file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, target].astype(float), file['time_s']
    late = row['outcome'].get('late_start')
    first = int(np.searchsorted(times, late['time_s'] - 1e-6)) if late else 0
    joints, bodies = joints[first:], bodies[first:]
    way = goal - bodies[0, :2]
    if np.linalg.norm(way) < LEAST:
        return None
    hands = np.array([arm.site(q)[:3] for q in joints])
    to = bodies[:, :2] - hands[:, :2]
    down = np.flatnonzero((hands[:, 2] - planner.TABLE_Z < LOW) & (np.linalg.norm(to, axis=1) < NEAR))
    at = int(down[0]) if len(down) else None
    if at == 0:  # Down there already: judged once it has had time to go round.
        cloud = planner.surface_points(recording.pile.part_bytes[target])
        at = next((i for i in range(1, min(LATER, len(joints))) if cKDTree(cloud @ planner.rotation(bodies[i, 3:]).T + bodies[i, :3]).query(hands[i])[0] < TOUCH), min(LATER, len(joints) - 1))
    angle = None if at is None else between(to[at], goal - bodies[at, :2])
    gone = np.flatnonzero(np.linalg.norm(bodies[:, :2] - bodies[0, :2], axis=1) > MOVED)
    moved = between(bodies[gone[0], :2] - bodies[0, :2], way) if len(gone) else None
    return dict(attempt=row['attempt'], pile=row['trajectory'].split('/')[0], start=row.get('start') if isinstance(row.get('start'), str) else row['trajectory'], begins='from rest' if row['kind'] == 'whole' else 'under way', success=bool(row['success']), left_mm=round(float(np.linalg.norm(way) * 1e3)),
                came_deg=None if angle is None else round(angle), came_from=None if at is None else round(math.degrees(math.atan2(*to[at][::-1]))), moved_deg=None if moved is None else round(moved))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--sets', type=Path, default=Path('/mnt/data/lego-planner-takeover/corrections'), help='where starts from evaluation sets are looked up')
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, rows, skipped = planner.Arm(str(args.data / 'robot' / ROBOT)), [], 0
    for folder in args.attempts:
        for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
            if row['command'] == 'push' and row['motion']:
                found = score(arm, args, folder, row)
                skipped += found is None
                rows += [found] if found else []
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    right = lambda row, key: row[key] is not None and row[key] < BEHIND
    for name in ('from rest', 'under way', 'all'):
        some = [row for row in rows if name in (row['begins'], 'all')]
        if some:
            print(f"{name:10} {len(some):4} pushes on {len({row['pile'] for row in some}):3} piles: came from behind {sum(right(r, 'came_deg') for r in some)} ({np.mean([right(r, 'came_deg') for r in some]):.0%}), never down at the piece {sum(r['came_deg'] is None for r in some)}; "
                  f"piece moved toward the goal {sum(right(r, 'moved_deg') for r in some)} ({np.mean([right(r, 'moved_deg') for r in some]):.0%}), never moved {sum(r['moved_deg'] is None for r in some)}; succeeded {sum(r['success'] for r in some)}")
    print('left out, under 20 mm to go:', skipped)
    groups = defaultdict(list)
    for row in rows:
        groups[row['start']].append(row)
    groups = [group for group in groups.values() if len(group) > 1]
    if groups:
        same = lambda group: all(r['came_from'] is not None for r in group) and max(abs((a['came_from'] - b['came_from'] + 180) % 360 - 180) for a in group for b in group) < BEHIND
        print(f"groups {len(groups)}: every goal from behind {sum(all(right(r, 'came_deg') for r in g) for g in groups)}, the same side whatever the goal {sum(map(same, groups))}")


if __name__ == '__main__':
    main()
