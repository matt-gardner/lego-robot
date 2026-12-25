"""Where a policy's pushes fail: does the hand get low and behind the piece, does it stroke, where does the piece go.

usage: pushes_course.py DATA ATTEMPTS [ATTEMPTS ...] [--out FILE.json]

From stored motion only. ``Behind`` means on the side of the piece away from the goal. The yardstick are the recordings the
attempts began from, at the first moment of each of their strokes: ``gap`` from the point between the fingertips to the
nearest point of the piece, ``angle`` between the way hand to piece and the way piece to goal, both level, and the hand's height.
A hand is in place when it is no worse in all three than 95 of 100 of those strokes.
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

MOVED, DONE = 1., 8.  # Millimetres: a piece moved, and the check's limit.


class Scene:
    def __init__(self, arm, recording):
        self.arm, self.target, self.goal = arm, recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
        self.cloud = planner.surface_points(recording.pile.part_bytes[self.target])

    def look(self, joints, body):
        pose, hand = body.astype(float), self.arm.site(joints)[:3]
        points = self.cloud @ planner.rotation(pose[3:]).T + pose[:3]
        centre = (points.min(0) + points.max(0))[:2] / 2
        left, way = self.goal - centre, centre - hand[:2]
        turn = abs((math.atan2(way[1], way[0]) - math.atan2(left[1], left[0]) + math.pi) % (2 * math.pi) - math.pi)
        return dict(gap=float(np.linalg.norm(points[:, :2] - hand[:2], axis=1).min() * 1e3), angle=math.degrees(turn), height=float(hand[2] - planner.TABLE_Z) * 1e3, left=float(np.linalg.norm(left) * 1e3), centre=centre, hand=hand)


def strokes(arm, recording):
    phases, scene = recording['phase'], Scene(arm, recording)
    begins = np.flatnonzero((phases[1:] == 'push') & (phases[:-1] != 'push')) + 1
    return [scene.look(recording['joint_positions_rad'][i], recording['body_poses_xyz_wxyz'][i, scene.target]) for i in begins]


def course(arm, recording, folder, row, limits):
    scene = Scene(arm, recording)
    with np.load(folder / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, times = file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, scene.target], file['time_s']
    first = int(np.searchsorted(times, row['outcome']['late_start']['time_s'] - 1e-6)) if row['outcome'].get('late_start') else 0
    looks = [scene.look(q, body) for q, body in zip(joints[first:], bodies[first:])]
    gap, angle, height, left = (np.array([look[key] for look in looks]) for key in ('gap', 'angle', 'height', 'left'))
    centres, hands = np.array([look['centre'] for look in looks]), np.array([look['hand'] for look in looks])
    low, near, behind = height <= limits['height'], gap <= limits['gap'], angle <= limits['angle']
    place = low & near & behind
    moved = np.linalg.norm(centres - centres[0], axis=1) * 1e3
    went = np.flatnonzero(moved > MOVED)
    toward = scene.goal - centres[0]
    along = float((centres[-1] - centres[0]) @ toward / max(1e-9, np.linalg.norm(toward)) * 1e3)
    end = centres[-1] - centres[0]
    speed = np.r_[np.zeros(6), np.linalg.norm(hands[6:] - hands[:-6], axis=1) * 5e3]
    closest = int(np.argmin(gap + np.maximum(0, height - limits['height'])))
    return dict(attempt=row['attempt'], folder=folder.name, kind=row['kind'], phase=(row['late'] or {}).get('phase'), success=row['success'], furthest=row['outcome']['furthest'], seconds=round(len(looks) / 30, 1), start_left=round(left[0], 1), least_left=round(left.min(), 1), end_left=round(left[-1], 1),
                least_gap=round(gap.min(), 1), least_height=round(height.min(), 1), at_closest=dict(gap=round(gap[closest], 1), height=round(height[closest], 1), angle=round(angle[closest])),
                low_and_near_s=round(float((low & near).sum()) / 30, 1), in_place_s=round(float(place.sum()) / 30, 1), in_place_at_first=bool(place[:6].any()), stands_in_place_s=round(float((place & (speed < 20)).sum()) / 30, 1),
                moved=round(moved[-1], 1), most_moved=round(moved.max(), 1), first_moved_s=round(went[0] / 30, 1) if len(went) else None, along=round(along, 1), off_way_deg=round(math.degrees(math.acos(np.clip(along / 1e3 / max(1e-9, np.linalg.norm(end)), -1, 1)))) if moved[-1] > MOVED else None,
                angle_when_moved=round(angle[max(0, went[0] - 2)]) if len(went) else None, height_when_moved=round(height[max(0, went[0] - 2)], 1) if len(went) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--sets', type=Path, default=Path('/mnt/data/lego-planner-takeover/corrections'), help='where starts from evaluation sets are looked up')
    parser.add_argument('--limits', type=Path, help='take the limits for "in place" from this earlier --out file: needed to compare weights whose attempts began from other recordings')
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.data / 'engine')
    arm, jobs, begun = planner.Arm(str(args.data / 'robot' / ROBOT)), [], []
    for folder in args.attempts:
        for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()):
            if row['command'] == 'push' and row['motion']:
                recording = load_trajectory(recording_folder(args, row['trajectory']), piles=args.data / 'piles', robots=args.data / 'robot')
                jobs.append((folder, row, recording))
                begun += strokes(arm, recording)
    limits = {key: float(np.percentile([look[key] for look in begun], 95)) for key in ('gap', 'angle', 'height')}
    print(len(begun), 'strokes of the recordings; middle and 95%:', {key: (round(float(np.median([look[key] for look in begun])), 1), round(limits[key], 1)) for key in limits})
    if args.limits:
        limits = json.loads(args.limits.read_text())['limits']
        print('limits used, from', args.limits, {key: round(value, 1) for key, value in limits.items()})
    rows = [course(arm, recording, folder, row, limits) for folder, row, recording in jobs]
    if args.out:
        args.out.write_text(json.dumps(dict(limits=limits, rows=rows), indent=1))
    for row in sorted(rows, key=lambda row: (row['kind'] != 'whole', row['success'], row['in_place_s'], -row['least_gap'])):
        print(' '.join(f'{key}={row[key]}' for key in ('attempt', 'kind', 'phase', 'success', 'start_left', 'least_left', 'end_left', 'least_gap', 'least_height', 'at_closest', 'low_and_near_s', 'in_place_s', 'stands_in_place_s', 'moved', 'along', 'off_way_deg', 'angle_when_moved', 'height_when_moved', 'first_moved_s', 'seconds')))


if __name__ == '__main__':
    main()
