"""Which way a held piece drifts while a policy lowers it to its goal. usage: places_drift.py DATA COURSE.json   (from places_course.py)

Attempts that began while the recording was already lowering the piece. The drift is the piece's level move from the
handover to the last moment in the hand: outward from the arm's base, and to the left of that. Beside it the same for the
recording each attempt began from, from the same moment to when its own jaws open.
"""
import json
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

DATA, ROOT = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover')
rows = [row for row in json.loads(Path(sys.argv[2]).read_text()) if row['phase'] == 'place']
moves, demos, lines = [], [], []
for row in rows:
    attempt = next(a for a in map(json.loads, (ROOT / row['folder'] / 'attempts.jsonl').read_text().splitlines()) if a['attempt'] == row['attempt'])
    recording = load_trajectory(DATA / 'trajectories' / attempt['trajectory'], piles=DATA / 'piles', robots=DATA / 'robot')
    target, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud = planner.surface_points(recording.pile.part_bytes[target])

    def centre(pose):
        points = cloud @ planner.rotation(pose[3:].astype(float)).T + pose[:3]
        return (points.min(0) + points.max(0))[:2] / 2

    with np.load(ROOT / row['folder'] / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        bodies, times = file['body_poses_xyz_wxyz'][:, target], file['time_s']
    first = int(np.searchsorted(times, attempt['outcome']['late_start']['time_s'] - 1e-6))
    last = first + max(1, round(row['held_s'] * 30)) - 1
    outward = goal / np.linalg.norm(goal)
    ways = np.array([outward, [-outward[1], outward[0]]])
    move = ways @ (centre(bodies[last]) - centre(bodies[first])) * 1e3
    phases = recording['phase']
    then = int(np.flatnonzero(phases == 'release')[0]) - 1
    own = ways @ (centre(recording['body_poses_xyz_wxyz'][then, target]) - centre(recording['body_poses_xyz_wxyz'][first, target])) * 1e3
    where = ways @ (centre(bodies[last]) - goal) * 1e3
    moves.append((*move, *where, row['success'], np.linalg.norm(goal) * 1e3, np.degrees(np.arctan2(goal[1], goal[0]))))
    demos.append(own)
    lines.append((row['attempt'], row['success'], *np.round(move, 1), *np.round(where, 1), *np.round(own, 1), round(np.linalg.norm(goal) * 1e3), row['height_last_held']))
print('attempt, success, drift outward, drift left, off goal outward, off goal left, recording outward, left, goal from base mm, height at the end')
for line in sorted(lines, key=lambda line: line[2]):
    print('  ', *line)
moves, demos = np.array(moves), np.array(demos)
for name, some in (('all', moves), ('without those over 20 mm', moves[np.linalg.norm(moves[:, 2:4], axis=1) < 20])):
    print(f'{name}, {len(some)}: drift outward mean {some[:, 0].mean():.1f} (middle {np.median(some[:, 0]):.1f}, spread {some[:, 0].std():.1f}), left mean {some[:, 1].mean():.1f} (middle {np.median(some[:, 1]):.1f}, spread {some[:, 1].std():.1f}); inward in {(some[:, 0] < 0).sum()}, left in {(some[:, 1] > 0).sum()}')
print(f'recordings: outward mean {demos[:, 0].mean():.1f}, left {demos[:, 1].mean():.1f}, largest {np.linalg.norm(demos, axis=1).max():.1f}')
some = moves[np.linalg.norm(moves[:, 2:4], axis=1) < 20]
shift = np.median(some[:, 2:4], axis=0)
print(f'off the goal at the end, middle {np.round(shift, 1).tolist()}; within 10 mm {(np.linalg.norm(some[:, 2:4], axis=1) <= 10).sum()} of {len(some)}, if that middle were taken away {(np.linalg.norm(some[:, 2:4] - shift, axis=1) <= 10).sum()} (same attempts used for both, so a little too good)')
