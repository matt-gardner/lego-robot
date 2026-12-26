"""Answers for a piece that hangs over its goal, one line each. usage: hanging_check.py DATA FOLDER ...

At the decision: millimetres off the goal and up, speed of the piece. Then: sunk after 0.5 s (and its share of the height), after 1 s, sideways
way in 0.5 s, off the goal at the end, still up at the end, seconds until the jaws have opened by 5 degrees more, and the largest jump of the ordered joint speed
between camera frames in the first second. Last the two conditions: at least 8 mm or most of what is left; lands within 10 mm.
"""
import json
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

data = Path(sys.argv[1])
for folder in map(Path, sys.argv[2:]):
    rows = []
    for path in sorted((folder / 'trajectories').glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        recording = load_trajectory(path.parent, piles=data / 'piles', robots=data / 'robot')
        target, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
        cloud, poses, ticks = planner.surface_points(recording.pile.part_bytes[target]), recording['body_poses_xyz_wxyz'][:, target].astype(float), recording.observation_ticks
        first = int(np.searchsorted(ticks, doc['correction']['decision_tick']))

        def lies(i):
            pose = poses[min(i, len(poses) - 1)]
            points = cloud @ planner.rotation(pose[3:]).T + pose[:3]
            return (points.min(0) + points.max(0))[:2] / 2 * 1e3, (points[:, 2].min() - planner.TABLE_Z) * 1e3
        (at, up), (half_at, half), (_, whole), (end_at, end) = lies(first), lies(first + 15), lies(first + 30), lies(len(poses) - 1)
        asked = recording['requested_joint_targets_rad'][ticks[ticks < len(recording['requested_joint_targets_rad'])]]
        jaws, speed = np.degrees(asked[first:, 5]), np.degrees(np.diff(asked[max(0, first - 2):first + 30], axis=0)) * 30
        wide = np.flatnonzero(jaws > jaws[0] + 5)
        rows.append((np.linalg.norm(at - goal * 1e3), up, np.linalg.norm(poses[first, :3] - poses[max(0, first - 3), :3]) * 1e4, up - half, (up - half) / up, up - whole, np.linalg.norm(half_at - at),
                     np.linalg.norm(end_at - goal * 1e3), end, wide[0] / 30 if len(wide) else np.nan, np.abs(np.diff(speed, axis=0)).max()))
        print(f"{doc['pile_id']} {doc['command']['phrase']} {doc['correction'].get('use') or 'training'}", *(f'{x:.1f}' if k != 4 else f'{x:.0%}' for k, x in enumerate(rows[-1])))
    if rows:
        rows = np.array(rows)
        sinks = (rows[:, 3] >= 8) | (rows[:, 4] > .5)
        print(f'== {folder.name}: {len(rows)}; sinks in 0.5 s, middle {np.median(rows[:, 3]):.1f} mm ({np.median(rows[:, 4]):.0%} of the height); at least 8 mm or over half {sinks.sum()}; lands within 10 mm {np.sum(rows[:, 7] <= 10)}; '
              f'heights {np.percentile(rows[:, 1], [0, 25, 50, 75, 100]).round().tolist()}; off at first {np.percentile(rows[:, 0], [0, 50, 100]).round(1).tolist()}')
