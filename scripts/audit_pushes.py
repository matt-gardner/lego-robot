"""List saved successful pushes that break the push rules: a piece on top at the start, or a goal close to other pieces.

usage: audit_pushes.py DATA OUT [--gap 20]

DATA is only read. Writes OUT/push-covered.txt and OUT/push-goal-near.txt for exclude_recordings.py, one recording
per line with the pieces on top, the room around the goal and the distance in mm. Recordings already excluded are
left out.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.trajectory_data import iter_trajectories


def measure(trajectory):
    """``(pieces on top, room around the goal in mm, distance in mm)`` from the recording's first poses."""
    target, goal = trajectory.command['target_index'], np.asarray(trajectory.command['goal_xy'])
    scene = planner.Scene(trajectory.pile.part_bytes, np.asarray(trajectory['body_poses_xyz_wxyz'][0]), [])
    shift = goal - scene.centre(target)[:2]
    others = np.vstack([cloud for i, cloud in enumerate(scene.clouds) if i != target])
    room = cKDTree(others[:, :2]).query(scene.clouds[target][:, :2] + shift)[0].min()
    return planner.covered(scene, target), float(room * 1e3), float(np.linalg.norm(shift) * 1e3)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--gap', type=float, default=20)
    args = parser.parse_args()
    covered, near, kept = [], [], 0
    for trajectory in iter_trajectories(args.data / 'trajectories'):
        doc = trajectory.doc
        if trajectory.command['phrase'] != 'push' or not doc['success'] or doc['sft_exclusion']:
            continue
        on_top, room, distance = measure(trajectory)
        line = f"{doc['pile_id']}/{doc['trajectory_id']} on top {on_top} room {room:.1f} distance {distance:.1f}\n"
        if on_top:
            covered.append(line)
        elif room < args.gap:
            near.append(line)
        else:
            kept += 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'push-covered.txt').write_text(''.join(covered))
    (args.out / 'push-goal-near.txt').write_text(''.join(near))
    print(f'{len(covered)} covered, {len(near)} with a goal under {args.gap:g} mm from another piece, {kept} fine')


if __name__ == '__main__':
    main()
