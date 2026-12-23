"""List saved successful recordings in which the camera's lens or board went into a piece.

usage: audit_camera.py DATA [--over MILLIMETRES]

DATA is only read. Recordings already excluded from training are left out. Exits with 1 if any is found.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import sys

from so101.arm_planner import Camera
from so101.demo_recorder import CAMERA_OVERLAP_MM
from so101.trajectory_data import iter_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('--over', type=float, default=CAMERA_OVERLAP_MM)
    args = parser.parse_args()

    @lru_cache
    def camera(robot):
        return Camera(json.loads((args.data / 'robot' / f'robot-{robot}.json').read_text())['mjcf_source'])

    checked, found = Counter(), Counter()
    for trajectory in iter_trajectories(args.data / 'trajectories'):
        doc = trajectory.doc
        if not doc['success'] or doc['sft_exclusion'] or not doc['robot_sha256']:
            continue
        command = trajectory.command['phrase']
        checked[command] += 1
        overlap = camera(doc['robot_sha256']).overlap(trajectory['arm_poses_xyz_wxyz'][:, 4], trajectory['body_poses_xyz_wxyz'], trajectory.pile.part_bytes) * 1e3
        if overlap > args.over:
            found[command] += 1
            print(f"{doc['pile_id']}/{doc['trajectory_id']} {command} {overlap:.1f} mm", flush=True)
    print('checked', dict(checked), f'over {args.over} mm', dict(found))
    return bool(found)


if __name__ == '__main__':
    sys.exit(main())
