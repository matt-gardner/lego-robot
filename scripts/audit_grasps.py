"""List saved successful grasps whose poses show that the hand did not carry the target.

usage: audit_grasps.py DATA

DATA is only read. Recordings already excluded from training are left out. Exits with 1 if any grasp fails.
"""
import argparse
from pathlib import Path
import sys

from so101.demo_recorder import saved_grasp_held
from so101.trajectory_data import iter_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    checked = failed = 0
    for trajectory in iter_trajectories(args.data / 'trajectories'):
        if trajectory.command['phrase'] != 'grasp' or not trajectory.doc['success'] or trajectory.doc['sft_exclusion']:
            continue
        held, report = saved_grasp_held(trajectory)
        checked += 1
        if not held:
            failed += 1
            print(f"{trajectory.doc['pile_id']}/{trajectory.doc['trajectory_id']}", {name: round(value, 1) for name, value in report.items()})
    print(f'{checked} grasps checked, {failed} not held')
    return failed > 0


if __name__ == '__main__':
    sys.exit(main())
