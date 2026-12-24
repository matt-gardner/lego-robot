"""Videos of recordings for people to check: the training wrist image beside a view across the table, with the boxes.

usage: render_recordings.py DATA OUTPUT RECORDING... [--samples 128] [--every 1]

RECORDING is pile_NNNN/traj_<id>. Writes OUTPUT/<command>-<pile>.mp4, the whole recording at real speed.
Magenta is the target piece, green the goal of a place or push. Existing files are skipped.
"""
import argparse
from pathlib import Path
import sys
import time

from so101.control_model.dual_view_video import render_video
from so101.trajectory_data import load_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('recordings', nargs='+')
    parser.add_argument('--samples', type=int, default=128, help='samples per pixel of the table view; the wrist view always uses the training number')
    parser.add_argument('--every', type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.output.chmod(0o755)
    failed = 0
    for name in args.recordings:
        started = time.time()
        try:
            trajectory = load_trajectory(args.data / 'trajectories' / name)
            path = args.output / f"{trajectory.command['phrase']}-{trajectory.doc['pile_id']}.mp4"
            if path.exists():
                print(path, 'exists', flush=True)
                continue
            seen = render_video(trajectory, path, samples=args.samples, every=args.every)
            print(f'{path} {len(trajectory["time_s"])} frames, table view sees {seen:.0%} of the piece and goal, {time.time() - started:.0f} s', flush=True)
        except Exception as error:
            failed += 1
            print(f'FAILED {name}: {type(error).__name__}: {error}', flush=True)
    return failed > 0


if __name__ == '__main__':
    sys.exit(main())
