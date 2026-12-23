"""Videos of policy trials: the wrist view the policy saw beside a table view, labelled with the outcome.

usage: render_policy_trials.py DATA TRIALS [--ids ID ...] [--every 2] [--samples 96]

TRIALS is the output folder of run_policy_trials.py. Every finished trial with saved motion gets
TRIALS/videos/ID.mp4 at real speed; existing ones are skipped. Boxes are drawn as in render_recordings.py.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from so101.control_model.dual_view_video import render_video
from so101.control_model.live_policy import LiveScene
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

SUCCESS, FAILURE, GREY = (90, 230, 90), (255, 110, 90), (170, 170, 170)


def outcome(row):
    if row.get('error'):
        return 'NOT FINISHED', FAILURE
    if row['success']:
        return 'SUCCESS', SUCCESS
    return f"FAILED: {row['failure']}, {row['furthest']}", FAILURE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('trials', type=Path)
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--every', type=int, default=2, help='use every Nth camera frame')
    parser.add_argument('--samples', type=int, default=96, help='samples per pixel of the table view')
    args = parser.parse_args()
    recordings = SftView(args.data / 'sft/revisions' / current(args.data / 'sft')).report['recordings']
    videos = args.trials / 'videos'
    videos.mkdir(exist_ok=True)
    for row in map(json.loads, (args.trials / 'results.jsonl').read_text().splitlines()):
        path, motion = videos / f"{row['id']}.mp4", args.trials / f"{row['id']}.npz"
        if path.exists() or not motion.exists() or args.ids and row['id'] not in args.ids:
            continue
        live = LiveScene(load_trajectory(args.data / 'trajectories' / recordings[row['id']]['trajectory']))
        with np.load(motion, allow_pickle=False) as saved:
            live.add(saved['body_poses_xyz_wxyz'], saved['arm_poses_xyz_wxyz'])
            render_video(live, path, every=args.every, samples=args.samples, notes=[outcome(row)], hold_s=1.5, time_s=saved['time_s'])
        print(path, flush=True)


if __name__ == '__main__':
    sys.exit(main())
