"""Run saved corrections again from their first tick with the recorder's own replay, which knows nothing of how they were made.

usage: check_continuations.py DATA OUT [--count 24] [--processes 8] [--seed 0]

For a random sample of OUT's recordings it prints how far the joints differ (0 means the file is one uninterrupted, repeatable
episode) and whether the recorder's unchanged check passes over the whole episode. That verdict may fail without fault for
another command than the recording's own, as what the arm touched before the planner took over then counts too.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.trajectory_data import load_trajectory


def work(job):
    data, folder = job
    recording = load_trajectory(folder, piles=data / 'piles', robots=data / 'robot').validate()
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 600.
    demo_recorder.engine(wheels=data / 'engine')
    success, report, apart = demo_recorder.replay(planner.Arm(str(data / 'robot' / ROBOT)), recording)
    entry = recording.doc['correction']
    return recording.command['phrase'], entry['differs'], entry['kind'], success, apart, str(folder), {key: value for key, value in report.items() if not success}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=24)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    folders = sorted(path.parent for path in (args.out / 'trajectories').glob('pile_*/traj_*/trajectory.json'))
    chosen = [folders[i] for i in np.random.default_rng(args.seed).permutation(len(folders))[:args.count]]
    seen = Counter()
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=1) as pool:
        for command, differs, kind, success, apart, folder, report in pool.imap_unordered(work, [(args.data, folder) for folder in chosen], chunksize=1):
            seen[command, differs, 'same joints' if apart == 0 else 'OTHER JOINTS', 'passes' if success else 'fails'] += 1
            if apart or not success:
                print(folder, command, differs, kind, apart, json.dumps(report, default=str), flush=True)
    for key, count in sorted(seen.items()):
        print(count, *key)


if __name__ == '__main__':
    sys.exit(main())
