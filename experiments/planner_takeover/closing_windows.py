"""How long the hand still waits before it closes, in the training windows of a collection of corrections, by set. usage: closing_windows.py DATA COLLECTION_ROOT OUT.json [--old 400] [--processes 2]

Grasps and places, only up to the first closing after the planner took over. No simulation. All recordings of the named newest sets that are not older than the base, and ``--old`` drawn ones of the rest per moment.
Per recording at the decision, and every 1/30 s after it: rows until the jaws are told to shut, and the hand against where THIS recording closes (level, high in mm, turn in degrees). A window is 50 rows (1.67 s); one that shuts later
than that never says "close". "Ready": within 4 mm level, 4 mm high and 10 degrees.
"""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path

import place_error
import numpy as np

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping
from turned_near_piece import between, closing_way

ROW = 1 / 30 / .002
HOST = '/Volumes/App Storage/lego-robot/planner/'


def one(job):
    folder = Path(job['folder'])
    if folder.is_symlink():  # Links are made on the host, whose folders have other names here.
        folder = Path(os.readlink(folder).replace(HOST, str(place_error.DATA.parent) + '/'))
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        told, joints = file['requested_joint_targets_rad'].astype(float), file['tick_joint_positions_rad'].astype(float)
    begin, arm = doc['correction']['decision_tick'], place_error.ARM
    shut = told[begin:, 5] < grasping.SHUT
    opened = np.flatnonzero(~shut)
    if not len(opened) or not shut[opened[0]:].any():
        return dict(job, closes=None)
    close = begin + int(opened[0]) + int(np.argmax(shut[opened[0]:]))
    end = arm.site(joints[close])
    way, looks = closing_way(planner.rotation(end[3:])), []
    for tick in np.arange(begin, close + 1, ROW).round().astype(int):
        hand = arm.site(joints[tick])
        looks.append([round((close - tick) / ROW), round(float(np.linalg.norm(hand[:2] - end[:2]) * 1e3), 1), round(float((hand[2] - end[2]) * 1e3), 1), round(math.degrees(between(closing_way(planner.rotation(hand[3:])), way)), 1)])
    return dict(job, closes=looks[0][0], shut_at_start=bool(shut[0]), made=doc['correction'].get('made'), looks=looks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--old', type=int, default=400)
    parser.add_argument('--processes', type=int, default=2)
    args = parser.parse_args()
    report = json.loads((args.root / 'sft/revisions' / json.loads((args.root / 'sft/CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
    groups, rng = {}, np.random.default_rng(1)
    for key, entry in report['corrections'].items():
        row = report['recordings'][key]
        if row['command'] in ('grasp', 'place'):
            groups.setdefault((str(entry.get('newest')), row['command'], entry['moment']), []).append(dict(id=key, set=str(entry.get('newest')), command=row['command'], moment=entry['moment'], folder=str(args.root / 'trajectories' / row['trajectory'])))
    for name, some in sorted(groups.items()):
        print(*name, len(some), flush=True)
    jobs = [some[i] for some in groups.values() for i in sorted(rng.permutation(len(some))[:args.old])]
    print(len(jobs), 'recordings to read', flush=True)
    if args.processes:
        with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
            args.out.write_text(json.dumps(pool.map(one, jobs, chunksize=10)))


if __name__ == '__main__':
    main()
