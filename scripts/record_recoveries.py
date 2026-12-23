"""Let the planner finish what a policy started: one or two recordings from each saved policy trial.

usage: record_recoveries.py DATA TRIALS LOG --starts STARTS.json --policy POLICY.json [--save] [--ids ID ...] [--seed 0]

TRIALS holds one ``ID.npz`` per trial, and STARTS.json names the recording each one started from. POLICY.json
identifies the policy, for example its weights' checksum and box format, and is stored with every recording. Every
attempt and refusal is a line in LOG. Without --save nothing else is written, which is the only way to use trials on
piles held out for validation. A process runs one engine build and setting; trials of others are left for another run.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np

from collect_trajectories import reserved_piles
from so101 import arm_planner as planner
from so101 import recovery
from so101.demo_recorder import EngineSettings, engine
from so101.sft_view import next_validation_piles
from so101.trajectory_data import load_trajectory, save_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('trials', type=Path)
    parser.add_argument('log', type=Path)
    parser.add_argument('--starts', type=Path, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--save', action='store_true', help='add successes to the dataset')
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    starts = {row['id']: row['trajectory'] for row in json.loads(args.starts.read_text())['starts']}
    held = (reserved_piles(args.data)[0] | set(next_validation_piles(args.data / 'sft'))) if args.save else set()
    counts, arm = Counter(), None
    for path in sorted(args.trials.glob('*.npz')):
        name = path.stem
        if args.ids and name not in args.ids:
            continue
        start = load_trajectory(args.data / 'trajectories' / starts[name])
        command, target = start.command['phrase'], start.command['target_index']
        if start.doc['pile_id'] in held:
            raise SystemExit(f'{name} is on a pile held out for validation')
        try:
            engine(start.doc['engine'], args.data / 'engine')
        except EngineSettings:
            counts['other engine'] += 1
            continue
        if arm is None:
            arm = planner.Arm(str(args.data / 'robot' / f"robot-{start.doc['robot_sha256']}.json"))
        with np.load(path) as file:
            rollout = {key: file[key] for key in file.files}
        rng = np.random.default_rng([args.seed, zlib.crc32(name.encode())])
        gaps = recovery.grip_gaps(arm, rollout, planner.surface_points(start.pile.part_bytes[target]), target)
        first = int(np.flatnonzero(rollout['phase'] != 'settle')[0])
        moments = recovery.handovers(gaps, rollout['body_poses_xyz_wxyz'][:, target, :3], rollout['time_s'], first, rng)
        for observation, kind in moments:
            began = time.time()
            row = dict(id=name, command=command, pieces=len(start.pile.part_bytes), kind=kind, handover_s=float(rollout['time_s'][observation]), gap_mm=float(gaps[observation] * 1e3))
            try:
                doc, channels, report = recovery.recover(arm, start, rollout, observation, kind, policy, rng)
            except recovery.Refused as error:
                row.update(success=None, refused=str(error))
            else:
                row.update(success=doc['success'], outcome=report, takeover=doc['takeover'], finished_s=float(channels['time_s'][-1]))
                if args.save and doc['success']:
                    row.update(folder=str(save_trajectory(args.data / 'trajectories', doc, channels)))
            row.update(seconds=time.time() - began)
            counts[command, 'refused' if row['success'] is None else 'success' if row['success'] else 'failure'] += 1
            with args.log.open('a') as file:
                file.write(json.dumps(row, default=float) + '\n')
        if not moments:
            counts[command, 'no moment'] += 1
    print(dict(counts))


if __name__ == '__main__':
    sys.exit(main())
