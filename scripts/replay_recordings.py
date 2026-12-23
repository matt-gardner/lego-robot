"""Replay saved recordings in the physics engine and compare the outcome with the recorded one.

usage: replay_recordings.py DATA OUTPUT.jsonl [--ids ID ...] [--each 5] [--time-limit SECONDS]

DATA is only read. Each recording is replayed twice: with every recorded joint target, which
must reproduce it exactly, and with targets at 30 a second, as a policy would send them.
Without --ids it takes validation recordings, --each per command, half of them on the piles
with the most pieces. Every replay appends one line to OUTPUT; finished ones are skipped, so
the same command resumes. No recording used here may enter training.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

COMMANDS = ('view', 'grasp', 'place', 'push')


def choose(recordings, each):
    """[(id, trajectory)]: per command, the most crowded piles and then the least crowded, one recording per pile where possible."""
    chosen = []
    for command in COMMANDS:
        own = sorted(((len(trajectory.parts), ident, trajectory) for ident, trajectory in recordings if trajectory.command['phrase'] == command),
                     key=lambda row: (-row[0], row[1]))
        crowded = own[:(each + 1) // 2]
        rest = own[len(crowded):]
        chosen += [row[1:] for row in crowded + rest[max(0, len(rest) - (each - len(crowded))):]]
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--ids', nargs='+')
    parser.add_argument('--each', type=int, default=5)
    parser.add_argument('--time-limit', type=float, default=float('inf'), help='physics seconds before a replay is given up')
    args = parser.parse_args()
    report = SftView(args.data / 'sft/revisions' / current(args.data / 'sft')).report
    held = {report['segments'][key]['trajectory'] for key in report['validation_segments']}
    recordings, folders = [], {}
    for ident, row in sorted(report['recordings'].items()):
        if row['trajectory'] in held and (not args.ids or ident in args.ids):
            folders[ident] = args.data / 'trajectories' / row['trajectory']
            trajectory = load_trajectory(folders[ident])
            if (trajectory.doc.get('engine') or {}).get('native_sha256') in demo_recorder.ENGINES and 'tick_joint_positions_rad' in trajectory:
                recordings.append((ident, trajectory))
    if args.ids:
        if missing := set(args.ids) - {ident for ident, _ in recordings}:
            raise SystemExit(f'not validation recordings of a known engine: {sorted(missing)}')
        chosen = recordings
    else:
        chosen = choose(recordings, args.each)
    done = {(row['id'], row['targets']) for row in map(json.loads, args.output.read_text().splitlines())} if args.output.exists() else set()
    print('replaying', [ident for ident, _ in chosen], flush=True)
    groups = {}
    for ident, trajectory in chosen:
        engine = {name: trajectory.doc['engine'][name] for name in ('native_sha256', 'settings')}
        groups.setdefault(json.dumps(engine, sort_keys=True), []).append((ident, folders[ident]))
    for engine, group in groups.items():  # A process keeps one engine build and its settings.
        process = multiprocessing.get_context('spawn').Process(target=replay_group, args=(
            json.loads(engine), args.data / 'engine', group, args.data / 'robot' / f"robot-{report['robot_sha256']}.json", args.output, done, args.time_limit))
        process.start()
        process.join()
        if process.exitcode:
            return process.exitcode


def replay_group(engine, wheels, group, robot, output_path, done, time_limit):
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = time_limit
    demo_recorder.engine(engine, wheels)
    arm = planner.Arm(str(robot))
    with output_path.open('a') as output:
        for ident, folder in group:
            trajectory = load_trajectory(folder)
            for targets in ('every tick', '30 per second'):
                if (ident, targets) in done:
                    continue
                started = time.time()
                row = dict(id=ident, targets=targets, command=trajectory.command['phrase'], pieces=len(trajectory.parts), recorded_success=trajectory.doc['success'], recorded=trajectory.doc['outcome'])
                try:
                    success, measured, error = demo_recorder.replay(arm, trajectory, policy_rate=targets != 'every tick')
                    row.update(success=success, measured=measured, largest_joint_error_deg=error * 57.29578)
                except demo_recorder.Failed as error:
                    row.update(success=False, failure=str(error))
                row['seconds'] = round(time.time() - started)
                output.write(json.dumps(row, default=float) + '\n')
                output.flush()
                print(json.dumps(row, default=float), flush=True)


if __name__ == '__main__':
    sys.exit(main())
