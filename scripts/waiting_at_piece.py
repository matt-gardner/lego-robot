"""How often and how long a policy's hand rests at a proper grasp without closing. Only counts; saves no recordings.

usage: waiting_at_piece.py DATA ATTEMPTS OUT.json [--processes 4] [--evaluation]

Repeats each grasp attempt and looks every second camera frame: ``in_place`` (the hand rests at a grasp with the piece
between its open jaws) and ``around`` (the jaws would meet the piece if they closed here), both only while the jaws have not
been told to close within the next half second.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

from planner_takeover import EVERY, PATIENT_S, advance, decisions, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from other_targets import allowed
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick
from so101.trajectory_data import load_trajectory

LOOK = 2  # Camera frames.


def recording_folder(args, name):
    """Where the recording lies that an attempt began from. Starts made from evaluation sets are looked up there by pile and id."""
    if not name.startswith('..'):
        return args.data / 'trajectories' / name
    pile, trajectory = Path(name).parts[-2:]
    found = sorted(args.sets.glob(f'EVALUATION-ONLY-*/trajectories/{pile}/{trajectory}'))
    if not found:
        raise FileNotFoundError(f'no evaluation set has {pile}/{trajectory}')
    return found[0]


def count(job):
    args, attempt = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm, trajectory = planner.Arm(str(args.data / 'robot' / ROBOT)), load_trajectory(recording_folder(args, attempt['recording']), piles=args.data / 'piles', robots=args.data / 'robot')
        if not allowed(args.data, trajectory.doc, args.evaluation):
            raise ValueError('not a validation pile' if args.evaluation else 'not a training pile')
        start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        told, trial, runs = motion['requested_joint_targets_rad'], Slot().begin(start), dict(in_place=[], around=[])
        first, going, looks = start.late['tick'], dict(in_place=0, around=0), 0
        frames = [next_frame_tick(k) for k in range(10 ** 4) if first <= next_frame_tick(k) < len(told)][::LOOK]
        for tick in frames:
            if advance(trial, motion, tick):
                raise RuntimeError(f'the attempt does not repeat at tick {tick}')
            looks += 1
            open_still = not (told[tick:tick + round(EVERY / 30 / DT), 5] < continuation.SHUT).any() and not (told[max(first, tick - 50):tick + 1, 5] < continuation.SHUT).any()
            here = continuation.Continuation(trial, arm.site(trial.demo.recorder.q[-1]))
            around = open_still and trial.demo.target not in here.touches and here.surrounds()
            for name, holds in (('around', around), ('in_place', around and here.in_place())):
                if holds:
                    going[name] += 1
                elif going[name]:
                    runs[name].append(going[name])
                    going[name] = 0
        for name in runs:
            runs[name] = [round(n * LOOK / 30, 2) for n in runs[name] + [going[name]] * bool(going[name])]
        return dict(name=attempt['name'], pile=trajectory.doc['pile_id'], success=attempt.get('success'), weights=attempt.get('weights'), seconds=round((len(told) - first) * DT, 2), **runs)
    except Exception as error:
        return dict(name=attempt['name'], error=f'{type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--evaluation', action='store_true')
    parser.add_argument('--sets', type=Path, default=Path('/mnt/data/lego-planner-takeover/corrections'), help='where the evaluation sets lie')
    args = parser.parse_args()
    attempts = read_attempts(args.attempts)
    same = {row['attempt']: row.get('start') for row in map(json.loads, (args.attempts / 'attempts.jsonl').read_text().splitlines())}
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=20) as pool:
        rows = list(pool.imap_unordered(count, [(args, row) for row in attempts]))
    for row in rows:
        row['start'] = next((start for name, start in same.items() if row['name'].endswith(name)), None)  # Attempts of two weights from one start share it.
    args.out.write_text(json.dumps(sorted(rows, key=lambda row: row['name']), indent=1))
    good = [row for row in rows if 'error' not in row]
    print(len(rows), 'attempts;', len(rows) - len(good), 'not counted:', sorted({row['error'] for row in rows if 'error' in row})[:4])
    for name in ('in_place', 'around'):
        for least in (0., .5, 1.):
            some = [row for row in good if any(run > least for run in row[name])]
            print(f'{name} for more than {least} s: {len(some)} of {len(good)} attempts; of these failed {sum(not row["success"] for row in some)}, of the others {sum(not row["success"] for row in good if row not in some)} of {len(good) - len(some)}')
        runs = [run for row in good for run in row[name]]
        if runs:
            print('   lasting s, 50/90/100%:', np.percentile(runs, [50, 90, 100]).round(2).tolist())


if __name__ == '__main__':
    main()
