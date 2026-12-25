"""Whether simply closing the jaws and lifting would have grasped the piece, at each moment of a policy's attempt near it.

usage: closing_there.py DATA ATTEMPTS TURNED.json OUT.json [--processes 8]

TURNED is the output of turned_near_piece.py for the same attempts. Each attempt is repeated in the engine; every half second
at which TURNED found the hand near the piece with open jaws, a copy closes where it stands, lifts, holds and is judged by
the usual check (the planner's "carry on"). Only counts: nothing is saved as a recording, so evaluation attempts may be studied.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

from planner_takeover import PATIENT_S, TRY_S, Moment, advance, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder


def study(job):
    args, attempt, looks = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        trajectory = load_trajectory(recording_folder(args, attempt['recording']), piles=args.data / 'piles', robots=args.data / 'robot')
        start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        trial, slot, first, tried = Slot().begin(start), Slot(), start.late['tick'], []
        for look in looks:
            tick = first + round(look['s'] / DT)
            if tick >= len(motion['requested_joint_targets_rad']):
                continue
            if advance(trial, motion, tick):
                raise RuntimeError(f'the attempt does not repeat at tick {tick}')
            hand = arm.site(trial.demo.recorder.q[-1])
            pressed = continuation.both_jaws_press(trial.demo.recorder)
            demo_recorder.ATTEMPT_LIMIT = TRY_S
            report = continuation.Continuation(slot.begin(Moment(trial)), hand, pressed).run('carry on')
            demo_recorder.ATTEMPT_LIMIT = PATIENT_S
            tried.append(dict(s=look['s'], turn=look['turn'], flat_mm=look['flat_mm'], mm=look['mm'], works=bool(report['success']), why=report['why']))
        return dict(name=attempt['name'], pile=trajectory.doc['pile_id'], success=attempt['success'], start_kind=attempt['start_kind'], tried=tried)
    except Exception as error:
        return dict(name=attempt['name'], error=f'{type(error).__name__}: {error}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('turned', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--sets', type=Path, default=Path('/mnt/data/lego-planner-takeover/corrections'))
    parser.add_argument('--most', type=int)
    args = parser.parse_args()
    found, jobs = {row['name']: row for row in json.loads(args.turned.read_text())}, []
    for attempt in read_attempts(args.attempts):
        if 'whole' not in attempt['start_kind'] and 'rest' not in attempt['start_kind']:
            continue
        jobs.append((args, attempt, [look for look in found[attempt['name']].get('looks', []) if look['open'] and 'turn' in look]))
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        rows = sorted(pool.imap_unordered(study, jobs[:args.most], chunksize=1), key=lambda row: row['name'])
    args.out.write_text(json.dumps(rows, indent=1))
    good = [row for row in rows if 'error' not in row]
    print(args.attempts.name, len(rows), 'from rest;', len(rows) - len(good), 'not studied', sorted({row['error'] for row in rows if 'error' in row})[:3])
    print('  closing would have worked at some moment in', sum(any(t['works'] for t in row['tried']) for row in good), '; succeeded themselves', sum(row['success'] for row in good))


if __name__ == '__main__':
    main()
