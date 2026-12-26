"""States with the hand in place at its grasp and the jaws open, where the right answer is to close at once.

usage: close_now.py DATA OUT [--from-recordings N] [--attempts FOLDER] [--processes 4] [--seed 1] [--evaluation]

From recordings: N training piles, one ordinary grasp each: up to 0.2 s before its jaws begin to close, the hand moved 0 to
4 mm sideways and turned up to 4 degrees, has stood still for 0.5 to 3 s; in every second pile also without standing still.
From a policy's attempts: up to two decisions of each at which the hand was in place but the policy did not close.

A state is dropped, and counted, where the arm touches the piece already (brushing others is usual), the jaws would not meet it, or closing at once
fails. OUT gets ``trajectories/`` in the format of the other corrections, with ``correction.made`` and ``still_s``, and
``states/`` with what became of each. Finished ones are not repeated.
"""
import argparse
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import EVERY, PATIENT_S, ROWS, Moment, advance, at_frames, decisions, keep_correction, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from other_targets import allowed, evaluation_piles, judged
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.correction_selection import SAME_HAND, choose, near
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick, start_tick
from so101.trajectory_data import load_trajectory

LAST_S, SIDEWAYS, TURN, STILL_FRAMES, MOST = .2, .004, math.radians(4), (15, 90), 2  # Seconds before closing, metres, radians, camera frames, states from one attempt.

NARROWER = .12  # Radians. Recorded jaws come down .08 or .15 wider than the piece.


def starts(args, arm):
    """The list of states to make from recordings."""
    rng = np.random.default_rng(args.seed)
    used = {json.loads(path.read_text())['correction']['recording'] for folder in args.without for path in folder.glob('trajectories/*/traj_*/trajectory.json')}
    names = {path.name for path in (args.data / 'trajectories').glob('pile_*')} - evaluation_piles(args.data) if args.evaluation else reserved_piles(args.data)[0]
    folders, found, piles = sorted(path for path in (args.data / 'trajectories').glob('pile_*') if path.name not in names), [], 0
    for i in rng.permutation(len(folders)):
        docs = [(path.parent, json.loads(path.read_bytes())) for path in sorted(folders[i].glob('traj_*/trajectory.json'))]
        docs = [path for path, doc in docs if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == arm.robot.sha256 and 'engine' in doc and f'{path.parent.name}/{path.name}' not in used]
        if not docs:
            continue
        for path in [docs[k] for k in rng.permutation(len(docs))[:args.each]]:
            recording, moment = load_trajectory(path), -float(rng.uniform(0., LAST_S))
            piles += 1
            for still in (int(rng.integers(*STILL_FRAMES, endpoint=True)), 0)[:1 + piles % 2]:
                joints = recording['requested_joint_targets_rad'][start_tick(recording, 'close', moment) - 1]
                shift, angle = rng.uniform(0, SIDEWAYS), rng.uniform(0, 2 * math.pi)
                moved = continuation.move_hand(arm, joints, (math.cos(angle) * shift, math.sin(angle) * shift, 0.))
                if moved is None:
                    continue
                offset = np.r_[moved - joints[:5], 0.]
                offset[4] += rng.uniform(-TURN, TURN)
                offset[5] = -rng.uniform(0., NARROWER) * (rng.random() < .4)  # Some jaws are half closed already.
                found.append(dict(name=f"{folders[i].name}-{path.name[5:13] + '-' if args.each > 1 else ''}{'still' if still else 'now'}", recording=f'{path.parent.name}/{path.name}', shift_mm=shift * 1e3, motion=None, hold_frames=still, decision=2,
                                  late=dict(phase='close', offset_s=moment, occurrence=0, joint_offset=offset.tolist())))
        if len({row['recording'] for row in found}) == args.from_recordings:
            break
    return found


def study(args, arm, attempt):
    trajectory = load_trajectory(args.data / 'trajectories' / attempt['recording'])
    if not allowed(args.data, trajectory.doc, args.evaluation):
        raise ValueError('not a validation pile' if args.evaluation else 'not a training pile')
    start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    first, motion = start.late['tick'], None
    if attempt.get('motion'):
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        with np.load(attempt['plans'], allow_pickle=False) as file:
            taken = decisions(motion, {key: file[key] for key in ('time_s', 'plan_rad')}, first)
    else:
        taken = [(first, at_frames(trajectory['requested_joint_targets_rad'], first, ROWS))]
    trial, rows, hands = Slot().begin(start), [], []
    recorder = trial.demo.recorder
    if attempt.get('hold_frames'):
        while len(recorder.requested) < next_frame_tick(round(first * DT * 30) + attempt['hold_frames']):
            trial._tick(recorder.request)
        taken = [(len(recorder.requested), taken[0][1])]
    for number, (tick, policy) in enumerate(taken):
        if len(hands) == MOST:
            break
        if motion:
            if advance(trial, motion, tick):
                raise RuntimeError(f'the attempt does not repeat at tick {tick}')
            if continuation.shut(policy[:EVERY + 1]) is not None:
                continue  # It closes by itself.
        hand = arm.site(recorder.q[-1])
        going = continuation.Continuation(trial, hand)
        # Of attempts the hand must rest at a grasp. Those made from recordings do, and are up to 4 mm beside it.
        why = 'touches the piece' if trial.demo.target in going.touches else 'holds the piece' if continuation.both_jaws_press(recorder) else 'jaws would not meet the piece' if not going.surrounds() else 'not at a grasp' if motion and not going.in_place() else None
        if why is None and any(near(hand, other, SAME_HAND) for other in hands):
            why = 'like the one before'
        if why:
            rows.append(dict(decision=number, dropped=why))
            continue
        moment, slot = Moment(trial), Slot()
        demo_recorder.ATTEMPT_LIMIT = args.try_seconds
        report, going = next(continuation.corrections(lambda: slot.begin(moment), hand, 1, closing=True, most=1))
        demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        number = attempt.get('decision', number)
        row = dict(name=attempt['name'], decision=number, tick=tick, time_s=(tick - first) * DT, success=report['success'], kind=report['kind'], why=report['why'], tries=[report], stage='before contact', moved_mm=0.)
        if not report['success'] or report['kind'] != 'carry on':
            rows.append(dict(decision=number, dropped='closing at once fails: ' + str(report['why'])))
            continue
        chosen, left = choose(judged(row, going, arm))
        if not chosen:
            rows.append(dict(decision=number, dropped=next(why for why, n in left.items() if n)))
            continue
        hands.append(hand)
        told = np.asarray(recorder.requested, float)[:, :5]
        moving = np.flatnonzero(np.abs(told - told[-1]).max(1) > 1e-3)
        still = (len(told) - 1 - moving[-1]) * DT if len(moving) else len(told) * DT
        more = dict(moment='close and lift', still_s=round(float(still), 3), made='attempt, in place' if motion else 'in place, still' if attempt['hold_frames'] else 'in place',
                    source_state='attempt' if motion else 'recording', state_repeats=True, pieces=len(trial.demo.scene.parts))
        if not motion:
            more.update(policy_plan_rad=None, shift_mm=attempt['shift_mm'])
        if args.evaluation:
            more['use'] = 'evaluation only'
        saved = keep_correction(args, attempt, trajectory, row, going, policy, first, more=more)
        rows.append(dict(decision=number, saved=saved, still_s=more['still_s'], made=more['made'], pile=trajectory.doc['pile_id']))
    return rows


def check(job):
    args, attempt = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        rows = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), attempt)
        path = args.out / 'states' / f"{attempt['name']}.json"
        path.with_suffix('.partial').write_text(json.dumps(rows))
        path.with_suffix('.partial').rename(path)
        return attempt['name'], ', '.join(row.get('dropped', 'saved') for row in rows)
    except Exception as error:
        (args.out / 'states' / f"{attempt['name']}.failed").write_text(traceback.format_exc())
        return attempt['name'], f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--from-recordings', type=int, default=0, metavar='PILES')
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--each', type=int, default=1, help='grasps from one pile')
    parser.add_argument('--without', type=Path, nargs='*', default=[], help='earlier sets whose recordings are left out')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--try-seconds', type=float, default=120.)
    parser.add_argument('--evaluation', action='store_true')
    args = parser.parse_args()
    args.corrections = args.out
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    jobs = [row for folder in args.attempts for row in read_attempts(folder)]
    if args.from_recordings:
        demo_recorder.engine(wheels=args.data / 'engine')
        jobs += starts(args, planner.Arm(str(args.data / 'robot' / ROBOT)))
    todo = [(args, row) for row in jobs if not any((args.out / 'states' / f"{row['name']}{end}").exists() for end in ('.json', '.failed'))]
    print(len(jobs), 'starts or attempts,', len(todo), 'to do', flush=True)
    if todo:
        with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=20) as pool:
            for name, line in pool.imap_unordered(check, todo):
                print(name, line, flush=True)
    rows = [row for path in sorted((args.out / 'states').glob('*.json')) for row in json.loads(path.read_text())]
    saved = [row for row in rows if 'saved' in row]
    report = dict(saved=len(saved), piles=len({row['pile'] for row in saved}), made=Counter(row['made'] for row in saved), dropped=Counter(row['dropped'] for row in rows if 'dropped' in row),
                  still_s=np.percentile([row['still_s'] for row in saved], [0, 25, 50, 75, 100]).round(2).tolist() if saved else None, errors=len(list((args.out / 'states').glob('*.failed'))))
    (args.out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
