"""Grasps of several different pieces from exactly the same state, so that only the command tells them apart.

usage: other_targets.py DATA ATTEMPTS OUT [--others 3] [--states 3] [--processes 17] [--evaluation]

ATTEMPTS as for planner_takeover.py: attempts of a policy, or starts from recordings (shifted_starts.py --mixed). At up to
``--states`` moments of each, clearly different ones, the planner goes on to the attempt's own piece and to
``--others`` further ones, from the same joints and speed. States in which the hand holds something are left out.

OUT gets ``states/NAME.json`` with everything tried, ``all/`` with every grasp that worked and follows the rules of
so101.correction_selection, and ``set/`` with those of states where at least two pieces did. Recordings of one state have
the same ``correction.same_state.id``. Only training piles are accepted; with ``--evaluation`` only validation piles, and
each recording then says ``use: evaluation only``. Finished attempts are not repeated.
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time
import traceback
import zlib

from planner_takeover import PATIENT_S, TRY_S, Moment, advance, at_frames, decisions, keep_correction, read_attempts  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.correction_selection import SAME_HAND, choose, describe, near, worth_asking
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.other_targets import directions, in_reach, others_to_ask, retarget
from so101.policy_trial import next_frame_tick
from so101.sft_view import SftView, current
from so101.trajectory_data import load_trajectory

ROWS, MOST_SLOW = 50, 2  # Targets in a plan, and how many pieces may run out of time at one state.
DENSE, MOST_ASKED = 50, (8, 16)  # Pieces above which a pile is dense, and other pieces tried at one state in a sparse and in a dense one, where most have no room for the hand.


def out_of_time(asked):
    """Whether the physics was stopped for taking too long, which says nothing about the grasp."""
    return not asked['success'] and 'simulation too slow' in (asked['why'] or '')


def evaluation_piles(data):
    """Piles of the present validation set. Those kept for later sets stay untouched."""
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    return {key.split('/')[0] for key in report['validation_segments']} | set(report.get('validation_piles', {}))


def allowed(data, doc, evaluation):
    if evaluation:
        return doc['pile_id'] in evaluation_piles(data)
    names, hashes = reserved_piles(data)
    return doc['pile_id'] not in names and doc['pile_sha256'] not in hashes


def moments(hands, target, most):
    """Decisions to stop at: the first, hands low beside the piece, and the last that stands clearly elsewhere."""
    found = [0]
    for k in (*worth_asking(hands, target, most), *reversed(range(len(hands)))):
        if len(found) < most and not any(near(hands[k], hands[other], SAME_HAND) for other in found):
            found.append(k)
    return sorted(found)


def ask(arm, slot, moment, target, own, toward, tries, pressed=False, closing=False, make=continuation.Continuation):
    """Let the planner grasp ``target`` from ``moment``. Returns what it tried and the last continuation."""
    def begin():
        trial = slot.begin(moment)
        return trial if target == own else retarget(trial, target)
    done, demo_recorder.ATTEMPT_LIMIT = [], TRY_S
    for report, going in continuation.corrections(begin, toward, tries, pressed, closing, most=5, make=make):
        done.append(report)
    demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    return done, going


def judged(row, going, arm):
    """The row as so101.correction_selection describes it, from the motion in memory."""
    rows = going.recorder.observations[going.seen - 1:]
    kept = {f"site_{row['decision']}": np.array([arm.site(r[2])[:3] for r in rows]), f"phase_{row['decision']}": np.array([r[1] for r in rows]),
            f"joints_{row['decision']}": np.array([r[2] for r in rows[:1]], float), f"planner_{row['decision']}": at_frames(going.recorder.requested, row['tick']),
            f"applied_before_{row['decision']}": np.asarray(going.recorder.applied[row['tick'] - 1]),
            f"arm_poses_{row['decision']}": np.array([r[3] for r in rows[:1]], float)}
    return describe(dict(decisions=[row]), kept)


def study(args, arm, attempt):
    before = args.out / 'states' / f"{attempt['name']}.json"
    earlier = {(state['id'], asked['target']): asked for state in json.loads(before.read_text()) for asked in state.get('asked', ()) if not out_of_time(asked)} if before.exists() else {}
    trajectory = load_trajectory(args.data / 'trajectories' / attempt['recording'])
    if not allowed(args.data, trajectory.doc, args.evaluation):
        raise ValueError('not a validation pile' if args.evaluation else 'not a training pile')
    other_command = trajectory.command['phrase'] != 'grasp'
    if other_command:  # Only its state is of use here: the motion does not depend on what it was for.
        trajectory.command = dict(phrase='grasp', target_index=trajectory.command['target_index'], goal_xy=None)
    start = PreparedStart(arm, trajectory, attempt['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    first, slot, motion = start.late['tick'], Slot(), None
    if attempt.get('motion'):
        with np.load(attempt['motion'], allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        with np.load(attempt['plans'], allow_pickle=False) as file:
            taken = decisions(motion, {key: file[key] for key in ('time_s', 'plan_rad')}, first)
    else:
        taken = [(first, at_frames(trajectory['requested_joint_targets_rad'], first, ROWS) + start.late['joint_offset'])]
    state_name = attempt.get('state_id')  # A state shared with other sets keeps its name.
    trial, states = Slot().begin(start), []
    own, began = trial.demo.target, trial.demo.pose[:3]
    if attempt.get('move') or attempt.get('hold_frames'):  # The order goes on for a while (near_starts.py), and then the hand comes to rest.
        (tick, policy), recorder = taken[0], trial.demo.recorder
        first_order, shift, moved = recorder.request.copy(), np.asarray(attempt.get('move') or np.zeros(3), float), None
        while np.linalg.norm(shift) > .001 and moved is None:
            moved = continuation.move_hand(arm, first_order, shift)
            shift = shift if moved is not None else shift / 2  # As far as the arm reaches.
        ticks = round(np.linalg.norm(shift) / attempt['move_speed'] / DT) if moved is not None else 0
        for done in range(1, ticks + 1):
            trial._tick(np.r_[first_order[:5] + (moved - first_order[:5]) * done / ticks, first_order[5]])
        frame = round(len(recorder.requested) * DT * 30) + attempt.get('hold_frames', 0)
        while next_frame_tick(frame) < len(recorder.requested):
            frame += 1
        while len(recorder.requested) < next_frame_tick(frame):
            trial._tick(recorder.request)
        taken = [(len(recorder.requested), policy)]
    if (attempt.get('made') == 'made hovering' or attempt.get('untouched')) and (trial.demo.recorder.touched_piece or continuation.arm_touches(trial.demo.recorder.world)):
        return [dict(id=attempt['name'], skipped='touched a piece on the way')]
    wanted = moments([arm.site(motion['tick_joint_positions_rad'][tick]) for tick, _ in taken], began, args.states) if motion else [0]
    for number in wanted:
        tick, policy = taken[number]
        if motion and advance(trial, motion, tick):
            raise RuntimeError(f'the attempt does not repeat at tick {tick}')
        clock, recorder = time.time(), trial.demo.recorder
        number = attempt.get('decision', number)  # A start from a recording says which decision it is like.
        hand, state = arm.site(recorder.q[-1]), state_name or (f"{attempt['name']}-{number}" if motion else f"rec-{trajectory.doc['recording_id']}-{attempt['name']}-{tick}")
        if continuation.both_jaws_press(recorder) or trial.demo.pose[2] - began[2] > .002:
            states.append(dict(id=state, skipped='holds the piece'))
            continue
        moment, rng = Moment(trial), np.random.default_rng(zlib.crc32(state.encode()))
        poses = np.asarray(trial.demo.world.poses(), float)
        scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
        centres = [scene.centre(i) for i in range(len(poses))]
        after = bool(recorder.touched_piece) or tick > first and continuation.shut(np.asarray(recorder.requested[first:], float)) is not None
        stage = 'in contact' if continuation.arm_touches(recorder.world) else 'after a miss' if after else 'before contact'
        record = dict(id=state, speed_mm_s=float(np.linalg.norm(hand[:3] - arm.site(recorder.q[-26])[:3]) / .05 * 1e3), order_mm=float(np.linalg.norm(hand[:3] - arm.site(recorder.request)[:3]) * 1e3),
                      pile=trajectory.doc['pile_id'], pieces=len(poses), most_asked=MOST_ASKED[len(poses) > DENSE], tick=tick, decision=number, stage=stage, own=own, asked=[], start=attempt.get('start_kind') or attempt.get('moment'),
                      weights=bool(attempt.get('motion')), touches=len(continuation.arm_touches(recorder.world)))
        pixels, worked = planner.WristViewAside(arm, scene).seen(np.asarray(recorder.q[-1]), poses), []

        def one(target):
            known = earlier.get((state, target))
            if known:  # Asked before, and it did not run out of time.
                record['asked'].append(known)
                if 'saved' in known:
                    worked.append(target)
                return
            tries, going = ask(arm, slot, moment, target, trial.demo.target, hand, args.tries, make=continuation.Early if args.early else continuation.Continuation)
            last = tries[-1]
            row = dict(name=attempt['name'], decision=number, tick=tick, time_s=(tick - first) * DT, target=target, success=last['success'], kind=last['kind'], why=last['why'], tries=tries,
                       stage=stage, moved_mm=0.)
            record['asked'].append(dict(target=target, success=row['success'], kind=row['kind'], why=row['why'], centre=centres[target].tolist()))
            if not row['success']:
                return
            facts, = judged(row, going, arm)
            chosen, left = choose([facts])
            record['asked'][-1].update(moment=facts['moment'], beside=facts['beside'], over=facts['over'], side=facts['side'], reach=facts['reach'], rise=facts['rise'],
                                       left_out=None if chosen else next(why for why, n in left.items() if n))
            if not chosen:
                return
            more = dict(moment=facts['moment'], same_state=dict(id=state, original_target=own, target_pixels=pixels[target]), source_state='attempt' if motion else 'recording')
            if attempt.get('made'):
                more['made'] = attempt['made']
                if attempt['made'].startswith('near'):
                    more.update(still_s=round(attempt['hold_frames'] / 30, 2), order_ahead_mm=round(record['order_mm'], 1), pieces=len(poses))
            if args.evaluation:
                more['use'] = 'evaluation only'
            if not motion:
                more.update(state_repeats=True, policy_plan_rad=None, attempt=state)
            saved = keep_correction(args, attempt, trajectory, row, going, policy, first, target, more)
            record['asked'][-1].update(saved=saved, pixels=pixels[target])
            worked.append(target)

        one(own)
        if other_command and not worked:  # Its piece need not be one to grasp; the first that is takes its place.
            for i in sorted(rng.permutation(len(centres)), key=lambda i: not pixels[i])[:MOST_ASKED[0]]:
                if i != own and in_reach(centres[i]):
                    record['own'] = own = int(i)
                    one(own)
                    if worked:
                        break
        rays = directions(arm.site(recorder.q[-1], 'wrist_cam'), centres)
        for asked, target in enumerate(others_to_ask(centres, rays, pixels, own, others := [], rng, args.unseen) if worked else ()):  # A group needs the attempt's own piece.
            before = len(worked)
            one(target)
            if len(worked) > before:
                others.append(target)
            if len(others) == args.others or asked + 1 == MOST_ASKED[len(centres) > DENSE] or sum(map(out_of_time, record['asked'])) >= MOST_SLOW:
                break
        states.append(dict(record, seconds=time.time() - clock))
    return states


def could_ask_more(state):
    """Whether a finished state gave no group although its own piece worked, and was asked about fewer pieces than a dense pile allows."""
    good = [asked['target'] for asked in state.get('asked', ()) if 'saved' in asked]
    return good == [state.get('own')] and state.get('most_asked', MOST_ASKED[0]) < MOST_ASKED[1] and len(state['asked']) > MOST_ASKED[0]


def check(job):
    args, attempt = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        states = study(args, planner.Arm(str(args.data / 'robot' / ROBOT)), attempt)
        path = args.out / 'states' / f"{attempt['name']}.json"
        path.with_suffix('.partial').write_text(json.dumps(states))
        path.with_suffix('.partial').rename(path)
        return attempt['name'], ' '.join(state.get('skipped') or f"{sum('saved' in a for a in state['asked'])}/{len(state['asked'])}" for state in states)
    except Exception as error:
        (args.out / 'states' / f"{attempt['name']}.failed").write_text(traceback.format_exc())
        return attempt['name'], f'{type(error).__name__}: {error}'


def collect(out):
    """Fill ``set/`` anew with the states where at least two pieces worked, and count."""
    fresh, counts, together = out / '.set.partial', defaultdict(Counter), []
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir()
    piles, targets = set(), 0
    for path in sorted((out / 'states').glob('*.json')):
        for state in json.loads(path.read_text()):
            good = [asked for asked in state.get('asked', ()) if 'saved' in asked]
            if state.get('asked'):
                counts['pieces asked about at one state'][len(state['asked'])] += 1
            counts['asked'].update('worked' if 'saved' in a else a.get('left_out') or ('no plan' if a['why'].startswith('no plan') else 'ran out of time' if out_of_time(a) else 'failed in the engine') for a in state.get('asked', ()))
            if len(good) < 2:
                counts['states'][state.get('skipped') or f'only {len(good)} piece(s) worked'] += 1
                continue
            counts['states']['used'] += 1
            counts['start'][str(state['start'])] += 1
            counts['stage'][state['stage']] += 1
            counts['pieces from one state'][len(good)] += 1
            piles.add(state['pile'])
            targets += len(good)
            for asked in good:
                counts['kind'][asked['kind']] += 1
                counts['moment'][asked['moment']] += 1
                counts['in the wrist image'][asked['pixels'] > 0] += 1
                source = Path(asked['saved'])
                shutil.copytree(source, fresh / 'trajectories' / source.parent.name / source.name)
            spots = np.array([asked['centre'][:2] for asked in good])
            together += [float(np.linalg.norm(a - b) * 1e3) for i, a in enumerate(spots) for b in spots[:i]]
    shutil.rmtree(out / 'set', ignore_errors=True)
    fresh.rename(out / 'set')
    return dict(recordings=targets, piles=len(piles), failed_attempts=len(list((out / 'states').glob('*.failed'))), pieces_apart_mm=np.percentile(together, [5, 50, 95]).round().tolist() if together else None,
                **{name: {str(key): n for key, n in count.items()} for name, count in counts.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--others', type=int, default=3)
    parser.add_argument('--states', type=int, default=3)
    parser.add_argument('--processes', type=int, default=17)
    parser.add_argument('--tries', type=int, default=2)
    parser.add_argument('--unseen', type=int, default=1, help='further pieces of a group that may lie outside the wrist image')
    parser.add_argument('--evaluation', action='store_true')
    parser.add_argument('--early', action='store_true', help='hands that still move get going at once too (grasp_continuation.Early)')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--redo-slow', action='store_true', help='only states where a grasp ran out of time: ask for that one again, and go on from there')
    parser.add_argument('--ask-more', action='store_true', help='only finished states of dense piles that gave no group: ask about further pieces')
    parser.add_argument('--first', type=int, help='only the first so many starts')
    parser.add_argument('--count', action='store_true', help='only fill set/ and count what is there')
    args = parser.parse_args()
    args.corrections = args.out / 'all'
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    began, attempts = time.time(), [] if args.count else [row for row in read_attempts(args.attempts)[:args.first] if not args.only or row['name'] in args.only]
    if args.redo_slow or args.ask_more:
        names = {path.stem for path in (args.out / 'states').glob('*.json') if any(could_ask_more(state) if args.ask_more else any(map(out_of_time, state.get('asked', ()))) for state in json.loads(path.read_text()))}
        attempts = [row for row in attempts if row['name'] in names]
    else:
        attempts = [row for row in attempts if not any((args.out / 'states' / f"{row['name']}{end}").exists() for end in ('.json', '.failed'))]
    if attempts:
        with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
            for name, words in pool.imap_unordered(check, [(args, attempt) for attempt in attempts], chunksize=1):
                print(name, words, flush=True)
    report = dict(collect(args.out), this_run=dict(attempts=len(attempts), minutes=round((time.time() - began) / 60, 1), processes=args.processes))
    (args.out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    sys.exit(main())
