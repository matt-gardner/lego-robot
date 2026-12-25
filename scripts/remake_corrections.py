"""The same corrections again with the planner as it is now: same states, same pieces, one new recording for each old one.

usage: remake_corrections.py DATA OLD_SET OUT [--processes 14] [--tries 2] [--evaluation] [--only-list] [--first N]

Repeats every old recording up to its ``decision_tick``, from where the planner goes on for the same piece. Those that
already close and lift, or already have the shape of recordings, are kept. OLD_SET is only read.

OUT gets ``trajectories/`` in the format of the old set, each with ``correction.replaces``, the old recording's id;
``states/`` with what was tried; and ``replacements.json``: ``{old id: {"new": id} or {"kept": why} or {"none": why}}``.
``kept``: the old one stays right. ``none``: no grasp of the new kind worked or may be used. Run it again after an
interruption: finished states are not repeated.
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import PATIENT_S, Moment, advance, keep_correction  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from other_targets import allowed, ask, judged
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.correction_selection import choose
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.trajectory_data import load_trajectory


def state_of(doc):
    """What tells one state of a set from another: recordings that share it are done together."""
    correction = doc['correction']
    return (correction.get('same_state') or {}).get('id') or f"{correction['attempt']}-{correction['decision']}"


def remake(args, arm, folders):
    """``{old id: what became of it}`` for the old recordings of one state."""
    docs = [json.loads((folder / 'trajectory.json').read_text()) for folder in folders]
    correction = docs[0]['correction']
    trajectory = load_trajectory(args.data / 'trajectories' / correction['recording'])
    if not allowed(args.data, trajectory.doc, args.evaluation):
        raise ValueError('not a validation pile' if args.evaluation else 'not a training pile')
    if trajectory.command['phrase'] != 'grasp':
        trajectory.command = dict(phrase='grasp', target_index=trajectory.command['target_index'], goal_xy=None)
    start = PreparedStart(arm, trajectory, correction['late'], build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    tick, first, found = correction['decision_tick'], start.late['tick'], {}
    with np.load(folders[0] / 'motion.npz', allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    trial = Slot().begin(start)
    off = advance(trial, motion, tick)
    if off:
        raise RuntimeError(f'the old recording does not repeat: {off} rad at tick {tick}')
    moment, slot, recorder = Moment(trial), Slot(), trial.demo.recorder
    hand, poses, touches = arm.site(recorder.q[-1]), np.asarray(trial.demo.world.poses(), float), continuation.arm_touches(recorder.world)
    clouds = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls).clouds
    for folder, doc in zip(folders, docs):
        old, target, correction = doc['trajectory_id'], doc['command']['target_index'], doc['correction']
        if args.ids and old not in args.ids:
            continue
        if args.low_only and not continuation.low_beside(hand, clouds[target]):
            continue
        if correction['decision_tick'] != tick:
            raise ValueError('recordings of one state begin at different ticks')
        shut = correction['kind'] == 'carry on' and recorder.request[5] < planner.CLOSED + .02  # Told to close all the way already: it must lift, not close again.
        if not args.ids and not shut and args.standing_only and (np.linalg.norm(hand[:3] - arm.site(recorder.q[-min(len(recorder.q), round(.05 / DT))])[:3]) / .05 >= continuation.IN_PLACE[3] or not continuation.low_beside(hand, clouds[target])):
            found[old] = dict(kept='the hand is moving, or not low beside the piece')
            continue
        if not args.ids and not shut and (touches and args.skip_touching or correction['kind'] in ('carry on', 'as recorded') or args.far_only and continuation.low_beside(hand, clouds[target])):
            found[old] = dict(kept='closes and lifts already' if correction['kind'] == 'carry on' else 'already in the shape of recordings' if correction['kind'] == 'as recorded' else 'the hand touches something' if touches else 'the hand is low beside the piece')
            continue
        pressed = continuation.both_jaws_press(recorder)
        if args.early and (touches or shut or correction['kind'] == 'carry on'):
            found[old] = dict(kept='closes and lifts already' if not touches else 'the hand touches something')
            continue
        if pressed and not shut and not args.ids:
            found[old] = dict(kept='both jaws press on the piece')
            continue
        plan = correction.get('policy_plan_rad')
        toward = hand if plan is None else continuation.aim(arm, np.clip(plan, trial.limits[:, 0], trial.limits[:, 1]))
        tries, going = ask(arm, slot, moment, target, trial.demo.target, toward, args.tries, pressed, shut, continuation.Early if args.early else continuation.Continuation)
        last = tries[-1]
        if shut and last['kind'] != 'carry on':
            found[old] = dict(kept='closes and lifts; lifting at once does not work')
            continue
        row = dict(name=correction['attempt'], decision=correction['decision'], tick=tick, time_s=(tick - first) * DT, target=target, success=last['success'], kind=last['kind'], why=last['why'], tries=tries,
                   stage='before contact', moved_mm=0.)
        if not row['success']:
            found[old] = dict(none=row['why'])
            continue
        chosen, left = choose(judged(row, going, arm))
        if not chosen:
            found[old] = dict(none=next(why for why, n in left.items() if n))
            continue
        same = {key: correction[key] for key in ('moment', 'same_state', 'source_state', 'made', 'use', 'state_repeats', 'policy_plan_rad') if key in correction}
        attempt = dict(name=correction['attempt'], recording=correction['recording'], late=correction['late'], weights=correction['weights'], motion=True)
        saved = Path(keep_correction(args, attempt, trajectory, row, going, np.zeros(0), first, target, dict(same, replaces=old)))
        with np.load(saved / 'motion.npz', allow_pickle=False) as file:
            if any(not np.array_equal(file[key][:tick], motion[key][:tick]) for key in motion):
                raise RuntimeError('the new recording does not begin as the old one')
        found[old] = dict(new=saved.name)
    return found


def check(job):
    args, name, folders = job
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        found = remake(args, planner.Arm(str(args.data / 'robot' / ROBOT)), folders)
        path = args.out / 'states' / f'{name}.json'
        path.with_suffix('.partial').write_text(json.dumps(found))
        path.with_suffix('.partial').rename(path)
        (args.out / 'states' / f'{name}.failed').unlink(missing_ok=True)
        return name, ' '.join(next(iter(row)) for row in found.values())
    except Exception as error:
        (args.out / 'states' / f'{name}.failed').write_text(traceback.format_exc())
        return name, f'{type(error).__name__}: {error}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('old', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--processes', type=int, default=14)
    parser.add_argument('--tries', type=int, default=2)
    parser.add_argument('--first', type=int, help='only so many states, spread over the set')
    parser.add_argument('--standing-only', action='store_true', help='keep the old ones of all hands but those that stand low beside the piece')
    parser.add_argument('--far-only', action='store_true', help='keep the old ones of hands low beside the piece')
    parser.add_argument('--low-only', action='store_true', help='only states of hands low beside the piece, for a trial')
    parser.add_argument('--skip-touching', action='store_true', help='keep the old ones of hands that touch something')
    parser.add_argument('--ids', type=lambda path: set(json.loads(Path(path).read_text())), help='a JSON list of old ids: do these and no others, whatever their kind')
    parser.add_argument('--early', action='store_true', help='hands that still move get going at once too (grasp_continuation.Early); with --ids: those of moving hands')
    parser.add_argument('--evaluation', action='store_true')
    parser.add_argument('--only-list', action='store_true', help='only write replacements.json from what is there')
    args = parser.parse_args()
    args.corrections = args.out
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    states = defaultdict(list)
    for path in sorted((args.old / 'trajectories').glob('*/traj_*/trajectory.json')):
        if args.ids and path.parent.name not in args.ids:
            continue
        states[state_of(json.loads(path.read_text()))].append(path.parent)
    names = sorted(states)
    if args.first:
        names = names[::max(1, len(names) // args.first)][:args.first]
    jobs = [] if args.only_list else [(args, name, states[name]) for name in names if not (args.out / 'states' / f'{name}.json').exists()]
    print(f'{len(states)} states, {sum(map(len, states.values()))} recordings; {len(jobs)} states to do', flush=True)
    if jobs:
        with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=20) as pool:
            for name, line in pool.imap_unordered(check, jobs):
                print(name, line, flush=True)
    found = {}
    for path in sorted((args.out / 'states').glob('*.json')):
        found.update(json.loads(path.read_text()))
    (args.out / 'replacements.json').write_text(json.dumps(found, indent=1))
    print(Counter(next(iter(row)) for row in found.values()), Counter(row['none'] for row in found.values() if 'none' in row).most_common(8), 'errors:', len(list((args.out / 'states').glob('*.failed'))))


if __name__ == '__main__':
    main()
