"""A fixed test for policies on piles that nothing was trained on: grasps and places that the planner can do, half from rest, half shortly before the jaws close.

usage: test_starts.py DATA OUT PILES.txt [--grasps 9] [--places 3] [--seed 1] [--processes 8]

PILES.txt names reserved piles that have at least one recording. From the settled moment of that recording the planner grasps and places pieces of its own choice;
what the recorder's check accepts is saved in OUT/answers, marked "evaluation only". A start is a moment of such a recording:
  whole   at rest, the pile just settled;
  late    1.5 to 2.5 s before the jaws close;
  beside  the same, but the hand is first carried 10 to 20 mm aside, and the planner goes on from there. So these, too, have a recording that succeeds from exactly that hand.
OUT/data is a data folder with links for scripts/serve_episodes.py --mode evaluation, OUT/drawn.json the list for prove_starts.py --evaluation. Everything follows from --seed.
Never train on any of it, and never correct attempts that were played on it.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np

import continue_commands as driver
from collect_trajectories import ROBOT, reserved_piles
from planner_starts import link, moment
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.grasp_continuation import move_hand
from so101.policy_trial import PolicyTrial, start_tick
from so101.trajectory_data import load_trajectory

BEFORE_S, BESIDE = (1.5, 2.5), (.010, .020)  # Seconds before the jaws close; metres.
LONGEST_S = dict(grasp=1500., place=1200.)  # For one pile. In a pile of a hundred pieces one in ten can be reached from rest, so all are tried until there are enough.
KINDS = 'whole', 'late', 'whole', 'beside'  # In turn, so that half begin at rest.
USE = 'evaluation only'


def pieces_for(scene, command, rng):
    """``[(command, piece, goal, how it differs)]``: all pieces within reach, each once, in the order in which recordings choose them."""
    found = []
    for piece in planner.target_order(scene.clouds, command, rng):
        if not driver.WITHIN[0] < np.hypot(*scene.centre(piece)[:2]) < driver.WITHIN[1]:
            continue
        goals = continuation.places_free(scene, piece, 'place', rng, 1, None) if command == 'place' else [None]
        found += [(command, int(piece), None if goal is None else [float(v) for v in goal], 'other target') for goal in goals[:1]]
    return found


def ask(args, arm, recording, late, choices, rng, made):
    """Let the planner answer ``choices`` from this moment of ``recording``. Returns ``explore``'s rows."""
    trial = PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    tick, name = len(trial.demo.recorder.requested), f"{recording.doc['pile_id']}/{recording.doc['trajectory_id']}"

    def repeats(again):
        for _ in range(100):
            trial._tick(trial.demo.recorder.request)
            again._tick(again.demo.recorder.request)
        return np.array_equal(trial.demo.recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
    state = dict(id=f"{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} {late}'.encode()).hexdigest()[:10]}", recording=name, late=late, tick=tick, policy_from_tick=tick, shift_mm=0., seed=args.seed,
                 weights=dict(name='recording'), source_state='recording', made=made, asked=[(None, choice) for choice in choices])
    return driver.explore(args, arm, recording, trial, state, np.repeat(trial.demo.recorder.request[None], 50, 0), repeats, rng)['rows']


def before_closing(recording, rng):
    """An observation tick ``BEFORE_S`` before the first closing of the jaws after the planner took over."""
    ticks, phases, taken = recording.observation_ticks, recording['tick_phase'], recording.doc['correction']['decision_tick']
    closes = int(np.flatnonzero((phases == 'close') & (np.arange(len(phases)) > taken))[0])
    usable = ticks[(ticks >= closes - BEFORE_S[1] / DT) & (ticks <= closes - BEFORE_S[0] / DT) & (ticks > taken + 300)]
    if not len(usable):
        raise ValueError('no moment before the jaws close')
    return int(rng.choice(usable)), closes


def start_of(recording, tick, kind, beside_mm=0.):
    late, command = moment(recording['tick_phase'], tick), recording.command
    if start_tick(recording, **late) != tick:
        raise RuntimeError(f'tick {tick} is not {late}')
    return dict(command=command['phrase'], kind='whole' if kind == 'whole' else 'late', test_kind=kind, phase=late['phase'], start_s=tick * DT, recording_left_s=(len(recording['tick_phase']) - tick) * DT, beside_mm=round(beside_mm, 1),
                trajectory=f"{recording.doc['pile_id']}/{recording.doc['trajectory_id']}", recording_id=recording.doc['recording_id'], late=late, pieces=len(recording.pile.part_bytes), target=command['target_index'],
                goal=command['goal_xy'], turn_left_deg=None, source='planner recording', use=USE)


def pile_starts(job):
    """All starts of one pile as ``(start, folder of its recording)``, in the order in which they are to be used, and what failed."""
    args, pile = job
    seed = int(hashlib.sha256(f'{args.seed} {pile}'.encode()).hexdigest()[:8], 16)
    rng, starts, failed = np.random.default_rng(seed), [], Counter()
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = driver.PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        name = sorted(path.parent for path in (args.data / 'trajectories' / pile).glob('*/trajectory.json') if usable(json.loads(path.read_bytes())))[0]
        recording = load_trajectory(name)
        rest = dict(phase='approach', offset_s=.034, occurrence=0)
        scene = planner.Scene(recording.pile.part_bytes, np.asarray(recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording.observation_ticks, 267))], float), recording.static_boxes)
        turn = seed % len(KINDS)  # Piles begin with different kinds, so that few starts of a pile do not favour one.
        for command, wanted in (('grasp', args.grasps), ('place', args.places)):
            kinds = itertools.islice(itertools.cycle(KINDS), turn, None)
            done, began = 0, time.time()
            for choice in pieces_for(scene, command, rng):
                if done >= wanted + math.ceil(wanted / 4) or time.time() - began > LONGEST_S[command]:
                    break
                row = ask(args, arm, recording, rest, [choice], rng, 'at rest')[0]
                if not row.get('saved'):
                    failed[f"{command}: {row.get('left_out') or row['why']}"[:70]] += 1
                    continue
                folder, kind = Path(row['saved']), next(kinds)
                own = load_trajectory(folder, piles=args.data / 'piles', robots=args.data / 'robot')
                try:
                    if kind == 'whole':
                        starts.append((start_of(own, 267, kind), str(folder)))
                    elif kind == 'late':
                        starts.append((start_of(own, before_closing(own, rng)[0], kind), str(folder)))
                    else:
                        tick, _ = before_closing(own, rng)
                        late, joints = moment(own['tick_phase'], tick), own['requested_joint_targets_rad'][tick - 1]
                        angle, far = rng.uniform(0, 2 * math.pi), rng.uniform(*BESIDE)
                        moved = move_hand(arm, joints, np.array([math.cos(angle) * far, math.sin(angle) * far, 0.]))
                        if moved is None:
                            raise ValueError('the hand cannot be carried aside there')
                        late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
                        again = ask(args, arm, own, late, [(*choice[:3], 'own')], rng, 'beside')[0]
                        if not again.get('saved'):
                            raise ValueError(f"from beside: {again.get('left_out') or again['why']}")
                        folder = Path(again['saved'])
                        starts.append((start_of(load_trajectory(folder, piles=args.data / 'piles', robots=args.data / 'robot'), tick, kind, far * 1e3), str(folder)))
                    done += 1
                except ValueError as error:
                    failed[f'{command} {kind}: {error}'[:70]] += 1
    except Exception as error:
        failed[f'{type(error).__name__}: {error} {traceback.format_exc()[-300:]}'] += 1
    return pile, starts, dict(failed)


def usable(doc):
    return doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['robot_sha256'] == ROBOT[6:70]


def pick(rows, grasps, places):
    """At most so many proven starts of each pile and command, those from rest and the late ones in turn."""
    chosen = []
    for key in sorted({(row['trajectory'].split('/')[0], row['command']) for row in rows}):
        mine = [row for row in rows if (row['trajectory'].split('/')[0], row['command']) == key]
        rest, late = ([row for row in mine if (row['kind'] == 'whole') == wanted] for wanted in (True, False))
        first, second = (rest, late) if int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % 2 else (late, rest)  # An odd number does not always favour the same kind.
        order = [row for pair in itertools.zip_longest(first, second) for row in pair if row]
        chosen += order[:grasps if key[1] == 'grasp' else places]
    return chosen


def number(rows, seed):
    """Names, numbers and seeds of the final list, piles and commands mixed by ``seed``, so that a run cut short has some of each."""
    order = np.random.default_rng(seed).permutation(len(rows))
    return [dict(name=f't{i:03d}a', place=i, seed=seed * 1000 + i, **rows[k]) for i, k in enumerate(order)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('piles', type=Path)
    parser.add_argument('--grasps', type=int, default=9, help='wanted on each pile')
    parser.add_argument('--places', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--list', type=Path, help='make nothing: write the fixed list OUT/TEST.json from this file of prove_starts.py')
    args = parser.parse_args()
    if 'EVALUATION-ONLY' not in args.out.name:
        parser.error('the name of OUT must say EVALUATION-ONLY')
    if args.list:
        with (args.out / 'TEST.json').open('x') as file:  # Never a second time.
            rows = number(pick(json.loads(args.list.read_text()), args.grasps, args.places), args.seed)
            file.write(json.dumps(rows, indent=1) + '\n')
        print({f'{command} {kind}': count for (command, kind), count in sorted(Counter((row['command'], row['test_kind']) for row in rows).items())}, 'piles', {command: len({row['trajectory'].split('/')[0] for row in rows if row['command'] == command}) for command in ('grasp', 'place')})
        return
    if (args.out / 'drawn.json').exists():
        raise SystemExit('the list is there already')
    piles = args.piles.read_text().split()
    if wrong := set(piles) - set(reserved_piles(args.data)[0]):
        raise SystemExit(f'not reserved, so perhaps trained on: {sorted(wrong)}')
    # What continue_commands.py asks of its arguments.
    args.validation, args.close_goals, args.lowering, args.hanging, args.root = True, False, False, False, args.out
    args.out = args.out / 'answers'
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):
        if not (args.out / name).is_symlink():
            (args.out / name).symlink_to(os.path.relpath(args.data / name, args.out))
    found, kept = {}, args.root / 'finished-piles'  # One file for each finished pile, so that a run that was stopped goes on where it was.
    kept.mkdir(exist_ok=True)
    for path in kept.glob('*.json'):
        found[path.stem] = [tuple(row) for row in json.loads(path.read_text())]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=1) as pool:
        for pile, starts, failed in pool.imap_unordered(pile_starts, [(args, pile) for pile in piles if pile not in found], chunksize=1):
            found[pile] = starts
            (kept / f'{pile}.tmp').write_text(json.dumps(starts))
            (kept / f'{pile}.tmp').rename(kept / f'{pile}.json')
            print(time.strftime('%H:%M:%S'), pile, dict(Counter((start['command'] + ' ' + start['test_kind']) for start, _ in starts)), failed, flush=True)
    chosen = [row for pile in sorted(found) for row in found[pile]]
    link(args.data, args.root, [(None, Path(folder)) for _, folder in chosen], recordings=False)  # The server needs no others.
    (args.root / 'drawn.json').write_text(json.dumps([start for start, _ in chosen], indent=1) + '\n')
    counts = defaultdict(Counter)
    for start, _ in chosen:
        counts[start['command']][start['test_kind']] += 1
    print({command: dict(kinds) for command, kinds in counts.items()}, 'piles', len({start['trajectory'].split('/')[0] for start, _ in chosen}))


if __name__ == '__main__':
    sys.exit(main())
