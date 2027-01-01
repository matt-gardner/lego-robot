"""New starts for whole grasps in large heaps: another told piece than any recorded or played, each proven by one successful grasp of the planner from the very state a player begins at.

usage: new_starts.py measure DATA STARTS.json [STARTS.json ...]                     how well the told piece is seen from the arm's start in starts that are played already
       new_starts.py make DATA OUT PILES.json USED.json [--processes 4] [--least-pixels N]     goes on where it stopped; one start a pile
       new_starts.py list DATA OUT STARTS.json --name r8 --first-seed 49000

PILES: names, in the order wanted. USED: [[pile, piece], ...] never to be asked for. OUT gets states/PILE.json and trajectories/ with the proofs. Every proof says ``correction.use``: start only, not taught, and next_set_handover.py refuses it for training.
The state is that of an ordinary recording of the pile at ``LATE``: the settled pile, the arm at the beginning of its way. Only what is told differs, so a player needs nothing new.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import time
import traceback
import types
import zlib

import turn_data  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import DIRECTIONS, DISTANCES, ROBOT, attempt, reserved_piles
from guard import guard_piles
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.demo_recorder import ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.other_targets import in_reach
from so101.trajectory_data import load_trajectory

LATE, USE = dict(phase='approach', offset_s=.034, occurrence=0), 'start only, not taught'
MOST_ASKED, MOST_S = 8, 900.  # Pieces of a pile that are tried in physics, and seconds after which no further one is.


def begin(data):
    demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = turn_data.PATIENT_S
    demo_recorder.engine(wheels=data.parent / 'results/physics-audit/wheels/rc4')
    return planner.Arm(str(data / 'robot' / ROBOT))


def at_start(arm, trajectory, target):
    trajectory.command = dict(phrase='grasp', target_index=int(target), goal_xy=None)
    trajectory.doc = dict(trajectory.doc, command=trajectory.command)
    start = PreparedStart(arm, trajectory, LATE, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    return start, Slot().begin(start)


def seen(arm, trial):
    poses = np.asarray(trial.demo.world.poses(), float)
    scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
    return scene, planner.WristViewAside(arm, scene).seen(np.asarray(trial.demo.recorder.q[-1], float), poses)


def recording_of(data, pile):
    """``(folder, doc)`` of the recording whose start ``one_pile`` uses for this pile."""
    names, hashes = reserved_piles(data)
    docs = [(folder.parent, json.loads(folder.read_bytes())) for folder in sorted((data / 'trajectories' / pile).glob('traj_*/trajectory.json'))]
    docs = [(folder, doc) for folder, doc in docs if doc['command']['phrase'] in ('grasp', 'place') and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['pile_id'] not in names and doc['pile_sha256'] not in hashes]
    return docs[int(np.random.default_rng(zlib.crc32(f'start {pile}'.encode())).integers(len(docs)))]


def one_pile(job):
    args, pile = job
    began, rows, path = time.time(), [], args.out / 'states' / f'{pile}.json'
    try:
        arm, used = begin(args.data), {piece for name, piece in args.used if name == pile}
        rng = np.random.default_rng(zlib.crc32(f'start {pile}'.encode()))
        docs = [(folder.parent, json.loads(folder.read_bytes())) for folder in sorted((args.data / 'trajectories' / pile).glob('traj_*/trajectory.json'))]
        names, hashes = reserved_piles(args.data)
        docs = [(folder, doc) for folder, doc in docs if doc['command']['phrase'] != 'view' and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['pile_id'] not in names and doc['pile_sha256'] not in hashes]
        if not docs or pile in guard_piles(args.data):
            rows.append(dict(result='no recording to begin from'))
        else:
            used |= {int(doc['command']['target_index']) for _, doc in docs}
            docs = [(folder, doc) for folder, doc in docs if doc['command']['phrase'] in ('grasp', 'place')]  # Pushes begin with the jaws shut, which no grasp does.
            if not docs:
                raise ValueError('no grasp or place to begin from')
            folder, doc = docs[int(rng.integers(len(docs)))]
            recording = f'{pile}/{folder.name}'
            _, trial = at_start(arm, load_trajectory(folder), doc['command']['target_index'])
            scene, pixels = seen(arm, trial)
            candidates = [int(i) for i in rng.permutation(len(pixels)) if i not in used and pixels[i] >= args.least_pixels and in_reach(scene.centre(i)) and not planner.covered(scene, int(i))]
            asked = 0
            for target in candidates:
                if asked == MOST_ASKED or time.time() - began > MOST_S:
                    break
                trajectory = load_trajectory(folder)
                start, trial = at_start(arm, trajectory, target)
                hand = arm.site(np.asarray(trial.demo.recorder.q[-1], float))
                if not turn_data.fitting(arm, scene, target, hand, np.asarray(trial.demo.recorder.q[-1], float)):
                    rows.append(dict(target=target, pixels=int(pixels[target]), result='no grasp fits'))
                    continue
                asked += 1
                tick, moment, slot = len(trial.demo.recorder.requested), Moment(trial), Slot()
                tries, going = turn_data.grasp(arm, slot, moment, hand, continuation.Continuation)
                last = tries[-1]
                row = dict(target=target, pixels=int(pixels[target]), pieces=len(pixels), result='works' if last['success'] else str(last['why'])[:80])
                rows.append(row)
                if last['success']:
                    name = f'{pile}-start-{target}'
                    row['saved'] = str(keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'data'), dict(name=name, recording=recording, late=LATE, weights=None), trajectory,
                                                       dict(decision=0, tick=tick, tries=tries, kind=last['kind']), going, at_frames(going.recorder.requested, tick - 1, 50), start.late['tick'], target,
                                                       dict(state_repeats=True, policy_plan_rad=None, attempt=name, source_state='recording', use=USE)))
                    break
            rows = rows or [dict(result='no other piece is seen, in reach and uncovered')]
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(pile=pile, rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return pile, [row['result'] for row in rows], round(time.time() - began)


def fresh_pile(job):
    """A start on a pile that has no recording yet: one grasp from home as recordings are made, kept as start and proof only."""
    args, pile = job
    began, rows, path = time.time(), [], args.out / 'states' / f'{pile}.json'
    try:
        arm = begin(args.data)
        names, hashes = reserved_piles(args.data)
        if pile in names or pile in guard_piles(args.data) or json.loads((args.data / 'piles' / pile / 'pile.json').read_text()).get('sha256') in hashes:
            raise ValueError('a pile that must not be used')
        rng, used = np.random.default_rng(zlib.crc32(f'start {pile}'.encode())), set()
        for _ in range(4):
            if rows and (rows[-1]['result'] == 'works' or time.time() - began > MOST_S):
                break
            row = attempt(args.data, args.out / 'data', pile, 'grasp', (int(rng.integers(DIRECTIONS)), int(rng.integers(DISTANCES))), used, int(rng.integers(2 ** 31)))
            rows.append(dict(result='works' if row.get('success') else 'no plan' if 'target' not in row else str(row['outcome'].get('failure') or 'not lifted')[:80], target=row.get('target'), pieces=row.get('pieces'), refused=row.get('refused')))
            used |= {row['target']} if 'target' in row else set()
            if row.get('success'):
                path_of = Path(row['folder']) / 'trajectory.json'
                path_of.write_text(json.dumps(dict(json.loads(path_of.read_bytes()), correction=dict(use=USE)), indent=1))  # Both builds of training sets refuse this entry; an ``sft_exclusion`` would also be refused by the server of trials.
                _, trial = at_start(arm, load_trajectory(Path(row['folder']), piles=args.data / 'piles', robots=args.data / 'robot'), row['target'])
                scene, pixels = seen(arm, trial)
                rows[-1].update(saved=row['folder'], pixels=int(pixels[row['target']]), covered=int(planner.covered(scene, row['target'])))
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(pile=pile, rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return pile, [row['result'] for row in rows], round(time.time() - began)


def measure(args):
    arm, found = begin(args.data), []
    for path in args.rest:
        for row in json.loads(Path(path).read_text()):
            if row['command'] == 'grasp' and row['kind'] == 'whole' and (args.data / 'trajectories' / row['trajectory']).exists():
                _, trial = at_start(arm, load_trajectory(args.data / 'trajectories' / row['trajectory']), row['target'])
                scene, pixels = seen(arm, trial)
                found.append((row['pieces'], int(pixels[row['target']]), bool(planner.covered(scene, row['target']))))
    pieces, pixels, covered = map(np.array, zip(*found))
    for name, some in (('all', pieces > 0), ('80+', pieces >= 80)):
        if some.any():
            print(name, some.sum(), 'starts; pixels of 640x480 at the start, 0/10/25/50/75%:', np.percentile(pixels[some], [0, 10, 25, 50, 75]).round(), '; not seen', int((pixels[some] == 0).sum()), '; under 200', int((pixels[some] < 200).sum()), '; covered', int(covered[some].sum()))


def listed(args):
    out, name = Path(args.rest[0]), args.name
    rows = []
    for path in sorted((args.out / 'states').glob('*.json')):
        for row in json.loads(path.read_text())['rows']:
            if row.get('saved'):
                folder = Path(row['saved'])
                doc = json.loads((folder / 'trajectory.json').read_text())
                rows.append(dict(recordings=str((args.out / 'data').relative_to('/mnt/data/lego-planner-takeover')), command='grasp', kind='whole', test_kind='whole', late=LATE, trajectory=f'{folder.parent.name}/{folder.name}', recording_id=doc['recording_id'], pieces=row['pieces'], target=row['target'], goal=None, use='training',
                                 name=f'{name}-{len(rows):03d}', number=0, seed=args.first_seed + len(rows)))
    out.write_text(json.dumps(rows, indent=1))
    print(len(rows), 'starts in', len({row['trajectory'].split('/')[0] for row in rows}), 'piles,', min(row['pieces'] for row in rows), 'to', max(row['pieces'] for row in rows), 'pieces')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('what', choices=('measure', 'make', 'list'))
    parser.add_argument('data', type=Path)
    parser.add_argument('rest', nargs='+')
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--least-pixels', type=int, default=0, help='of the told piece in the 640x480 wrist picture at the start; in the 125 grasp starts of dagger-7 it was 0 in every one: the arm looks elsewhere at home')
    parser.add_argument('--fresh', action='store_true', help='piles without any recording: the proof is a grasp from home. This is what the stopped demonstration collection does: only with Matt\'s own word')
    parser.add_argument('--first', type=int)
    parser.add_argument('--name', default='new')
    parser.add_argument('--first-seed', type=int, default=0)
    args = parser.parse_args()
    if args.what == 'measure':
        return measure(args)
    args.out, args.rest = Path(args.rest[0]), args.rest[1:]
    if args.what == 'list':
        return listed(args)
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    piles, args.used = json.loads(Path(args.rest[0]).read_text())[:args.first], json.loads(Path(args.rest[1]).read_text())
    todo = [pile for pile in piles if not (args.out / 'states' / f'{pile}.json').exists()]
    print(len(piles), 'piles,', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for done in pool.imap_unordered(fresh_pile if args.fresh else one_pile, [(args, pile) for pile in todo], chunksize=1):
            print(*done, flush=True)


if __name__ == '__main__':
    main()
