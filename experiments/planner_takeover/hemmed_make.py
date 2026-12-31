"""New whole grasps from rest of pieces that others hem in, for training: the ladder of looser limits (hemmed_ladder.json), and the wrist turns only once the camera has the piece (look_first_replan.py).

usage: hemmed_make.py DATA OUT --not-piles FILE [FILE ...] --not-tasks STARTS.json [...] [--firm] [--pieces 40 170] [--each 2] [--processes 12] [--seed 1]     goes on where it stopped

A piece is hemmed in if the usual limits (fingers at most 2 mm into neighbours) find no way to any grasp of it from the start. Pieces they reach are passed over: ordinary recordings have those.
Kept is what the recorder accepts and that moves no other piece over ``FAR``, at most ``MANY`` of them over 5 mm, and is held for two seconds more. The coordinator's limits of 31 Dec; for these answers they stand in for the rule
that no other piece may move over 3 mm before the jaws close. OUT/states/PILE.json tells everything tried; OUT/all/trajectories has the recordings: ``correction.made`` is "hemmed in, from rest", ``correction.hemmed`` the limits used and how the others moved.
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

from guard import guard_piles
from hemmed_in import loosened, refused
from hemmed_try import LADDER, MOVED, TRY_S, held_longer, shifts
import look_first_replan as looking
import new_starts
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.episodes import Slot
from so101.other_targets import in_reach
from so101.trajectory_data import load_trajectory

MADE, FAR, MANY = 'hemmed in, from rest', 20., 8
TRIES, ASKED, WHOLE_S = 4, 6, 2400.  # Tries a piece; hemmed-in pieces tried in a pile; processor's seconds after which no further piece is begun.


class LadderLook(looking.LookFirst):
    """Looks first; then the first step of the ladder that has a grasp not tried yet."""

    level, firm = None, False

    def free(self, obstacles, way, touch=False):
        arm = self.arm
        here = arm.site(way[0])[:3]
        for q in way[::max(1, min(25, len(way) // 12))]:
            soft = bool(touch or np.linalg.norm(arm.site(q)[:3] - here) < grasping.SOFT)
            if ((arm.shover or arm) if soft else arm).hits(q, obstacles.others, touch=soft) or arm.hits(q, obstacles.own, touch=True):
                return False
        return arm.camera_clear(way[::50], obstacles.others) and arm.passes_itself(way[::25])

    def choose_seen(self, obstacles, skip):
        why = planner.NoPlan('no step')
        for level in LADDER:
            if sum(old == json.dumps(level) for _, old in skip) == 2:
                continue
            limits = {key: tuple(value) if isinstance(value, list) else value for key, value in level.items()}
            try:
                with loosened(self, **limits, firm=self.firm and level['by'] > planner.TOUCH):
                    plan = super().choose_seen(obstacles, [pose for pose, _ in skip])
                self.level = level
                return plan
            except planner.NoPlan as error:
                why = error
        raise why


def one_piece(args, arm, slot, moment, target, name, found):
    """``(report, going)`` of the try that is kept, or None. Everything tried goes into ``found``."""
    skip = []
    for number in range(TRIES):
        trial = slot.begin(moment)
        demo = trial.demo
        told, off = looking.told_point(name, demo.scene, target)
        going = LadderLook(trial, told, looking.Eye(arm, demo.scene, target))
        going.firm = args.firm
        demo_recorder.ATTEMPT_LIMIT = TRY_S
        report = going.run('as recorded', skip)
        report.update(kind='look twice' if len(going.story['looks']) > 1 else 'look first', look=going.story, told_off_mm=off, hemmed=going.level)
        row = dict(level=going.level, why=report['why'], success=report['success'])
        found.append(row)
        if report.get('no_plan'):
            return None
        end, way = shifts(going)
        row['shift_mm'] = report['shift_mm'] = dict(largest=end[:5].round(1).tolist(), median=round(float(np.median(end)), 2), moved=int((end > MOVED * 1e3).sum()), on_the_way=round(float(way[0]), 1))
        if report['success'] and (end[0] > FAR or row['shift_mm']['moved'] > MANY):
            row['why'] = 'moves the others too much'
        elif report['success']:
            return report, going, row
        skip.append((np.asarray(report['grasp'], float), json.dumps(going.level)))
    return None


def study(job):
    args, pile = job
    if args.firm == 'half':  # By lot, so that the two orders can be compared by what they yield.
        args = types.SimpleNamespace(**dict(vars(args), firm=bool(zlib.crc32(f'firm {pile}'.encode()) % 2)))
    began, rows, saved = time.process_time(), [], 0
    path = args.out / 'states' / f'{pile}.json'
    try:
        arm = new_starts.begin(args.data)
        folder, doc = new_starts.recording_of(args.data, pile)
        rng = np.random.default_rng(zlib.crc32(f'hemmed {args.seed} {pile}'.encode()))
        _, trial = new_starts.at_start(arm, load_trajectory(folder), doc['command']['target_index'])
        scene = planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls)
        asked = 0
        for target in map(int, rng.permutation(len(scene.clouds))):
            if saved == args.each or asked == ASKED or time.process_time() - began > WHOLE_S:
                break
            if [pile, target] in args.not_tasks or not in_reach(scene.centre(target)) or planner.covered(scene, target):
                continue
            trajectory = load_trajectory(folder)
            start, trial = new_starts.at_start(arm, trajectory, target)
            hand = arm.site(np.asarray(trial.demo.recorder.q[-1], float))
            look = grasping.Continuation(trial, hand)
            look.look()
            why = refused(look, by=planner.TOUCH)
            if why is None:
                continue  # The usual limits reach it.
            asked += 1
            row = dict(target=target, pieces=len(scene.clouds), usual=why, tries=[])
            rows.append(row)
            name, tick, slot, moment = f'{pile}-hemmed{args.seed}-{target}', len(trial.demo.recorder.requested), Slot(), Moment(trial)
            kept = one_piece(args, arm, slot, moment, target, name, row['tries'])
            print('  ', name, len(scene.clouds), [(json.dumps(t['level'])[:28], t['why'] or 'works', t.get('shift_mm', {}).get('largest', [None])[0]) for t in row['tries']], round(time.process_time() - began), flush=True)
            if kept is None:
                row['result'] = row['tries'][-1]['why']
                continue
            report, going, _ = kept
            orders, last = at_frames(going.recorder.requested, tick - 1, 50), len(going.recorder.requested)
            channels = going.recorder.channels()
            demo_recorder.ATTEMPT_LIMIT = 4 * TRY_S
            held = held_longer(going)
            if 'error' in held or not held['pressed'] or held['slides_mm'] > 2.:
                row.update(result='lets go of it within two seconds', held=held)
                continue
            going.recorder.channels, report['held'] = lambda: channels, held  # As it was before the longer hold.
            row['saved'] = str(keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'all'), dict(name=name, recording=f'{pile}/{folder.name}', late=new_starts.LATE, weights=None), trajectory,
                                               dict(decision=0, tick=tick, tries=[report], kind=report['kind']), going, orders, start.late['tick'], target,
                                               dict(state_repeats=True, policy_plan_rad=None, attempt=name, source_state='recording', made=MADE, same_state=dict(id=name), hemmed=dict(limits=going.level, firm=args.firm, shift_mm=report['shift_mm'], held=held, ticks=last))))
            row['result'], saved = 'works', saved + 1
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(pile=pile, firm=args.firm, rows=rows, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
    return pile, [row['result'] for row in rows], round(time.process_time() - began)


def has_start(folder):
    """Whether a pile has a grasp or place to begin from (new_starts.recording_of)."""
    docs = (json.loads(path.read_bytes()) for path in folder.glob('traj_*/trajectory.json'))
    return any(doc['command']['phrase'] in ('grasp', 'place') and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc for doc in docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--not-tasks', type=Path, nargs='*', default=[])
    parser.add_argument('--firm', nargs='?', const=True, default=False, help='the firmest grasp of a step first; "half": in every other pile')
    parser.add_argument('--pieces', type=int, nargs=2, default=(40, 170))
    parser.add_argument('--each', type=int, default=2)
    parser.add_argument('--processes', type=int, default=12)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--first', type=int)
    args = parser.parse_args()
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    banned = guard_piles(args.data).union(*(path.read_text().split() for path in args.not_piles))
    args.not_tasks = [[row.get('pile') or row['trajectory'].split('/')[0], row['target']] for path in args.not_tasks for row in json.loads(path.read_text())]
    piles = {path.name: len(json.loads((args.data / 'piles' / path.name / 'pile.json').read_text())['plan']) for path in sorted((args.data / 'trajectories').glob('pile_*')) if path.name not in banned}
    piles = [name for name, count in piles.items() if args.pieces[0] <= count <= args.pieces[1] and has_start(args.data / 'trajectories' / name)]
    piles = [piles[i] for i in np.random.default_rng(args.seed).permutation(len(piles))][:args.first]
    todo = [pile for pile in piles if not (args.out / 'states' / f'{pile}.json').exists()]
    print(len(piles), 'piles,', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(study, [(args, pile) for pile in todo], chunksize=1):
            print(*row, flush=True)


if __name__ == '__main__':
    main()
