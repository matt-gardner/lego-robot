"""Grasps from rest of hemmed-in pieces, carried out in the engine by different sets of the planner's limits.

usage: hemmed_try.py DATA PIECES.json OUT --rules old [page new ...] [--processes 12]     goes on where it stopped

PIECES: ``[{"pile": ..., "target": ...}, ...]``. All rules start from the same state, that of new_starts.py. ``old``: what recordings and corrections use. ``page``: the play page's planner,
which lets the fingers press deeper and deeper into neighbours. ``new``: ``LADDER`` below. The recorder's checks are the same for all.
OUT/states/PILE-TARGET-RULES.json has every try with its time, and how far the other pieces were moved; OUT/data the successful motions, marked as not to be taught.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import types

import turn_data  # First: sets thread counts before numpy.
import numpy as np

from hemmed_in import loosened
import new_starts
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.episodes import Slot
from so101.trajectory_data import load_trajectory

TRY_S, WHOLE_S, USE = 240., 600., 'measured only, not taught'
SHOVES = .002, .006, .008, .010, .012, .015
LADDER = json.loads(Path(__file__).with_name('hemmed_ladder.json').read_text())
MOVED = .005  # Metres.
KEEP_FAILED = os.environ.get('KEEP_FAILED') == '1'  # Failed motions too, in OUT/failed, to be looked at.
MOST = 5  # Tries by the ladder: of 48 pieces, 9 got a fifth or sixth and one of these worked.


def tries_of(rules, begin, toward):
    """``(report, continuation)`` of everything tried, until one works, nothing is left or the time is up."""
    began = time.process_time()
    if rules in ('new', 'firm'):
        levels, each, again = [(json.dumps(level), dict({key: tuple(value) if isinstance(value, list) else value for key, value in level.items()}, **dict(firm=True) if rules == 'firm' and level['by'] > planner.TOUCH else {})) for level in LADDER], 2, False
    else:
        levels, each, again = [(f'{by * 1e3:.0f} mm', dict(by=by)) for by in SHOVES[:1 if rules == 'old' else None]], 4, True
    look, skip = grasping.Continuation(begin(), toward), []
    look.look()
    why = 'no plan'
    for name, limits in levels:
        skip = [] if again else skip
        for _ in range(each):
            if time.process_time() - began > WHOLE_S or rules in ('new', 'firm') and len(skip) == MOST:
                return
            thought = time.process_time()
            try:
                with loosened(look, **limits):
                    plan = look.choose_recorded(skip)
            except planner.NoPlan as error:
                why = str(error)
                yield dict(level=name, no_plan=True, success=False, why=f'no plan: {why}', plan_s=round(time.process_time() - thought, 1)), None
                break
            going = grasping.Continuation(begin(), toward)
            start = time.process_time()
            report = going.run('as recorded', plan=plan)
            report.update(level=name, plan_s=round(start - thought, 1), run_s=round(time.process_time() - start, 1))
            yield report, going
            if report['success']:
                return
            skip.append(plan['pose'])
            if again and grasping.jammed(report):
                break


def ladder(begin, toward, make, tries=MOST):
    """The same ladder for a free hand anywhere: ``(report, continuation)`` of every try. Hands that touch something are not for it."""
    look, skip = make(begin(), toward), []
    if look.touches or look.stuck:
        return
    look.look()
    low = grasping.low_beside(look.arm.site(grasping.demo_joints(look.demo)), look.demo.points(), look.straight_from)
    kind, choose = ('straight', look.choose) if low else ('as recorded', look.choose_recorded)
    for level in LADDER:
        limits = {key: tuple(value) if isinstance(value, list) else value for key, value in level.items()}
        for _ in range(2):
            if len(skip) == tries:
                return
            try:
                with loosened(look, **limits):
                    plan = choose(skip)
            except planner.NoPlan:
                break
            going = make(begin(), toward)
            report = dict(going.run(kind, plan=plan), hemmed=json.dumps(level))
            yield report, going
            if report['success']:
                return
            skip.append(plan['pose'])


def shifts(going):
    """Millimetres that the middle of every other piece ended up from where it was, and the farthest it was on the way; largest first."""
    demo = going.demo
    rows = [np.asarray(row[4], float) for row in going.recorder.observations[going.seen - 1:]]
    middles = [np.array([0., 0., 0.]) if i == demo.target else planner.box_centre(planner.surface_points(raw)) for i, raw in enumerate(demo.scene.parts)]
    at = lambda poses: np.array([poses[i, :3] + planner.rotation(poses[i, 3:]) @ middle for i, middle in enumerate(middles)])
    first = at(rows[0])
    end = np.linalg.norm(at(rows[-1]) - first, axis=1)
    way = np.max([np.linalg.norm(at(poses) - first, axis=1) for poses in rows[::5]], axis=0)
    others = np.arange(len(end)) != demo.target
    return np.sort(end[others])[::-1] * 1e3, np.sort(way[others])[::-1] * 1e3


def what_happened(going):
    """How a try went from the moment the jaws began to close: how far the piece rose and the hand with it, when the piece left the hand, and which other pieces lean on it from above."""
    demo, arm, rows = going.demo, going.arm, going.recorder.observations[going.seen - 1:]
    from_close = next((i for i, row in enumerate(rows) if row[1] == 'close'), None)
    if from_close is None:
        return dict(phase=rows[-1][1])
    rows, target = rows[from_close:], demo.target
    middle = planner.box_centre(demo.cloud)
    hands, pieces, turns = [], [], []
    for _, phase, q, _, bodies in rows:
        hand, pose = arm.site(np.asarray(q, float)), np.asarray(bodies[target], float)
        hands.append(hand)
        pieces.append(planner.rotation(hand[3:]).T @ (pose[:3] + planner.rotation(pose[3:]) @ middle - hand[:3]))
        turns.append(pose)
    phases = [row[1] for row in rows]
    lift = phases.index('lift') if 'lift' in phases else len(rows) - 1
    left = next((i for i in range(lift, len(rows)) if np.linalg.norm(pieces[i] - pieces[lift]) > .005), None)
    height = np.array([pose[2] for pose in turns]) - turns[0][2]
    scene = planner.Scene(demo.scene.parts, np.asarray(rows[0][4], float), demo.scene.walls)
    own, load = planner.cKDTree(scene.clouds[target]), []
    for i, cloud in enumerate(scene.clouds):
        if i != target:
            gap, nearest = own.query(cloud, distance_upper_bound=.0025)
            near = np.isfinite(gap)
            if near.any() and (cloud[near, 2] > scene.clouds[target][nearest[near], 2] + .0005).mean() > .5:
                load.append(i)
    side = float(np.linalg.norm(pieces[lift] - pieces[0]))
    return dict(phase=phases[-1], shifts_while_closing_mm=round(side * 1e3, 1), jaw_at_lift_deg=round(float(np.degrees(rows[lift][2][5])), 1), piece_rose_mm=round(float(height.max()) * 1e3, 1),
                hand_rose_when_lost_mm=None if left is None else round(float(hands[left][2] - hands[lift][2]) * 1e3, 1), lying_on_it=load, centre_from_jaws_mm=[round(float(v) * 1e3, 1) for v in pieces[lift]])


def held_longer(going, seconds=2.):
    """Hold on after the check has passed: how far the piece slides (mm) and turns (degrees) in the hand meanwhile, and whether both jaws still press on it. The motion that is kept ends before."""
    demo, recorder, arm = going.demo, going.recorder, going.arm

    def in_hand():
        hand = arm.site(np.asarray(demo.world.joints(), float))
        back, pose = planner.rotation(hand[3:]).T, np.asarray(demo.pose, float)
        middle = pose[:3] + planner.rotation(pose[3:]) @ planner.box_centre(demo.cloud)
        return back @ (middle - hand[:3]), back @ planner.rotation(pose[3:])
    (a, turn_a), high = in_hand(), float(demo.pose[2])
    try:
        recorder.hold(seconds)
    except demo_recorder.Failed as error:
        return dict(error=str(error))
    b, turn_b = in_hand()
    angle = np.degrees(np.arccos(np.clip((np.trace(turn_a.T @ turn_b) - 1) / 2, -1, 1)))
    return dict(slides_mm=round(float(np.linalg.norm(b - a)) * 1e3, 2), turns_deg=round(float(angle), 2), sinks_mm=round((high - float(demo.pose[2])) * 1e3, 2), pressed=bool(grasping.both_jaws_press(recorder)))


def lets_go(going):
    """Whether the piece slides in the hand or falls within two seconds more. The recorder's rows are cut back afterwards, so the motion stays as it was; the scene does not."""
    recorder = going.recorder
    before = {name: len(value) for name, value in vars(recorder).items() if isinstance(value, list)}
    after = held_longer(going)
    for name, count in before.items():
        del vars(recorder)[name][count:]
    return 'error' in after or not after['pressed'] or after['slides_mm'] > 2., after


def study(job):
    args, piece, rules = job
    pile, target = piece['pile'], int(piece['target'])
    name = f'{pile}-{target}-{rules}'
    began, found = time.time(), dict(piece, rules=rules, tries=[], success=False)
    try:
        arm = new_starts.begin(args.data)
        demo_recorder.ATTEMPT_LIMIT = TRY_S
        folder, _ = new_starts.recording_of(args.data, pile)
        trajectory = load_trajectory(folder)
        start, trial = new_starts.at_start(arm, trajectory, target)
        tick, hand = len(trial.demo.recorder.requested), arm.site(np.asarray(trial.demo.recorder.q[-1], float))
        moment, slot, going = Moment(trial), Slot(), None
        found['pieces'] = len(trial.demo.scene.parts)
        for report, going in tries_of(rules, lambda: slot.begin(moment), hand):
            if going is not None:
                end, way = shifts(going)
                report['happened'] = what_happened(going)
                if KEEP_FAILED and not report['success']:
                    report['saved'] = str(keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'failed'), dict(name=f"{name}-{len(found['tries'])}", recording=f'{pile}/{folder.name}', late=new_starts.LATE, weights=None), trajectory,
                                                          dict(decision=0, tick=tick, tries=[report], kind='as recorded'), going, at_frames(going.recorder.requested, tick - 1, 50), start.late['tick'], target,
                                                          dict(state_repeats=True, policy_plan_rad=None, attempt=name, source_state='recording', use='failed, only to be looked at')))
                report['shift_mm'] = dict(largest=end[:5].round(1).tolist(), median=round(float(np.median(end)), 2), moved=int((end > MOVED * 1e3).sum()), on_the_way=round(float(way[0]), 1))
            found['tries'].append(report)
            print(name, report['level'][:60], report['why'] or 'works', report.get('run_s'), report.get('shift_mm', {}).get('largest'), flush=True)
        if found['tries'] and found['tries'][-1]['success']:
            found['success'] = True
            found['saved'] = str(keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'data'), dict(name=name, recording=f'{pile}/{folder.name}', late=new_starts.LATE, weights=None), trajectory,
                                                 dict(decision=0, tick=tick, tries=[found['tries'][-1]], kind='as recorded'), going, at_frames(going.recorder.requested, tick - 1, 50), start.late['tick'], target,
                                                 dict(state_repeats=True, policy_plan_rad=None, attempt=name, source_state='recording', use=USE)))
            demo_recorder.ATTEMPT_LIMIT = 4 * TRY_S
            found['held'] = held_longer(going)
    except Exception as error:
        found.update(error=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc())
    found['seconds'] = round(time.time() - began, 1)
    (args.out / 'states' / f'{name}.json').write_text(json.dumps(found, default=float, indent=1))
    return name, 'ERROR ' + found['error'] if 'error' in found else 'works' if found['success'] else 'fails', found['seconds']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('pieces', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--rules', nargs='+', default=['old'])
    parser.add_argument('--processes', type=int, default=12)
    args = parser.parse_args()
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    jobs = [(args, piece, rules) for piece in json.loads(args.pieces.read_text()) for rules in args.rules if not (args.out / 'states' / f"{piece['pile']}-{piece['target']}-{rules}.json").exists()]
    print(len(jobs), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(study, jobs, chunksize=1):
            print('DONE', *row, flush=True)


if __name__ == '__main__':
    main()
