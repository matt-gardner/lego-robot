"""Whole places planned anew around one play of the play page, and the same for small pieces that stand close to others in other piles.

usage: play_places.py DATA OUT --play FOLDER [--at 2.5 3.5 ...] [--goals 10] [--held 16] [--turned 4]
       play_places.py DATA OUT --crowded --not-piles FILE [FILE ...] [--piles 40] [--pieces 2] [--placements 2] [--goals 2]
       play_places.py DATA OUT --tests STARTS.json
       all: [--processes 4] [--patience 3] [--seed 1]        goes on where it stopped; OUT/states/JOB.json, OUT/trajectories

``--play``: the play is repeated tick by tick and must come out exactly as it was. The planner answers from the moments ``--at``, in seconds of the page's own clock, for the play's goal and two others;
from the very start for the play's goal and ``--goals`` others; with the piece in the hand near and over the play's goal (as held_states.py does); and from the start with the pile placed anew round the robot.
``--crowded``: from the very start, pieces no longer than ``SMALL`` with one of at least ``LARGE`` within ``NEXT_TO``, each pile placed anew ``--placements`` times.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import types
import zlib

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LEGOPHYS_CONTACT_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy and the engine.

import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from continue_commands import FARTHEST_ORDER, MOST_SPREADS, at_frames, grips, keep, ladder, spreads
from held_states import Held, one_state, planner_names, yield_to_plays
from planner_takeover import Moment
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.other_targets import in_reach
from so101.pile_state import load_pile
from so101.policy_trial import SETTLE_S, PolicyTrial, next_frame_tick
from so101.trajectory_data import load_trajectory

SMALL, LARGE, NEXT_TO = .027, .060, .006  # Metres: longest side of a small piece as it lies, of a large one, and the gap between them.
TRY_S, PLACE_TURNS = 150., 60
FAR = .26, .33  # Metres from the robot, beyond what recordings ask for; half of the goals on the play page lie there.
OPENS, OUT, LEAVES = .6, (.05, .035, .02), .15  # Radians that jaws open to let go of a wrong piece; metres that the hand then rises, as many as it can; greatest speed of that in metres a second.
LAST, LATE = 45, 14.6  # Camera frames before a late moment at which a play is taken up; seconds of it that can be repeated from its start.
SAME = .05, .01  # Radians and metres by which a repeated play may differ from what the page showed.
STANDS = .095, .2  # With --rested: metres between the wrist camera and the middle of the piece. Nearer the model's plans do not stop short.
PIECE_S = 200.  # With --tests: seconds for a piece after which no further goal is tried.
AWAY, GOALS_TRIED = (.10, .25), 5  # With --tests: metres from a piece to its goal, and goals tried for it.


class FromRest(PolicyTrial):
    """An episode whose pile has settled with the arm at home and the jaws open, or as ``requests`` had it."""

    def __init__(self, arm, scene, target, goal, requests=None, saved=True):
        """``saved``: the poses come from a recording's world and must come back bit for bit. For any others that would only be a long search."""
        self.own_build, self.command, self.goal = True, 'place', list(map(float, goal))
        self.start(Demonstration(arm, scene, 'place', target, dict(goal=np.asarray(goal, float)), saved=saved), np.asarray(arm.world.arm_limits(), float))
        recorder = self.demo.recorder
        for request in [recorder.request.copy()] * round(SETTLE_S / DT) if requests is None else requests:
            self._tick(request)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(recorder.request)
        self.begin(60.)


def let_out(arm, trial):
    """Jaws that hold what they were not told to open at once, and the hand leaves it straight up. Then the way to the told piece is planned."""
    recorder = trial.demo.recorder
    recorder.phase = 'open'
    joints = recorder.request.copy()
    opened = np.r_[joints[:5], max(joints[5], min(arm.opened, joints[5] + OPENS))]
    recorder.move([opened], .5)
    for rise in OUT:
        if (up := grasping.move_hand(arm, opened, (0., 0., rise))) is not None:
            recorder.phase = 'approach'
            recorder.move([np.r_[up[:5], opened[5]]], 1.875 * rise / LEAVES)
            break
    return trial


def answer(args, slot, moment, target, goal, number, state, whole, stage, pressed=False, lifted=False, own=True, wrong=None):
    """The planner's place from ``moment``. Returns the row; what works is saved. ``wrong`` is the arm if the jaws hold something else, which they let go of first."""
    row, began, report, going, tries = dict(id=state['id'], goal=[round(float(v), 5) for v in goal], own_goal=own, stage=stage), time.time(), None, None, []

    def begin():
        trial = slot.begin(moment)
        return continuation.start_command(let_out(wrong, trial) if wrong else trial, 'place', target, list(map(float, goal)), own)
    demo_recorder.ATTEMPT_LIMIT = TRY_S * args.patience
    try:
        usual = lambda start: continuation.places(start, pressed=pressed, lifted=lifted)
        for report, going in ladder(moment.trial.demo.arm, begin, usual, row) if args.shove and not pressed else usual(begin):
            tries.append(report)
            if report['success'] or time.time() - began > 2 * TRY_S * args.patience:
                break
    except demo_recorder.Failed as error:
        report = dict(success=False, kind=None, why=str(error))
    demo_recorder.ATTEMPT_LIMIT = 3600.
    row['seconds'] = round(time.time() - began, 1)
    if report is None or not report['success']:
        return dict(row, result='not answered: ' + str((report or {}).get('why'))[:80], tries=[str(t.get('why'))[:60] for t in tries])
    took, tick, scene = going.recorder, state['tick'], planner.Scene(going.demo.scene.parts, np.asarray(moment.trial.demo.recorder.observations[-1][4], float), going.demo.scene.walls)
    applied, joints, centre = np.asarray(took.applied[tick - 1]), np.asarray(took.q[tick]), scene.centre(target)
    told = dict(variant=number, command='place', target=int(target), goal=list(map(float, goal)), reach_m=float(np.hypot(*centre[:2])), azimuth_rad=math.atan2(centre[1], centre[0]), tries=tries, kind=report['kind'], stuck=False,
                order_ahead=float((np.abs(np.degrees(applied - joints)[:5]) / FARTHEST_ORDER).max()), spreads=spreads(at_frames(took.requested, tick, 50), applied), moment='early' if stage == 'on the way' else 'late', stage=stage,
                differs='own' if own else 'other goal', target_pixels=None)
    if row.get('shoves'):
        told['shoves'] = row['shoves']
    if told['order_ahead'] > 1 or told['spreads'] > MOST_SPREADS:
        return dict(row, result='the order was too far ahead of the hand' if told['order_ahead'] > 1 else 'the answer changes too abruptly')
    saved = keep(args, types.SimpleNamespace(doc=whole), going, told, state)
    others = np.linalg.norm(np.asarray(going.demo.world.poses(), float)[:, :3] - scene.poses[:, :3], axis=1)
    others[target] = 0.
    return dict(row, result='saved', saved=saved, kind=report['kind'], tries=[str(t.get('why'))[:60] for t in tries[:-1]], error_mm=round(float(report['goal_error_mm']), 2), seconds_long=round((len(took.requested) - tick) * DT, 2), others_mm=round(float(others.max()) * 1e3, 1))


def state_of(label, tick, recording, target, goal, made, **more):
    """The entry of a state. A correction needs the weights that played, or "planner start", unless a recording's own state is meant."""
    weights = None if more.get('source_state') == 'recording' else (more.get('policy') or {}).get('weights') or dict(name='planner start')
    return dict(id=label, tick=tick, policy_from_tick=tick, recording=recording, late=None, weights=weights, shift_mm=0., own=('place', int(target), list(map(float, goal))), made=made, **more)


def play_job(args, arm, part, rows):
    play = json.loads((args.play / 'play.json').read_text())
    motion, recording = np.load(args.play / 'motion.npz', allow_pickle=False), load_trajectory(args.data / 'trajectories' / play['recording'])
    target, goal, name, told = play['ended']['target'], play['ended']['goal'], play['play'], motion['requested_joint_targets_rad']
    if play['ended']['command'] != 'place':
        raise ValueError('only places')
    scene = planner.Scene(recording.pile.part_bytes, np.asarray(motion['body_poses_xyz_wxyz'][0], float), [])  # The page's table is open, whatever stood round the pile in its recording.
    placement = dict(recording.doc['placement'], pieces_above=None)
    if any(play['base']):  # The robot was moved over the table. Everything is told from the robot, so for it the pile lies elsewhere.
        aim = scene.centre(target)
        placement = dict(target_azimuth_rad=math.atan2(aim[1], aim[0]), target_radius_m=float(np.hypot(*aim[:2])), pile_turn_rad=float(placement.get('pile_turn_rad') or 0.) - play['base'][2], pieces_above=None)
    whole = {key: recording.doc[key] for key in ('pile_id', 'pile_sha256', 'robot_sha256', 'seed')} | dict(static_boxes=[], placement=placement)
    ticks, rng, slot = np.rint(motion['time_s'] / DT).astype(int), np.random.default_rng([args.seed, zlib.crc32(part.encode())]), Slot()
    weights, first = dict(name=play['weights']), play['first']
    kind, _, rest = part.partition(':')
    end = first + round(float(rest) * 30) if kind == 'at' else 0
    late = end / 30 > args.late
    exact = np.array_equal(motion['body_poses_xyz_wxyz'][0], recording['body_poses_xyz_wxyz'][0])  # The pile as recorded, not as an earlier play left it.
    if not exact:
        print(f'{part}: the pile does not lie as in the recording: {np.linalg.norm(motion["body_poses_xyz_wxyz"][0][:, :3] - recording["body_poses_xyz_wxyz"][0][:, :3], axis=1).max() * 1e3:.3f} mm', flush=True)
    trial = None if late else FromRest(arm, scene, target, goal, told[:round(SETTLE_S / DT)], exact)
    posed = np.abs(told[0][:5] - arm.home[:5]).max() > SAME[0]  # He had put the arm somewhere first.
    if posed and kind == 'rest':
        trial = FromRest(arm, scene, target, goal, None, exact)
        recorder, pose, before = trial.demo.recorder, np.asarray(told[round(SETTLE_S / DT) - 1], float), np.asarray(trial.demo.world.poses(), float)
        recorder.phase, tree = 'move', cKDTree(np.vstack(scene.clouds))
        inside = np.asarray(arm.world.arm_limits(), float) + [[.002, -.002]]  # The practice server clips what lies beyond the limits.
        ups = [np.clip(np.r_[up[:5], pose[5]], *inside.T) for rise in (.12, .10, .08, .06, .04, .02) if (up := grasping.move_hand(arm, pose, (0., 0., rise))) is not None]
        above = next((up for up in ups if arm.clear([np.r_[arm.home[:5], pose[5]], up], tree) and arm.clear([up, pose], tree, touch=True) and arm.passes_itself([np.r_[arm.home[:5], pose[5]], up, pose])), None)
        if above is None:
            raise RuntimeError('no free way from home to where he had put the arm')
        recorder.move([above], 2.5)
        recorder.move([pose], 1.5)
        recorder.hold(1.)
        wanted = motion['tick_joint_positions_rad'][round(SETTLE_S / DT)].astype(float)
        for more in (1.5, 1.5, 1.):  # Friction keeps a joint on the side from which it came.
            off = np.r_[(wanted - np.asarray(recorder.q[-1], float))[:5], 0.]
            if np.abs(off).max() < .002:
                break
            recorder.move([np.clip(pose + more * off + np.sign(off) * .005 * (np.abs(off) > .002), *inside.T)], .4)
            recorder.move([pose], .4)
            recorder.hold(.3)
        print(f'{part}: joints off by', np.round(wanted - np.asarray(recorder.q[-1], float), 4), flush=True)
        recorder.hold(.5)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            recorder.tick()
        trial.begin(60.)
        there, now = int(np.flatnonzero(ticks == round(SETTLE_S / DT))[0]), np.asarray(trial.demo.world.poses(), float)
        joints = float(np.abs(np.asarray(recorder.q[-1]) - motion['tick_joint_positions_rad'][round(SETTLE_S / DT)]).max())
        pieces = float(np.linalg.norm(now[:, :3] - motion['body_poses_xyz_wxyz'][there][:, :3], axis=1).max())
        print(f'{part}: brought to his start: {joints:.5f} rad and {pieces * 1e3:.3f} mm off; pieces moved on the way there {np.linalg.norm(now[:, :3] - before[:, :3], axis=1).max() * 1e3:.3f} mm', flush=True)
        if joints > SAME[1] or pieces > .001:
            raise RuntimeError(f'not his start: {joints:.4f} rad, a piece {pieces * 1e3:.2f} mm off')
    demo, recorder = (None, None) if late else (trial.demo, trial.demo.recorder)

    def same(offset=0):
        now = len(recorder.requested) + offset
        frame = int(np.flatnonzero(ticks == now)[0])
        joints = float(np.abs(np.asarray(recorder.q[-1]) - motion['tick_joint_positions_rad'][now]).max())
        pieces = float(np.linalg.norm(np.asarray(demo.world.poses(), float)[:, :3] - motion['body_poses_xyz_wxyz'][frame][:, :3], axis=1).max())
        if joints > SAME[0] or pieces > SAME[1]:
            raise RuntimeError(f'the play does not repeat at tick {now}: {joints:.4f} rad, a piece {pieces * 1e3:.2f} mm off')
        print(f'{part}: repeats the play to {joints:.6f} rad and {pieces * 1e3:.3f} mm', f'from {(now - offset) * DT:.1f} s before' if offset else '', flush=True)
        return now - offset
    if kind == 'at':
        begins = (end - args.last) // 3 * 3  # Every third camera frame falls on the same tick of its tenth of a second.
        if late:  # Small differences have grown too large by then: begin with what the page kept of one moment, and repeat only what came after it.
            posed_arm, robot = copy.copy(arm), copy.copy(arm.robot)
            robot.doc = dict(arm.robot.doc, description=arm.robot.doc['description'] | dict(q=[float(value) for value in motion['joint_positions_rad'][begins]]))
            posed_arm.robot = robot
            trial = object.__new__(FromRest)
            trial.own_build, trial.command, trial.goal = True, 'place', list(map(float, goal))
            trial.start(Demonstration(posed_arm, planner.Scene(scene.parts, np.asarray(motion['body_poses_xyz_wxyz'][begins], float), scene.walls), 'place', target, dict(goal=np.asarray(goal, float))), np.asarray(arm.world.arm_limits(), float))
            trial.demo.arm = arm
            demo, recorder = trial.demo, trial.demo.recorder
        else:
            begins = 0
        while len(recorder.requested) + ticks[begins] < ticks[end]:
            trial._tick(told[ticks[begins] + len(recorder.requested)])
        tick, own = same(int(ticks[begins])), [float(v) for v in goal]
        trial.begin(60.)
        now, moment = planner.Scene(scene.parts, np.asarray(demo.world.poses(), float), scene.walls), Moment(trial)
        pressed = grasping.both_jaws_press(recorder) and grips(recorder)
        touched = [int(body) - 1 for link, body, *_ in demo.world.current_arm_contacts() if int(link) in planner.FINGERS and int(body) - 1 != target]
        both = set.intersection(*({int(body) - 1 for link, body, *_ in demo.world.current_arm_contacts() if int(link) == finger and body} for finger in planner.FINGERS)) - {target}
        wrong = arm if both and not pressed else None  # Something else is between the jaws, as a container's wall.
        print(f'{part}: jaws at {math.degrees(demo.world.joints()[5]):.0f} deg touch', Counter(touched), 'let go first' if wrong else '', flush=True)
        stage = 'gripped' if pressed else 'touching' if target in grasping.arm_touches(demo.world) else 'touching others' if grasping.arm_touches(demo.world) else 'near' if np.linalg.norm(now.clouds[target] - arm.site(demo.world.joints())[:3], axis=1).min() < .04 else 'on the way'
        for number, there in enumerate([own, *continuation.places_free(now, target, 'place', rng, getattr(args, 'others', 2), own)]):
            rows.append(answer(args, slot, moment, target, there, number, state_of(f'{name}-at{rest}', tick, play['recording'], target, goal, 'play: went wrong', policy=dict(attempt=name, weights=weights), source_state='play'), whole, stage, pressed, own=not number, wrong=wrong))
    elif kind == 'rest':
        tick, moment, own = len(recorder.requested) if posed else same(), Moment(trial), [float(v) for v in goal]
        goals = [own, *continuation.places_free(scene, target, 'place', np.random.default_rng([args.seed, 81]), args.goals, own)]
        for number in range(len(goals))[int(rest)::3]:
            rows.append(answer(args, slot, moment, target, goals[number], number, state_of(f'{name}-rest', tick, play['recording'], target, goal, 'play: from rest', **(dict(source_state='recording') if exact else {}), from_rest=True), whole, 'on the way', own=not number))
    elif kind == 'held':
        obstacles, slots = grasping.Obstacles(scene, target), (slot, Slot())
        seed, options = grasping.recorded_grasps(arm, scene, target, np.r_[scene.centre(target), arm.site(arm.home)[3:]])
        fits = [found for option in options if (found := grasping.fit(arm, obstacles, option, seed)) is not None][int(rest)::2]
        lifts = 0
        for grasp in fits[:6]:
            try:
                held = Held(arm, scene, target, grasp, exact)
                good = held.holds()
            except demo_recorder.Failed:
                good = False
            if not good:
                rows.append(dict(result='the lift failed'))
                continue
            held.demo.scene = planner.Scene(scene.parts, np.asarray(held.demo.world.poses(), float), scene.walls)
            held.begin(30.)
            lifted, lifts = Moment(held), lifts + 1
            for number in range(max(1, args.held // 4)):
                rows.append(one_state(args, arm, slots, lifted, grasp, goal, ('near', 'over', 'near', 'low')[number % 4], rng, whole, f'{name}-held{rest}-{lifts}-{number}'))
            if lifts == 2:
                break
    else:
        crowded_places(args, arm, load_pile(args.data / 'piles' / play['pile']), play['pile'], rng, rows, f'{name}-turned{rest}', 1, 1, target)


def crowded_places(args, arm, pile, name, rng, rows, label, placements, pieces, only=None):
    """Whole places from rest of small pieces close to a large one, or of piece ``only``, with the pile placed anew."""
    parts = pile.part_bytes
    flat = planner.Scene(parts, pile.poses, [])
    longest, trees = np.array([np.ptp(cloud, axis=0).max() for cloud in flat.clouds]), {}
    large = [i for i in np.flatnonzero(longest >= LARGE)]

    def close_to(scene, i):
        gaps = {int(j): float(cKDTree(scene.clouds[j]).query(scene.clouds[i])[0].min()) for j in large if j != i}
        return min(gaps.items(), key=lambda item: item[1], default=(None, 9.))
    small = [only] if only is not None else [int(i) for i in rng.permutation(np.flatnonzero(longest <= SMALL)) if close_to(flat, i)[1] <= NEXT_TO and not planner.covered(flat, i)]
    if not small:
        rows.append(dict(result='no small piece stands close to a large one'))
        return
    slot, taken = Slot(), Counter()
    for placed in range(placements):
        for _ in range(PLACE_TURNS):
            aim = small[(placed + int(rng.integers(len(small)))) % len(small)]
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(parts, pile.poses, [], aim, *placement.values())  # An open table, as on the play page.
            if planner.base_is_clear(arm, scene):
                break
        else:
            rows.append(dict(result='the pile overlaps the robot base'))
            continue
        settled = np.asarray(Demonstration(arm, scene, 'place', aim, dict(goal=np.zeros(2))).world.poses(), float)
        scene = planner.Scene(parts, settled, scene.walls)
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=scene.walls, placement=dict(placement, pieces_above=None))
        done = 0
        for target in sorted(small, key=lambda i: (i != aim, taken[i])):
            beside, gap = close_to(scene, target)
            if done == pieces or not in_reach(scene.centre(target)) or planner.covered(scene, target) or only is None and gap > NEXT_TO:
                continue
            goals = continuation.places_free(scene, target, 'place', rng, args.goals if only is None else 2)
            if not goals:
                continue
            trial = FromRest(arm, scene, target, goals[0])
            tick, moment, worked = len(trial.demo.recorder.requested), Moment(trial), 0
            for number, there in enumerate(goals):
                row = answer(args, slot, moment, target, there, number, state_of(f'{label}-{placed}-p{target}', tick, f'{name}/none', target, there, 'close to a large piece: from rest', from_rest=True), whole, 'on the way')
                rows.append(dict(row, piece=target, long_mm=round(longest[target] * 1e3, 1), beside=beside, gap_mm=round(gap * 1e3, 1), beside_mm=round(longest[beside] * 1e3, 1) if beside is not None else None))
                worked += row['result'] == 'saved'
                if not worked and number == 0 and 'no plan' in row['result']:
                    break  # Another goal would hardly help the grasp.
            done += bool(worked)
            taken[target] += 1


def test_places(args, arm, name, rows):
    """A place from rest for every piece that ``--tests`` lists on this pile, in the scene of its recording there, and, as ``hard``, for the uncovered ones within reach that could not be grasped there."""
    listed = [row for row in json.loads(args.tests.read_text()) if row['trajectory'].split('/')[0] == name]
    wanted = [(row['target'], row['name'], False) for row in listed]
    recording = load_trajectory(args.tests.parent / 'data/trajectories' / listed[0]['trajectory'], piles=args.data / 'piles', robots=args.data / 'robot')
    scene = planner.Scene(recording.pile.part_bytes, np.asarray(recording['body_poses_xyz_wxyz'][0], float), recording.static_boxes)
    whole = {key: recording.doc[key] for key in ('pile_id', 'pile_sha256', 'robot_sha256', 'seed', 'static_boxes')} | dict(placement=dict(recording.doc['placement'], pieces_above=None))
    for row in json.loads((args.tests.parent / 'states' / f'{name}.json').read_text())['rows']:
        if row['result'] != 'works' and not planner.covered(scene, row['target']) and in_reach(scene.centre(row['target'])) and row['target'] not in [target for target, *_ in wanted]:
            wanted.append((row['target'], None, True))
    kept = args.out / 'states' / f'{name}{"-hard" * args.hard}.part'  # What is done of a pile that was cut off.
    rows.extend(json.loads(kept.read_text()) if kept.exists() else [])
    slot, wanted = Slot(), [row for row in wanted if row[2] == args.hard and row[0] not in [done['piece'] for done in rows]]
    for target, source, hard in wanted:
        since = time.time()
        rng, centre = np.random.default_rng([args.seed, 11, zlib.crc32(name.encode()), target]), scene.centre(target)[:2]
        goals = [goal for goal in continuation.places_free(scene, target, 'place', rng, 40) if AWAY[0] <= math.dist(goal, centre) <= AWAY[1]][:GOALS_TRIED]
        if not goals:
            rows.append(dict(piece=target, source=source, hard=hard, result='no free goal at that distance'))
            continue
        moment, tried = None, []
        for number, goal in enumerate(goals):
            if moment is None:
                trial = FromRest(arm, scene, target, goal)
                tick, moment = len(trial.demo.recorder.requested), Moment(trial)
            row = answer(args, slot, moment, target, goal, number, state_of(f'{name}-test-p{target}', tick, f'{name}/none', target, goal, 'test: from rest', source_state='recording', from_rest=True), whole, 'on the way')
            if row['result'] == 'saved':
                break
            tried.append(row['result'])
            if time.time() - since > PIECE_S * args.patience:
                break
        rows.append(dict(row, piece=target, source=source, hard=hard, tried_before=tried, to_goal_mm=round(math.dist(goal, centre) * 1e3, 1), pieces=len(scene.clouds)))
        print(time.strftime('%H:%M:%S'), name, target, source, row['result'][:70], round(time.time() - since), 's', flush=True)
        kept.write_text(json.dumps(rows, default=float))
    kept.unlink(missing_ok=True)


def wrong_places(args, arm, name, rows):
    """A piece beside the told one is in the jaws: just lifted, or carried part of the way to the told one's goal. It is let go of at once, then comes the whole place of the told piece."""
    pile, rng = load_pile(args.data / 'piles' / name), np.random.default_rng([args.seed, 13, zlib.crc32(name.encode())])
    for _ in range(PLACE_TURNS):
        placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
        scene = planner.place_scene(pile.part_bytes, pile.poses, [], int(rng.integers(len(pile.poses))), *placement.values())  # An open table, as on the play page.
        if planner.base_is_clear(arm, scene):
            break
    else:
        raise planner.NoPlan('the pile overlaps the robot base')
    scene = planner.Scene(pile.part_bytes, np.asarray(Demonstration(arm, scene, 'place', 0, dict(goal=np.zeros(2))).world.poses(), float), scene.walls)
    whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=scene.walls, placement=dict(placement, pieces_above=None))
    slots, done = (Slot(), Slot()), 0
    usable = [int(i) for i in rng.permutation(len(scene.clouds)) if in_reach(scene.centre(i)) and not planner.covered(scene, i)]
    for held in usable:
        if done == args.pieces:
            break
        told = min((i for i in usable if i != held), key=lambda i: cKDTree(scene.clouds[i]).query(scene.clouds[held])[0].min(), default=None)
        seed, options = grasping.recorded_grasps(arm, scene, held, np.r_[scene.centre(held), arm.site(arm.home)[3:]])
        obstacles = grasping.Obstacles(scene, held)
        grasp = next((found for option in options[:80] if (found := grasping.fit(arm, obstacles, option, seed)) is not None), None)
        goals = continuation.places_free(scene, told, 'place', rng, 1) if grasp is not None and told is not None else []
        if not goals:
            continue
        try:
            trial = Held(arm, scene, held, grasp)
            if not trial.holds():
                continue
        except demo_recorder.Failed:
            continue
        trial.demo.scene = planner.Scene(scene.parts, np.asarray(trial.demo.world.poses(), float), scene.walls)
        trial.begin(60.)
        lifted, done = Moment(trial), done + 1
        for number, carried in enumerate((False, True)):
            trial = slots[0].begin(lifted)
            recorder, share = trial.demo.recorder, 0.
            recorder.phase = 'transport'
            if carried:
                path = planner.carry_path(arm, arm.site(trial.demo.world.joints()), grasp['heading'], grasp['pitch'], trial.demo.pose, trial.demo.cloud, np.asarray(goals[0]), recorder.request)
                if path is None:
                    continue
                share, tree = rng.uniform(.25, .8), cKDTree(trial.demo.scene.others(held))
                way = [np.asarray(q, float) for q in path[0]][:max(2, round(share * len(path[0])))]
                if any(arm.hits(q, tree, touch=True) for q in way[::4]) or not arm.passes_itself(way[::4]):
                    rows.append(dict(piece=told, held=held, carried=carried, result='no free way with the wrong piece'))
                    continue
                recorder.move(way, max(.8, 1.5 * share * math.dist(goals[0], scene.centre(held)[:2]) / .16))
            recorder.hold(rng.uniform(0., 1.))
            while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
                recorder.tick()
            trial.begin(60.)
            now = planner.Scene(scene.parts, np.asarray(trial.demo.world.poses(), float), scene.walls)
            up = float(now.clouds[held][:, 2].min() - planner.TABLE_Z)
            state = state_of(f'{name}-wrong{args.seed}-h{held}-{number}', len(recorder.requested), f'{name}/none', held, goals[0], 'wrong piece in the jaws: ' + ('carried off' if carried else 'just lifted'))
            row = answer(args, slots[1], Moment(trial), told, goals[0], 0, state, whole, 'touching others', own=False, wrong=arm)
            rows.append(dict(row, piece=told, held=held, carried=carried, share=round(share, 2), up_mm=round(up * 1e3, 1)))


def far_places(args, arm, name, rows):
    """Whole places from rest as they are asked for on the play page: an open table, the robot anywhere round the pile, the goal far out (two of three) or the piece."""
    pile, rng, slot = load_pile(args.data / 'piles' / name), np.random.default_rng([args.seed, 17, zlib.crc32(name.encode())]), Slot()
    for placed in range(args.placements):
        far_goal = (placed + zlib.crc32(name.encode())) % 3 > 0
        for _ in range(PLACE_TURNS):
            aim = int(rng.integers(len(pile.poses)))
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*(planner.REACH if far_goal else FAR))), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [], aim, *placement.values())
            if planner.base_is_clear(arm, scene):
                break
        else:
            rows.append(dict(result='the pile overlaps the robot base'))
            continue
        scene = planner.Scene(pile.part_bytes, np.asarray(Demonstration(arm, scene, 'place', aim, dict(goal=np.zeros(2))).world.poses(), float), [])
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=[], placement=dict(placement, pieces_above=None))
        reach, done = planner.REACH if far_goal else FAR, 0
        usable = [int(i) for i in rng.permutation(len(scene.clouds)) if reach[0] <= np.hypot(*scene.centre(i)[:2]) <= reach[1] and abs(math.atan2(scene.centre(i)[1], scene.centre(i)[0])) <= planner.AZIMUTH and not planner.covered(scene, i)]
        for target in usable[:4]:
            if done == args.pieces:
                break
            goals = continuation.places_free(scene, target, 'place', rng, 1, radii=FAR if far_goal else (.15, FAR[1]))
            if not goals:
                continue
            trial = FromRest(arm, scene, target, goals[0])
            tick = len(trial.demo.recorder.requested)
            row = answer(args, slot, Moment(trial), target, goals[0], 0, state_of(f'{name}-far{args.seed}-{placed}-p{target}', tick, f'{name}/none', target, goals[0], 'far out: from rest', from_rest=True), whole, 'on the way')
            rows.append(dict(row, piece=target, far='goal' if far_goal else 'piece', goal_mm=round(math.hypot(*goals[0]) * 1e3), piece_mm=round(float(np.hypot(*scene.centre(target)[:2])) * 1e3), pieces=len(scene.clouds)))
            done += row['result'] == 'saved'


def camera_off(arm, joints, centre):
    """Metres from the wrist camera to ``centre``."""
    hand = np.asarray(arm.world.arm_fk(list(map(float, joints)))[4], float)
    return float(np.linalg.norm(arm.camera.centre(hand) - centre))


def stands_over(arm, scene, target, rng):
    """Joints of an open hand that stands over or beside ``target``, the camera ``STANDS`` metres from it, with a free straight way there from home. None if there is none."""
    seed, options = grasping.recorded_grasps(arm, scene, target, np.r_[scene.centre(target), arm.site(arm.home)[3:]])
    obstacles, tree = grasping.Obstacles(scene, target), cKDTree(np.vstack(scene.clouds))
    grasp = next((found for option in options[:80] if (found := grasping.fit(arm, obstacles, option, seed)) is not None), None)
    if grasp is None:
        return None
    for _ in range(40):
        way, aside = rng.uniform(-math.pi, math.pi), rng.uniform(0., .07)
        there = grasping.move_hand(arm, np.r_[grasp['grip'][:5], arm.home[5]], (aside * math.cos(way), aside * math.sin(way), rng.uniform(.04, .14)))
        if there is None:
            continue
        there = np.r_[there[:5], arm.home[5]]
        there[4] += math.radians(rng.uniform(-60., 60.))  # As a hand that has not turned to the piece yet.
        inside = np.asarray(arm.world.arm_limits(), float)
        if (there < inside[:, 0] + .02).any() or (there[:5] > inside[:5, 1] - .02).any() or not STANDS[0] + .003 < camera_off(arm, there, scene.centre(target)) < STANDS[1] - .003:
            continue
        home = np.asarray(arm.home, float)
        if arm.clear([home, there], tree) and arm.passes_itself([home, (home + there) / 2, there]):
            return there
    return None


def rested_places(args, arm, name, rows):
    """Whole places from an arm at rest: at home (one in three), or standing open over or beside the told piece. Ordinary goals, an open table, the robot anywhere round the pile."""
    pile, rng, slot = load_pile(args.data / 'piles' / name), np.random.default_rng([args.seed, 19, zlib.crc32(name.encode())]), Slot()
    avoid = {int(piece) for other, piece in json.loads(args.not_pieces.read_text()) if other == name} if args.not_pieces else set()
    at_home = zlib.crc32(name.encode()) % 3 == 0
    for placed in range(args.placements):
        for _ in range(PLACE_TURNS):
            aim = int(rng.integers(len(pile.poses)))
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [], aim, *placement.values())
            if planner.base_is_clear(arm, scene):
                break
        else:
            rows.append(dict(result='the pile overlaps the robot base'))
            continue
        scene = planner.Scene(pile.part_bytes, np.asarray(Demonstration(arm, scene, 'place', aim, dict(goal=np.zeros(2))).world.poses(), float), [])
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=[], placement=dict(placement, pieces_above=None))
        usable = [int(i) for i in rng.permutation(len(scene.clouds)) if int(i) not in avoid and in_reach(scene.centre(i)) and not planner.covered(scene, i)]
        for target in usable[:4]:
            goals = continuation.places_free(scene, target, 'place', rng, 1)
            there = None if at_home else stands_over(arm, scene, target, rng)
            if not goals or there is None and not at_home:
                rows.append(dict(piece=target, result='no free goal' if not goals else 'no free place for a standing hand'))
                continue
            trial = FromRest(arm, scene, target, goals[0])
            recorder = trial.demo.recorder
            if there is not None:
                recorder.phase = 'move'
                recorder.move([there], 2.5)
                recorder.hold(rng.uniform(.4, 1.5))
                while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
                    recorder.tick()
                moved = np.linalg.norm(np.asarray(trial.demo.world.poses(), float)[:, :3] - scene.poses[:, :3], axis=1).max()
                off = camera_off(arm, trial.demo.world.joints(), planner.box_centre(trial.demo.points()))
                if moved > .001 or not STANDS[0] < off < STANDS[1]:
                    rows.append(dict(piece=target, result='the hand on its way there moved a piece' if moved > .001 else 'the camera is not as far as meant'))
                    continue
                trial.begin(60.)
            off = camera_off(arm, trial.demo.world.joints(), planner.box_centre(trial.demo.points()))
            made = 'from rest: at home' if at_home else 'from rest: stands over the pile'
            row = answer(args, slot, Moment(trial), target, goals[0], 0, state_of(f'{name}-rest{args.seed}-{placed}-p{target}', len(recorder.requested), f'{name}/none', target, goals[0], made, from_rest=True), whole, 'on the way')
            rows.append(dict(row, piece=target, made=made, camera_mm=round(off * 1e3, 1), pieces=len(scene.clouds)))
            if row['result'] == 'saved':
                break


def one_job(job):
    yield_to_plays()
    args, name = job
    path, rows, began = args.out / 'states' / f"{name.replace(':', '-')}.json", [], time.process_time()
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 3600.
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        arm.slanted = True  # Goals far out are beyond an upright hand.
        if args.play:
            play_job(args, arm, name, rows)
        elif args.tests:
            test_places(args, arm, name.split(':')[0], rows)
        elif args.rested:
            rested_places(args, arm, name, rows)
        elif args.far:
            far_places(args, arm, name, rows)
        elif args.wrong:
            wrong_places(args, arm, name, rows)
        else:
            crowded_places(args, arm, load_pile(args.data / 'piles' / name), name, np.random.default_rng([args.seed, 9, zlib.crc32(name.encode())]), rows, f'{name}-close{args.seed}', args.placements, args.pieces)
    except Exception as error:  # noqa: BLE001 - one job must not stop the others; the file tells it.
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    path.write_text(json.dumps(dict(job=name, rows=rows, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
    return name, sum('saved' in row for row in rows), 'of', len(rows), dict(Counter(row['result'][:70] for row in rows)), round(time.process_time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--play', type=Path)
    parser.add_argument('--at', type=float, nargs='*', default=[2.5, 3.5, 4.5, 6.5, 8.5])
    parser.add_argument('--parts', nargs='+', choices=('at', 'rest', 'held', 'turned'), default=['at', 'rest', 'held', 'turned'], help='with --play: only these')
    parser.add_argument('--late', type=float, default=LATE, help='with --play: seconds of it after which a moment is taken up from what the page kept shortly before, not repeated from the start')
    parser.add_argument('--last', type=int, default=LAST, help='with --play: camera frames before such a moment at which it is taken up')
    parser.add_argument('--shove', action='store_true', help='where no usual grasp works: again with fingers that shove neighbours aside, slanted jaws, wider pieces and finer leans, as on the play page')
    parser.add_argument('--others', type=int, default=2, help='with --play: other goals asked from each of the moments --at')
    parser.add_argument('--held', type=int, default=16)
    parser.add_argument('--turned', type=int, default=4)
    parser.add_argument('--wrong', action='store_true', help='with --not-piles: another piece than the told one is in the jaws')
    parser.add_argument('--far', action='store_true', help='with --not-piles: goals or pieces 26 to 33 cm from the robot, on an open table')
    parser.add_argument('--rested', action='store_true', help='with --not-piles: ordinary goals, the arm at home or standing open over the pile, the camera 95 to 200 mm from the piece; one answer a placement')
    parser.add_argument('--not-pieces', type=Path, help='with --rested: a JSON list of [pile, piece] that must not be taught')
    parser.add_argument('--crowded', action='store_true')
    parser.add_argument('--hard', action='store_true', help='with --tests: only the pieces of these piles that could not be grasped')
    parser.add_argument('--evaluation', action='store_true', help='mark what is saved \"evaluation only\"')
    parser.add_argument('--tests', type=Path, help='STARTS.json of grasps from rest, its recordings in data beside it and what was tried in states: the same pieces as places, for measuring only')
    parser.add_argument('--not-piles', type=Path, nargs='+', help='files that name piles never to be used, in any form')
    parser.add_argument('--piles', type=int, default=40)
    parser.add_argument('--pieces', type=int, default=2)
    parser.add_argument('--placements', type=int, default=2)
    parser.add_argument('--goals', type=int, default=None)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--patience', type=float, default=3.)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if bool(args.play) + args.crowded + args.wrong + args.far + args.rested + bool(args.tests) != 1 or (args.crowded or args.wrong or args.far or args.rested) and not args.not_piles:
        parser.error('one of --play, --tests, or --crowded or --wrong with --not-piles')
    args.validation, args.goals = bool(args.tests) or args.evaluation, args.goals or (10 if args.play else 2)  # Test places are marked "evaluation only".
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    if args.play:
        pile = json.loads((args.play / 'play.json').read_text())['pile']
        if pile in names or not int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5:
            parser.error(f'{pile} is only for measuring')
        jobs = ['rest:0'] + [f'at:{at:g}' for at in args.at] + ['rest:1', 'rest:2', 'held:0', 'held:1'] + [f'turned:{n}' for n in range(args.turned)]
        jobs = [job for job in jobs if job.split(':')[0] in args.parts]
    elif args.tests:
        jobs = [name + ':hard' * args.hard for name in sorted({row['trajectory'].split('/')[0] for row in json.loads(args.tests.read_text())})]
    else:
        banned, jobs = set(names).union(*(planner_names(path) for path in args.not_piles)), []
        piles = sorted(path.parent.name for path in (args.data / 'piles').glob('pile_*/pile.json'))
        for i in np.random.default_rng(args.seed).permutation(len(piles)):
            name = piles[i]
            if len(jobs) == args.piles:
                break
            if name in banned or not int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5:
                continue
            if 40 <= len(json.loads((args.data / 'piles' / name / 'pile.json').read_text())['plan']) <= 170 and load_pile(args.data / 'piles' / name).sha256 not in hashes:
                jobs.append(name)
    todo = [name for name in jobs if not (args.out / 'states' / f"{name.replace(':', '-')}.json").exists()]
    print(len(jobs), 'jobs;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_job, [(args, name) for name in todo], chunksize=1):
            print(time.strftime('%H:%M:%S'), *row, flush=True)


if __name__ == '__main__':
    main()
