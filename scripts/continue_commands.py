"""Planner corrections for all commands from states in the middle of recordings: the same state, many commands, targets and goals.

usage: continue_commands.py DATA OUT [--states 100] [--seed 1] [--processes 8] [--commands view place push grasp] [--own-only]
       continue_commands.py DATA OUT --attempts FOLDER [--decisions 4] ...

Each state is one random moment of one successful training recording, most with the hand shifted 5 to 40 mm, or with
``--attempts`` a decision of a policy's attempt. The piles take
turns. From exactly that state so101.command_continuation goes on with the recording's own command and with others: another
piece, another goal, another command. What the recorder's own check accepts is saved as a correction (see
docs/PLANNER_CORRECTIONS.md) in OUT/trajectories; all variants of a state share ``correction.same_state.id``. OUT/states
has a file for each state with everything tried, so a run can be continued. DATA is only read.
"""
import argparse
import hashlib
import heapq
import itertools
import json
import math
import multiprocessing
from multiprocessing.pool import ThreadPool
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')  # Must precede numpy.

import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from planner_takeover import OTHER_BUILD, PATIENT_S, Moment, advance, at_decision, at_frames
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.correction_selection import FARTHEST_ORDER, MOST_RISE, MOST_SPREADS, spreads
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import Slot
from so101.grasp_continuation import LEVER, aim, arm_touches, both_jaws_press, move_hand, shut, turn_between
from so101.other_targets import ANGLE, APART, directions
from so101.policy_trial import PolicyTrial, next_frame_tick
from so101.sft_view import SftView, current, upcoming_piles
from so101.trajectory_data import BOX_GOAL, load_trajectory, save_trajectory

COMMANDS = ('view', 'place', 'push', 'grasp')
UNCHANGED = 'look', 'carry', 'carry on', 'go on', 'let go', 'as recorded'  # Kinds of answers that the planner still gives as before, or gives in the shape of recordings already.
SHIFTED, SHIFT_MM, UP_MM = .75, (5., 40.), (-10., 20.)  # Share of states with the hand shifted, how far sideways, and how far up.
LEAST_PIXELS = 600  # Of another target in the wrist image, so that there is something to tell the targets apart by.
FINGER = .012  # Metres of room round a finger that comes down behind a crowded piece.
WITHIN = .1, .33  # Metres from the arm's axis: farther pieces are out of reach.
OFTEN = dict(view=.3, place=1., push=1., grasp=1.)  # How often another command is asked, relative to the others.
# Physics seconds for one way tried, and seconds after which no more ways are tried for one command. A place moves the arm for
# 15 s and more, and in a pile of a hundred pieces that alone takes a minute.
TRY_S = dict(view=60., grasp=75., push=90., place=150.)
ANSWER_S, STATE_S = dict(view=120., grasp=200., push=240., place=360.), 900.  # And no more commands for one state.
NEAR = .04  # Metres from hand to piece.
# What the planner allows itself where nothing gentler works, step by step, as in ``so101/play/table.py``: metres by which its fingers shove neighbours aside, jaws that close at a slant to the piece's sides, wider pieces, finer leans.
TWISTS, WIDEST = tuple(math.radians(degrees) for degrees in (0, 15, -15, 30, -30)), .026
LEANS = tuple(math.radians(degrees) for degrees in (0, -7.5, 7.5, -15, 15, -22.5, 22.5, -30, 30, -37.5, -45, -52.5, -60, 37.5, 45))
SHOVES = (dict(by=.006), dict(by=.008), dict(by=.008, twists=TWISTS), dict(by=.008, width=WIDEST), dict(by=.01), dict(by=.01, pitches=LEANS, twists=TWISTS, width=WIDEST))
MOST_GRASPS = 6  # Failed grasps after which the planner takes no further step.
SHOVED = .020, .005, 8  # Metres that a neighbour may be shoved at most, and pieces that may be shoved farther than the second.
# Metres to the goal and seconds, for moments near a push. There the hand is low between pieces: it moves less, and never down.
STILL_TO_GO, BEFORE_STROKE_S, PUSH_SHIFT_MM = .02, .6, (5., 20.)
HELD_UP, SET_DOWN, LET_GO = .015, .008, .1  # Metres above its lowest place, and radians the jaws have opened, for places that went wrong near the goal.
# Moments to close the jaws or let the piece down at once: millimetres off, degrees turned, seconds before the recording does it, share that first stands still, and for how long.
NOW_MM, NOW_TURN_DEG, NOW_S, STILL, STILL_S = (0., 4.), 4., .2, .5, (.5, 3.)
BESIDE, BESIDE_UP = .04, .03  # With --around: metres level from a piece's middle, and above the table, within which a hand is down beside it.
HANG_UP_MM, HANG_OFF_MM, HANG_S, HANG_HIGH_MM = (5., 40.), (0., 10.), (.2, 3.), 30.  # With --hanging: a held piece's height above the table, how far it is off its goal, how long the hand stands there; and above what every fourth one is.
LOWER_OFF_MM, LOWER_UP_MM, SINKING = (3., 15.), (10., .8, 36.), .010  # With --lowering: how far a piece is off its goal; its height above the table, at least, so much more for each millimetre off, and at most; metres a second that the hand sinks.
# With --endings: a held piece's height above the table; how far aside half of the hands are carried; goals this near count as right below, the others are this far off;
# millimetres off its goal that a piece may end at most; metres from the recording's own goal within which moments are taken.
END_UP_MM, END_SHIFT_MM, END_RIGHT_MM, END_OFF_MM, END_ERROR_MM, END_NEAR = (5., 50.), (3., 15.), 3., (5., 16.5, 35.), 4., .06
# With --after-pick: metres that a piece's lowest point must have risen, and how near its surface must be to the grasp site, to count as picked up; how far that may be when it is out of the hand; from its goal within which opened jaws mean to let it go there. Out of the hand it must have moved so far, in metres, to count as another situation.
PICKED, CAUGHT, OUT_OF_HAND, NEAR_GOAL = .005, .012, .02, .05
OUT, MOVED = ('lost', 'let go beside'), .010
OPENS_OFF, LAST_S = .005, 2.  # And metres from its goal, at least, at which a plan is about to let the piece go, and seconds before the piece is out of the hand in which such plans count.
# With --before-push: metres from the middle of the jaws to a piece's surface at which they meet it; radians off its far side that still count as behind it; seconds before that of moments, at least, at most and best; metres that must be left to the goal;
# how near a hand stands at the piece; and less than this of a plan's way towards the goal is hesitating. From recordings: how near the hand is, and millimetres that it is carried aside and up.
MEETS, BEHIND, SOON_S, TO_GO, AT_PIECE, HARDLY = .009, math.radians(45), (.5, 3.5, 2.), .015, .015, .010
STROKE, AT_ONCE = .004, .012  # Metres that a stroke moves the piece at least, and from the hand to a piece it is about to touch.
LEAVES = .025, .100  # Metres from a piece to a hand that leaves it, and to one that is gone.
CLOSE_BY, ASIDE_MM, HIGHER_MM = (.010, .042), (0., 30.), (0., 20.)
# With --above: millimetres from the top of a piece up to the middle of the jaws, and level from its middle; degrees that the hand is turned from the recorded grasp; seconds it then stands still;
# metres that it is carried at most; radians between the two pushes, at least, where there is room and otherwise.
ABOVE_MM, OVER_MIDDLE_MM, ABOVE_TURN_DEG, ABOVE_S, CARRIED, OPPOSITE = (15., 80.), 8., 60., (.2, 1.), .07, (math.radians(150), math.radians(120))
MID_STROKE, PAST_MM = (.3, .65, .015), (2., 16.)  # With --mid-stroke: share of the way that the piece has gone, and metres that it still has to go; millimetres that the fingertips are told to be past its middle, of which they get about half, as the piece moves along with them.
LOW_S = 1.2  # Seconds before the jaws close, settling included, in which the hand is low.
BLEND = 250  # Ticks over which PolicyTrial shifts the hand.
CLOSE_MM, BELOW_MM, HELD_LOW = (5., 30.), (0., 4.), .003  # Millimetres from a held piece to goals asked for with --close-goals, and to the one it is over already; metres that it is held up at least.
# With --empty: how far aside and too high the jaws close, as measured where policies missed; ways to miss that are tried; seconds after they begin to close at which
# they are shut; how far into the way across; radians and seconds that they open to lose a piece; and seconds after that before the decision, so that what a policy sees of the past does not show it.
MISS_MM, MISS_UP_MM, MISS_TRIES, SHUT_S, EMPTY_S, DROP_RAD, DROP_S, UNSEEN_S = (4., 18.), (1., 10.), 4, 1.1, 1.5, .35, .4, .5
# With --missed: how a policy's strokes missed, in about the shares 12, 9, 6; millimetres too high, past the edge of the piece (half the width of the shut jaws comes on top), at most aside, and back;
# seconds from the beginning of the stroke to the decision, and millimetres that the piece has moved in the recording by then and still has to go, at least.
MISSED = ('too high', 'beside', 'short', 'too high', 'beside', 'too high', 'beside', 'short', 'too high')
OVER_MM, PAST_EDGE_MM, JAWS_MM, MOST_ASIDE_MM, BACK_MM, STRUCK_S, STRUCK_MM, STILL_LEFT_MM = (4., 12.), (3., 12.), 12., 60., (4., 15.), .3, 8., 10.
# With --after-stroke: seconds after the last stroke; millimetres to the goals ahead, most and some; radians off the way it went.
AFTER_S, FAR_MM, SMALL_MM, FAR_SHARE, TURNED = .6, (30., 40.), (13., 20.), .75, .7
BESIDE_GOAL_MM = 10.  # With --beside-goal: goals for a piece that rests at its own are at least this far away.
A_LITTLE, MOSTLY_LOW = .013, .75  # Metres above that, within which this share of those pieces is held.


def miss_piece(arm, recording, number, rng):
    """Two episodes at the same moment of a push's first stroke: ``(how it missed, tick, missing one, moving one, late)``.

    In the first the hand made the stroke without ever touching the piece: too high, beside it, or it stopped short, in the shares in which policies
    were seen to miss. In the second, the recording itself, the piece moves.
    """
    phases, ticks, targets = recording['tick_phase'], recording.observation_ticks, recording['requested_joint_targets_rad']
    build, limits, piece = dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), np.asarray(arm.world.arm_limits(), float), recording.command['target_index']
    strokes = np.flatnonzero(phases == 'push')
    first = int(strokes[0])
    last = first + int(np.argmin(np.r_[phases[first:] == 'push', False]))
    where = recording['body_poses_xyz_wxyz'][:, piece, :2].astype(float)
    moves = ticks[:len(where)][np.linalg.norm(where - where[int(np.searchsorted(ticks, first))], axis=1) > STRUCK_MM / 1e3]
    left = np.linalg.norm(where - np.asarray(recording.command['goal_xy']), axis=1) * 1e3
    usable = ticks[:len(where)][(ticks[:len(where)] > max(moves[0] if len(moves) else last, first + round(STRUCK_S / DT))) & (ticks[:len(where)] < last) & (left > STILL_LEFT_MM)]
    if not len(usable):
        raise ValueError('no moment of the first stroke that fits')
    begin = int(ticks[ticks <= first][-1])
    hand, ahead = arm.site(targets[begin - 1]), arm.site(targets[last - 1])[:2] - arm.site(targets[first])[:2]
    ahead = ahead / np.linalg.norm(ahead)
    side = np.array([-ahead[1], ahead[0]])
    how = MISSED[number % len(MISSED)]
    for go in range(MISS_TRIES):
        tick = int(rng.choice(usable))
        up, aside, back = 0., 0., 0.
        if how == 'too high':
            up = rng.uniform(*OVER_MM) + 2 * go
        elif how == 'beside':
            across = (recording_cloud(recording, begin)[:, :2] - hand[:2]) @ side  # Past the edge of the piece on the side where there is less of it.
            aside = (across.max() * 1e3 + JAWS_MM + rng.uniform(*PAST_EDGE_MM) + 3 * go) if across.max() < -across.min() else (across.min() * 1e3 - JAWS_MM - rng.uniform(*PAST_EDGE_MM) - 3 * go)
            if abs(aside) > MOST_ASIDE_MM:
                raise ValueError('the piece is too wide to go beside it')
        else:
            back = rng.uniform(*BACK_MM) + 3 * go
        moved = move_hand(arm, targets[begin - 1], np.array([*(side * aside - ahead * back), up]) / 1e3)
        if moved is None:
            continue
        late = dict(moment_of(recording, begin), joint_offset=[*(moved - targets[begin - 1][:5]).tolist(), 0.])
        missing, offset = PolicyTrial(arm, recording, None, late, build), np.asarray(late['joint_offset'])
        for now in range(begin, tick):
            missing._tick(np.clip(targets[begin - 1 if how == 'short' else now] + offset, limits[:, 0], limits[:, 1]))
        gone = np.linalg.norm(np.asarray(missing.demo.centre())[:2] - np.asarray(missing.first)[:2])
        if not missing.demo.recorder.touched_target and gone < 5e-4:
            break
    else:
        raise ValueError('the hand touches the piece all the same')
    moving = PolicyTrial(arm, recording, None, moment_of(recording, tick), build)
    there, here = arm.site(moving.demo.recorder.q[-1])[:3], arm.site(missing.demo.recorder.q[-1])[:3]
    off = (here - there) * 1e3
    return dict(how=how, up_mm=round(float(off[2]), 1), aside_mm=round(float(abs(off[:2] @ side)), 1), short_mm=round(float(-off[:2] @ ahead), 1)), tick, missing, moving, late


def recording_cloud(recording, tick):
    """Surface points of the target at this tick."""
    piece = recording.command['target_index']
    pose = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording.observation_ticks, tick)), piece].astype(float)
    return planner.surface_points(recording.pile.part_bytes[piece]) @ planner.rotation(pose[3:]).T + pose[:3]


def missed_states(args, arm, name, seed, rng):
    """The two states of ``miss_piece``, as ``explore`` takes them. They share ``twin``."""
    recording = load_trajectory(args.data / 'trajectories' / name)
    miss, tick, missing, moving, late = miss_piece(arm, recording, seed, rng)
    twin = f"push-{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} {late}'.encode()).hexdigest()[:10]}"
    yield from twin_states(recording, name, seed, tick, twin, ('missed', missing, late, dict(miss=miss)), ('moving', moving, moment_of(recording, tick), {}))


def twin_states(recording, name, seed, tick, twin, *sides):
    for made, trial, late, more in sides:
        def repeats(again, trial=trial):
            for _ in range(100):
                trial._tick(trial.demo.recorder.request)
                again._tick(again.demo.recorder.request)
            return np.array_equal(trial.demo.recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
        yield recording, trial, dict(id=f'{twin}-{made}', recording=name, late=late, tick=tick, policy_from_tick=tick, shift_mm=0., seed=seed, weights=dict(name='recording'), source_state='recording', made=made, twin=twin,
                                     **more), at_frames(recording['requested_joint_targets_rad'], tick, 50), repeats


def struck_state(args, arm, name, seed, rng):
    """The moment right after a recorded push's last stroke, the piece at its goal and the hand about to leave."""
    recording = load_trajectory(args.data / 'trajectories' / name)
    phases, ticks = recording['tick_phase'], recording.observation_ticks
    ends = int(np.flatnonzero(phases == 'push')[-1]) + 1
    tick = int(rng.choice(ticks[(ticks >= ends) & (ticks < ends + round(AFTER_S / DT))]))
    late = moment_of(recording, tick)
    trial = PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    state = f"{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} after a stroke'.encode()).hexdigest()[:10]}"
    found = next(twin_states(recording, name, seed, tick, state, ('after a stroke', trial, late, {})))
    found[2].pop('twin')  # One state with two goals.
    found[2]['id'] = state
    yield found


def goals_ahead(recording, scene, piece, tick, rng):
    """Goals for a piece that a stroke has just pushed: farther on in about the same direction, most of them ``FAR_MM`` away, some ``SMALL_MM``. By the recorder's rules for push goals."""
    ticks, phases = recording.observation_ticks, recording['tick_phase']
    begin = int(np.flatnonzero((phases[1:] == 'push') & (phases[:-1] != 'push') & (np.arange(1, len(phases)) < tick))[-1]) + 1
    path = recording['body_poses_xyz_wxyz'][:, piece, :2].astype(float)
    went = path[int(np.searchsorted(ticks, tick))] - path[int(np.searchsorted(ticks, begin))]
    centre, cloud, tree = scene.centre(piece)[:2], scene.clouds[piece], cKDTree(scene.others(piece)[:, :2])
    apart, found = FAR_MM if rng.random() < FAR_SHARE else SMALL_MM, []
    for _ in range(200):
        way, turn = rng.uniform(*apart) / 1e3, math.atan2(went[1], went[0]) + rng.uniform(-TURNED, TURNED)
        goal = centre + way * np.array([math.cos(turn), math.sin(turn)])
        if .14 <= np.linalg.norm(goal) <= .26 and abs(math.atan2(goal[1], goal[0])) < planner.AZIMUTH and tree.query(cloud[::3, :2] + goal - centre)[0].min() >= planner.PUSH_GAP and continuation.walled_in(scene, goal) == continuation.walled_in(scene, centre):
            found.append(goal.tolist())
            if len(found) == 4:
                break
    return found


def rest_of_recording(begin, recording, tick):
    """The recording's own ending from this very state, as ``goings`` gives an answer: the stroke goes on, or the piece has arrived and the hand leaves."""
    going = begin()
    demo, recorder = going.demo, going.demo.recorder
    demo.plan['goal'] = np.asarray(going.goal, float)
    for request, phase in zip(recording['requested_joint_targets_rad'][tick:], recording['tick_phase'][tick:]):
        recorder.phase, recorder.request = str(phase), np.asarray(request, float)
        recorder.tick()
    success, report = demo.push_result(going.first)
    going.recorder = recorder
    yield dict(kind='go on' if recording['tick_phase'][tick] == 'push' else 'finished', success=bool(success), why=None if success else 'the check did not pass', **report), going


def go_empty(arm, recording, number, rng):
    """Two episodes at the same moment of a place, shortly after the jaws have closed: ``(how, tick, empty one, holding one, late, shift in millimetres)``.

    In the first the piece is not in the hand, but the hand went on as if it were. Either the jaws closed beside it (three of four), the
    hand off sideways and too high as policies are when they miss, or they let it go on the way and shut again. The second is the recording itself.
    """
    phases, ticks, targets = recording['tick_phase'], recording.observation_ticks, recording['requested_joint_targets_rad']
    begins = {name: int(np.flatnonzero(phases == name)[0]) for name in ('close', 'transport', 'place')}
    build, limits = dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), np.asarray(arm.world.arm_limits(), float)
    first, last = begins['close'] + round(SHUT_S / DT), min(begins['transport'] + round(EMPTY_S / DT), begins['place'])

    def held(trial):
        return both_jaws_press(trial.demo.recorder) and grips(trial.demo.recorder)

    def missed(go):
        begin, tick = int(ticks[ticks <= begins['close']][-1]), int(rng.choice(ticks[(ticks >= first) & (ticks < last)]))
        late, joints = moment_of(recording, begin), targets[begin - 1]
        angle, shift, up = evenly(number + 7 * go), rng.uniform(*MISS_MM) + 3 * go, rng.uniform(*MISS_UP_MM) + 2 * go  # Farther each time that the piece was caught.
        moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, up]) / 1e3)
        if moved is None:
            return None
        late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
        return begin, tick, late, targets[:, 5], math.hypot(shift, up)

    def dropped(go):
        opens = int(rng.integers(first, last - round((DROP_S + UNSEEN_S) / DT)))
        begin, jaws, there = int(ticks[ticks <= opens][-1]), targets[:, 5].copy(), np.arange(opens, opens + round(DROP_S / DT))
        jaws[there] += DROP_RAD * np.sin(np.linspace(0., math.pi, len(there))) ** 2
        tick = int(rng.choice(ticks[(ticks >= there[-1] + round(UNSEEN_S / DT)) & (ticks < last + round(UNSEEN_S / DT))]))
        return begin, tick, moment_of(recording, begin), jaws, 0.

    how = missed if number % 4 else dropped
    for go in range(MISS_TRIES):
        if (chosen := how(go)) is None:
            continue
        begin, tick, late, jaws, shift = chosen
        empty, offset = PolicyTrial(arm, recording, None, late, build), np.asarray(late.get('joint_offset', np.zeros(6)))
        for now in range(begin, tick):
            empty._tick(np.clip(np.r_[targets[now, :5] + offset[:5], jaws[now]], limits[:, 0], limits[:, 1]))
        if not held(empty) and empty._lifted() < .002:
            break
    else:
        raise ValueError('the piece stays in the hand')
    holding = PolicyTrial(arm, recording, None, moment_of(recording, tick), build)
    if not held(holding):
        raise ValueError('the recording does not hold the piece there')
    return how.__name__, tick, empty, holding, late, shift


def empty_states(args, arm, name, seed, rng):
    """The two states of ``go_empty``, as ``explore`` takes them. They share ``twin``."""
    recording = load_trajectory(args.data / 'trajectories' / name)
    how, tick, empty, holding, late, shift = go_empty(arm, recording, seed, rng)
    twin = f"{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} {late}'.encode()).hexdigest()[:10]}"
    for made, trial, plan in ((how, empty, np.repeat(empty.demo.recorder.request[None], 50, 0)), ('holds', holding, at_frames(recording['requested_joint_targets_rad'], tick, 50))):
        def repeats(again, trial=trial):
            for _ in range(100):
                trial._tick(trial.demo.recorder.request)
                again._tick(again.demo.recorder.request)
            return np.array_equal(trial.demo.recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
        yield recording, trial, dict(id=f'{twin}-{made}', recording=name, late=late if made != 'holds' else moment_of(recording, tick), tick=tick, policy_from_tick=tick, shift_mm=shift if made == 'missed' else 0.,
                                     seed=seed, weights=dict(name='recording'), source_state='recording', made=made, twin=twin), plan, repeats


def moment_of(recording, tick):
    """``late`` for PolicyTrial at this observation tick."""
    phases = recording['tick_phase']
    begins = np.flatnonzero(np.r_[True, phases[1:] != phases[:-1]])
    begin = begins[begins <= tick][-1]
    phase = str(phases[tick])
    return dict(phase=phase, offset_s=float((tick - begin) * DT), occurrence=int((phases[begins[begins < begin]] == phase).sum()))


def draw_states(data, count, seed, commands, validation=False):
    """``(recording, seed)`` of the states: every round goes through all training piles in a new order, the commands take turns.

    With ``validation`` the piles are those of the present validation recordings instead, never ones kept for later sets.
    """
    names, hashes = reserved_piles(data)
    if validation:
        store = data / 'sft'
        report = SftView(store / 'revisions' / current(store)).report
        shown, coming = {key.split('/')[0] for key in report['validation_segments']}, upcoming_piles(store)
        allowed = lambda name, checksum: name in shown and name not in coming and checksum not in coming.values()
    else:
        allowed = lambda name, checksum: name not in names and checksum not in hashes
    rng, piles = np.random.default_rng(seed), {}
    for path in sorted((data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        doc = json.loads(path.read_bytes())
        if doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and allowed(doc['pile_id'], doc['pile_sha256']) and doc['command']['phrase'] in commands and doc['robot_sha256'] == ROBOT[6:70]:
            piles.setdefault(doc['pile_id'], {}).setdefault(doc['command']['phrase'], []).append(f'{doc["pile_id"]}/{doc["trajectory_id"]}')
    found, used, order = [], set(), []
    while len(found) < count:
        order = order or [sorted(piles)[i] for i in rng.permutation(len(piles))]
        own = piles[order.pop()]
        wanted = commands[len(found) % len(commands)]
        options = [name for name in own.get(wanted) or sum(own.values(), []) if name not in used] or sum(own.values(), [])
        name = options[rng.integers(len(options))]
        used.add(name)
        found.append((name, int(rng.integers(2 ** 31))))
    return found


def draw_places(data, sets, count, seed):
    """``(recording, seed)`` as from ``draw_states``, of the places in these evaluation sets, one of each pile in turn.

    Only piles of the present validation recordings that have no place of their own. The recordings are absolute paths.
    """
    shown = {name.split('/')[0] for name, _ in draw_states(data, 1000, 0, list(COMMANDS), True)}
    have = {name.split('/')[0] for name, _ in draw_states(data, 1000, 0, ['place'], True) if json.loads((data / 'trajectories' / name / 'trajectory.json').read_bytes())['command']['phrase'] == 'place'}
    rng, piles = np.random.default_rng(seed), {}
    for root in sets:
        for path in sorted((root.resolve() / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
            doc = json.loads(path.read_bytes())
            if doc['correction'].get('use') != 'evaluation only' or doc['pile_id'] not in shown:
                raise ValueError(f'not of an evaluation set: {path}')
            if doc['success'] and doc['command']['phrase'] == 'place' and doc['pile_id'] not in have:
                piles.setdefault(doc['pile_id'], []).append(str(path.parent))
    turns = [[names[i] for i in rng.permutation(len(names))] for names in (piles[key] for key in sorted(piles))]
    return [(name, int(rng.integers(2 ** 31))) for names in itertools.zip_longest(*turns) for name in names if name][:count]


def stand_mid_stroke(arm, recording, number, rng):
    """An episode in the middle of a stroke, the hand carried off the back of the piece over the last half second. As ``stand``, and how it is off.

    A policy's strokes stop half-way: the fingertips slide over the piece at the usual height, or the hand just stops behind it. ``number`` takes these in turn.
    """
    ticks, target, goal = recording.observation_ticks, recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud = planner.surface_points(recording.pile.part_bytes[target])
    middles = np.array([planner.box_centre(cloud @ planner.rotation(pose[3:]).T + pose[:3])[:2] for pose in recording['body_poses_xyz_wxyz'][:, target].astype(float)])
    way, left = goal - middles[0], np.linalg.norm(goal - middles, axis=1)
    done = (middles - middles[0]) @ way / (way @ way)
    stroke = recording['tick_phase'][np.minimum(ticks, len(recording['tick_phase']) - 1)] == 'push'
    usable = np.flatnonzero(stroke & (ticks > 300 + BLEND) & (done > MID_STROKE[0]) & (done < MID_STROKE[1]) & (left > MID_STROKE[2]))
    if not len(usable):
        raise ValueError('no moment in the middle of a stroke')
    made = ('past the middle', 'to one side', 'past the middle', 'stopped behind it')[number % 4]
    for _ in range(20):
        at = int(rng.choice(usable))
        tick = int(ticks[at])
        toward = (goal - middles[at]) / left[at]
        joints = recording['requested_joint_targets_rad'][tick - 1]
        behind = float((arm.site(joints)[:2] - middles[at]) @ toward)  # Negative while the hand is behind the piece.
        past = rng.uniform(*PAST_MM) if rng.random() < .85 else rng.uniform(PAST_MM[1], 24.)
        along, aside, up = {'past the middle': (past / 1e3 - behind, rng.uniform(-.005, .005), rng.uniform(.001, .005)),  # The hand moves on over the piece, a little higher than it pushes.
                            'to one side': (rng.uniform(0., .004), rng.choice((-1, 1)) * rng.uniform(.005, .012), rng.uniform(0., .003)),
                            'stopped behind it': (rng.uniform(-.004, .002), rng.uniform(-.003, .003), rng.uniform(0., .005))}[made]
        shift = np.r_[along * toward + aside * np.array([-toward[1], toward[0]]), up]
        moved = move_hand(arm, joints, shift)
        if moved is not None:
            late = dict(moment_of(recording, tick), joint_offset=[*(moved - joints[:5]).tolist(), 0.])
            return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, float(np.linalg.norm(shift[:2]) * 1e3), f'in the middle of a stroke, {made}'
    raise ValueError('no moment from which the hand can be shifted')


def several_goals(scene, piece, hand, own, rng, round_deg=0.):
    """Goals in clearly different directions for a piece that a hand is about to come down at, with the recording's own if it goes with one that suits the hand.

    With ``round_deg`` one of them lies at least so far off the direction that suits the hand, which then has to go round the piece; [] if none does.
    """
    own = [float(v) for v in own] if own is not None and math.dist(own, scene.centre(piece)[:2]) > TO_GO else None
    for first in (own, None):
        goals = continuation.pushes_apart(scene, piece, hand, first, rng)
        if goals and max(off_course(hand, scene.centre(piece), goal) for goal in goals) >= math.radians(round_deg):
            return goals
    return []


def stand_before_push(arm, recording, rng, round_deg=0.):
    """An episode of a recorded push from when the hand, before it has touched the piece, is close by it: as recorded, or carried aside so that it is about to come down at another place. ``(trial, late, shift)``."""
    piece, ticks, phases = recording.command['target_index'], recording.observation_ticks, recording['tick_phase']
    first = int(np.flatnonzero(phases == 'push')[0])
    settled = int(np.flatnonzero(phases != 'settle')[0])
    cloud = planner.surface_points(recording.pile.part_bytes[piece])
    pose = recording['body_poses_xyz_wxyz'][0, piece].astype(float)
    tree = cKDTree(cloud @ planner.rotation(pose[3:]).T + pose[:3])
    joints = recording['tick_joint_positions_rad']
    scene = planner.Scene(tuple(recording.pile.part_bytes), recording['body_poses_xyz_wxyz'][0].astype(float), [])
    if planner.covered(scene, piece):
        raise ValueError('something lies on the piece')
    usable = [int(tick) for tick in ticks if max(settled, 300) + BLEND < tick < first and CLOSE_BY[0] <= tree.query(blade(arm, joints[tick].astype(float)))[0] <= CLOSE_BY[1] + .02]
    if not usable:
        raise ValueError('the hand is never close by before it touches')
    for _ in range(60):
        tick = int(rng.choice(usable))
        late, orders = moment_of(recording, tick), recording['requested_joint_targets_rad'][tick - 1]
        angle, shift = rng.uniform(0, 2 * math.pi), rng.uniform(*ASIDE_MM)
        moved = move_hand(arm, orders, np.array([math.cos(angle) * shift, math.sin(angle) * shift, rng.uniform(*HIGHER_MM)]) / 1e3)
        if moved is None or not CLOSE_BY[0] <= tree.query(blade(arm, np.r_[moved, orders[5]]))[0] <= CLOSE_BY[1]:
            continue
        if not several_goals(scene, piece, blade(arm, np.r_[moved, orders[5]]), recording.command['goal_xy'], rng, round_deg):  # Only where some goal suits the hand.
            continue
        late['joint_offset'] = [*(moved - orders[:5]).tolist(), 0.]
        return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift
    raise ValueError('no moment from which the hand can be carried aside')


def opposite_pushes(scene, piece, rng, one=False):
    """Two goals for a piece on opposite sides of it, or []. With ``one`` a single goal is given where there is no room for two."""
    for apart in OPPOSITE:
        for _ in range(4):
            if goals := continuation.pushes_around(scene, piece, rng, apart):
                return goals[:2]
    return continuation.places_free(scene, piece, 'push', rng, 1) if one else []


def stand_above(arm, recording, number, rng, one=False):
    """An episode of a recorded grasp or place with the hand carried straight above its piece, before anything is touched. ``(trial, late, shift, made)``. ``number`` takes the jaws' openings and the heights in turn."""
    piece, ticks, phases = recording.command['target_index'], recording.observation_ticks, recording['tick_phase']
    first, settled = int(np.flatnonzero(phases == 'close')[0]), int(np.flatnonzero(phases != 'settle')[0])
    scene = planner.Scene(tuple(recording.pile.part_bytes), recording['body_poses_xyz_wxyz'][0].astype(float), [])
    if planner.covered(scene, piece):
        raise ValueError('something lies on the piece')
    if scene.clouds[piece][:, 2].min() - planner.TABLE_Z > .005:  # Pushed, it would fall off what it lies on.
        raise ValueError('the piece lies up on others')
    if not WITHIN[0] < np.hypot(*scene.centre(piece)[:2]) < WITHIN[1]:
        raise ValueError('the piece is out of reach')
    if not opposite_pushes(scene, piece, rng, one):
        raise ValueError('no room for a push' if one else 'no room for pushes to opposite sides')
    opening, jaw = (('closed', planner.CLOSED), ('half open', (planner.CLOSED + arm.opened) / 2), ('open', arm.opened))[number % 3]
    height = ABOVE_MM[0] + (ABOVE_MM[1] - ABOVE_MM[0]) * ((number * .381966 + rng.uniform(0, .1)) % 1)  # Even over any few in a row.
    top, joints = scene.clouds[piece][:, 2].max(), recording['tick_joint_positions_rad']
    usable = [int(tick) for tick in ticks if max(settled, 300) + BLEND < tick < first]
    for _ in range(40):
        angle, off = rng.uniform(0, 2 * math.pi), rng.uniform(0, OVER_MIDDLE_MM) / 1e3
        there = np.r_[scene.centre(piece)[:2] + off * np.array([math.cos(angle), math.sin(angle)]), top + height / 1e3]
        near = [tick for tick in usable if np.linalg.norm(blade(arm, joints[tick].astype(float)) - there) < CARRIED]
        if not near:
            continue
        tick = int(rng.choice(near))
        orders = recording['requested_joint_targets_rad'][tick - 1].astype(float)
        moved = move_hand(arm, orders, there - blade(arm, orders))
        if moved is None:
            continue
        moved = np.r_[moved, jaw]
        moved[4] += math.radians(rng.uniform(-ABOVE_TURN_DEG, ABOVE_TURN_DEG))
        limits = np.asarray(arm.world.arm_limits(), float)
        if (moved < limits[:, 0]).any() or (moved > limits[:, 1]).any() or arm.hits(moved, cKDTree(np.vstack(scene.clouds))):
            continue
        late = dict(moment_of(recording, tick), joint_offset=(moved - orders).tolist())
        return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, float(np.linalg.norm(there - blade(arm, orders)) * 1e3), f'straight above, jaws {opening}'
    raise ValueError('no moment from which the hand can be carried above the piece')


def stand(arm, recording, rng, near_goal=None, near_push=False, far=False, now=None, low=False, close_goals=False):
    """An episode at a random moment of the recording, perhaps with the hand shifted. Returns it with ``late`` and the shift in millimetres."""
    ticks, phases = recording.observation_ticks, recording['tick_phase']
    settled = int(np.flatnonzero(phases != 'settle')[0])
    done = np.flatnonzero(np.isin(phases, ('rest', 'hold')))
    ends = int(done[0]) if len(done) else len(phases)
    if recording.command['phrase'] in ('place', 'push'):  # After its last stroke or letting go, nothing is left to do.
        ends = int(np.flatnonzero(np.isin(phases, ('push', 'release')))[-1]) + 50
    shifted = not close_goals and (rng.random() < SHIFTED or bool(near_goal))
    usable = ticks[(ticks > max(settled, 300) + (BLEND if shifted else 0)) & (ticks < ends - 50)]
    if near_goal:  # A piece held up near its goal, moved off by the shift: what is left is to put it right and set it down.
        near = lambda **height: usable[goal_moments(recording.folder / 'motion.npz', recording, usable, near_goal / 1e3, **height)[0]]
        lately = near(up=HELD_LOW, below=HELD_LOW + A_LITTLE) if close_goals and rng.random() < MOSTLY_LOW else ()
        usable = lately if len(lately) else near(up=HELD_LOW if close_goals else HELD_UP)
        if not len(usable):
            raise ValueError('the piece is never held up near its goal')
    if now:  # The last moments before the recording closes the jaws at its grasp, lets the piece down over its goal, or opens the jaws there.
        does = int(np.flatnonzero(phases == dict(close='close', lower='place', release='release')[now])[0])
        usable, shifted = ticks[(ticks > does - round(NOW_S / DT)) & (ticks <= does)], now != 'release'  # A shift would drag the piece over the table.
    if low:  # The second half of the way down to the grasp.
        closes = int(np.flatnonzero(phases == 'close')[0])
        usable, shifted = ticks[(ticks > closes - round(LOW_S / DT)) & (ticks < closes)], True
    if far:  # Before the hand has done anything to a piece.
        busy = np.flatnonzero(np.isin(phases, ('close', 'push')))
        usable = usable[usable < (busy[0] if len(busy) else len(phases))]
    if near_push:  # Half while the piece is being pushed, half shortly before a stroke; always with some way still to go.
        frames = np.searchsorted(ticks, usable)
        left = np.linalg.norm(recording['body_poses_xyz_wxyz'][frames, recording.command['target_index'], :2] - np.asarray(recording.command['goal_xy']), axis=1)
        strokes = np.flatnonzero((phases[1:] == 'push') & (phases[:-1] != 'push')) + 1
        ahead = np.array([min((stroke - tick for stroke in strokes if stroke > tick), default=10 ** 9) for tick in usable]) * DT
        kinds = [usable[(left > STILL_TO_GO) & chosen] for chosen in (phases[usable] == 'push', (phases[usable] != 'push') & (ahead < BEFORE_STROKE_S))]
        kinds = [ticks for ticks in kinds if len(ticks)]
        if not kinds:
            raise ValueError('no moment near a push')
        usable = kinds[rng.integers(len(kinds))]
    sideways, up = (NOW_MM, (0., 0.)) if now else (PUSH_SHIFT_MM, (0., UP_MM[1])) if near_push or low else (SHIFT_MM, UP_MM)
    for _ in range(20):
        tick = int(rng.choice(usable))
        late, shift = moment_of(recording, tick), 0.
        if shifted:
            angle, shift = rng.uniform(0, 2 * math.pi), rng.uniform(*sideways)
            joints = recording['requested_joint_targets_rad'][tick - 1]
            moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, rng.uniform(*up)]) / 1e3)
            if moved is None:
                continue
            late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
            if now:  # The wrist's roll turns the hand about its own axis and leaves it where it is.
                late['joint_offset'][4] += math.radians(rng.uniform(-NOW_TURN_DEG, NOW_TURN_DEG))
        return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift
    raise ValueError('no moment from which the hand can be shifted')


def variants(own, scene, pixels, rays, holding, commands, rng, first=(), least=LEAST_PIXELS):
    """``[(how many should work, [(command, target, goal, how it differs)])]`` for one state, the recording's own first.

    Not every piece can be grasped or pushed, so there are more to try than should work. ``rays`` lead from the camera to
    each piece; pieces asked about lie clearly apart in both senses. Those in ``first`` come before others, the nearest one that works with two goals.
    """
    command, target, goal = own
    found = [(1, [(*own, 'own')])] if command in commands else []
    places = lambda piece, purpose, count: continuation.places_free(scene, piece, purpose, rng, count, goal if piece == target else None)
    if holding:  # Whatever the jaws hold stays the target; only the goal may change.
        if 'place' in commands:
            found.append((2, [('place', target, there, 'other goal' if command == 'place' else 'other command') for there in places(target, 'place', 4)]))
        if command != 'grasp' and 'grasp' in commands:
            found.append((1, [('grasp', target, None, 'other command')]))
        return found
    weights = np.array([OFTEN[name] for name in commands])
    second = [commands[i] for i in rng.choice(len(commands), len(commands), replace=False, p=weights / weights.sum())]
    # Another piece for the same command first, so that nothing but the target differs; then other commands.
    for name in dict.fromkeys([command, *second] if command in commands else second):
        order = [i for i in planner.target_order(scene.clouds, name, rng) if (pixels[i] >= least or i in first) and WITHIN[0] < np.hypot(*scene.centre(i)[:2]) < WITHIN[1] and not (name == 'push' and planner.covered(scene, i))]
        rows, chosen = [], []
        for piece in sorted(order, key=lambda i: i not in first):
            clear = all(np.linalg.norm(scene.centre(piece)[:2] - scene.centre(other)[:2]) >= APART and rays[piece] @ rays[other] <= ANGLE for other in {target, *chosen})
            if piece == target and name == command or piece != target and not clear or len(chosen) == 6:
                continue
            chosen.append(piece)
            goals = places(piece, name, 1 if name == 'place' and not (first and len(chosen) == 1) else 2) if name in ('place', 'push') else [None]
            rows += [(name, piece, there, 'other target' if name == command else 'other command') for there in goals]
        found.append((1 if len(commands) > 1 else 3, rows))  # Asked about one command only, a state is asked about more pieces.
        if name == command and name in ('place', 'push'):
            found.append((1, [(name, target, there, 'other goal') for there in places(target, name, 4)]))
    return found


def close_goals(scene, piece, rng):
    """Goals for a held piece: one right below it, then ``CLOSE_MM`` away on all four sides, too near to the arm, too far, left and right alike."""
    centre = planner.box_centre(scene.clouds[piece])[:2]
    below, turned = rng.uniform(0, 2 * math.pi), math.atan2(centre[1], centre[0]) + rng.uniform(-.4, .4)  # Together with what follows less than 45 degrees, so that each side gets its goal.
    goals = [(below, rng.uniform(*BELOW_MM)), *((turned + side * math.pi / 2 + rng.uniform(-.35, .35), rng.uniform(*CLOSE_MM)) for side in rng.permutation(4))]
    goals = [centre + np.array([math.cos(a), math.sin(a)]) * far / 1e3 for a, far in goals]
    return [goal.tolist() for goal in goals if continuation.walled_in(scene, goal) == continuation.walled_in(scene, centre)]


def on_the_way_down(arm, joints, bodies, target, part):
    """Which camera frames show the held piece on its way down with some of it left: ``(whether, piece's height above the table)``. The hand must sink over the last 0.1 s."""
    cloud = planner.surface_points(part)
    height = np.array([(cloud @ planner.rotation(pose[3:])[2]).min() + pose[2] for pose in bodies[:, target].astype(float)]) - planner.TABLE_Z
    hands = np.array([arm.site(q)[2] for q in joints])
    sinks = np.r_[np.zeros(3), (hands[:-3] - hands[3:]) * 10] > SINKING
    top = int(height.argmax())
    return sinks & (np.arange(len(joints)) > top) & (joints[:, 5] < joints[top, 5] + LET_GO / 4) & (height * 1e3 > LOWER_UP_MM[0]) & (height * 1e3 < LOWER_UP_MM[2]), height


def evenly(number):
    """A direction in radians; those of consecutive numbers cover all directions evenly."""
    return 2 * math.pi * ((number * .6180339887498949) % 1.)


def lowered(arm, recording, number, rng):
    """An episode about half-way down with the piece, the hand still sinking and carried 3 to 15 mm aside over the last half second. As ``stand``."""
    ticks, phases = recording.observation_ticks, recording['tick_phase']
    begins = int(np.flatnonzero(phases == 'place')[0])
    down, height = on_the_way_down(arm, recording['joint_positions_rad'], recording['body_poses_xyz_wxyz'], recording.command['target_index'], recording.pile.part_bytes[recording.command['target_index']])
    angle = evenly(number)
    for _ in range(20):
        shift = rng.uniform(*LOWER_OFF_MM)
        usable = ticks[down & (phases[np.minimum(ticks, len(phases) - 1)] == 'place') & (ticks > begins + BLEND // 2) & (height * 1e3 > LOWER_UP_MM[0] + LOWER_UP_MM[1] * shift)]
        if not len(usable):
            continue
        tick = int(rng.choice(usable))
        late, joints = moment_of(recording, tick), recording['requested_joint_targets_rad'][tick - 1]
        moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, 0.]) / 1e3)
        if moved is not None:
            late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
            return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift
    raise ValueError('no moment on the way down')


def hanging(arm, recording, number, rng):
    """An episode that stops with the piece still up over its goal, carried up to 10 mm aside. As ``stand``; whoever asks lets the hand stand there."""
    ticks, phases = recording.observation_ticks, recording['tick_phase']
    begins, piece = int(np.flatnonzero(phases == 'place')[0]), recording.command['target_index']
    cloud = planner.surface_points(recording.pile.part_bytes[piece])
    height = np.array([(cloud @ planner.rotation(pose[3:])[2]).min() + pose[2] for pose in recording['body_poses_xyz_wxyz'][:, piece].astype(float)]) - planner.TABLE_Z
    low, high = HANG_UP_MM
    wanted, angle, shift = low + (high - low) * evenly(number) / (2 * math.pi), rng.uniform(0, 2 * math.pi), rng.uniform(*HANG_OFF_MM)
    if number % 4 == 0:  # More from high up, where policies were seen to hang for ever.
        wanted = rng.uniform(HANG_HIGH_MM, high)
    usable = ticks[(ticks > begins + BLEND // 2) & (phases[np.minimum(ticks, len(phases) - 1)] == 'place') & (np.abs(height[:len(ticks)] * 1e3 - wanted) < 3)]
    if not len(usable):
        raise ValueError('the piece is never this high over its goal')
    tick = int(rng.choice(usable))
    late = moment_of(recording, tick)
    joints = recording['requested_joint_targets_rad'][tick - 1]
    moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, 0.]) / 1e3)
    if moved is None:
        raise ValueError('the hand cannot be carried aside there')
    late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
    return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift


def ending(arm, recording, number, rng, up_mm=END_UP_MM):
    """An episode with the piece in the hand at a height of ``up_mm`` above the table near the recording's goal, half of them carried up to 15 mm aside. As ``stand``; ``number`` spreads the heights evenly."""
    ticks, phases, jaws = recording.observation_ticks, recording['tick_phase'], recording['joint_positions_rad'][:, 5]
    piece, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud, poses = planner.surface_points(recording.pile.part_bytes[piece]), recording['body_poses_xyz_wxyz'][:, piece].astype(float)
    height = np.array([(cloud @ planner.rotation(pose[3:])[2]).min() + pose[2] for pose in poses]) - planner.TABLE_Z
    kept = np.isin(phases[np.minimum(ticks, len(phases) - 1)], ('transport', 'place')) & (jaws[:len(ticks)] < jaws[int(height.argmax())] + LET_GO / 4) & (np.linalg.norm(poses[:len(ticks), :2] - goal, axis=1) < END_NEAR)
    wanted = up_mm[0] + (up_mm[1] - up_mm[0]) * evenly(number) / (2 * math.pi)
    usable = ticks[kept & (np.abs(height[:len(ticks)] * 1e3 - wanted) < 3)]
    if not len(usable):
        raise ValueError('the piece is never held this high near its goal')
    for _ in range(20):
        tick, shift = int(rng.choice(usable)), rng.uniform(*END_SHIFT_MM) if rng.random() < .5 else 0.
        late = moment_of(recording, tick)
        if shift:
            angle, joints = rng.uniform(0, 2 * math.pi), recording['requested_joint_targets_rad'][tick - 1]
            moved = move_hand(arm, joints, np.array([math.cos(angle) * shift, math.sin(angle) * shift, 0.]) / 1e3)
            if moved is None:
                continue
            late['joint_offset'] = [*(moved - joints[:5]).tolist(), 0.]
        return PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)), late, shift
    raise ValueError('the hand cannot be carried aside there')


def end_goals(scene, piece, number, rng):
    """Goals for a held piece in three lists: right below it, then a little off on one side, and farther off on the other (``END_OFF_MM``). All have the room that recordings leave at a goal; ``number`` spreads the directions evenly."""
    centre, others = planner.box_centre(scene.clouds[piece])[:2], scene.others(piece)
    reach = np.linalg.norm(scene.clouds[piece] - planner.box_centre(scene.clouds[piece]), axis=1).max()
    tree = cKDTree(others[others[:, 2] < planner.TABLE_Z + .05][:, :2])
    inside = continuation.walled_in(scene, centre)
    first, lists = 2 * math.pi * (number * math.sqrt(2) % 1.), []  # Not ``evenly``, which spreads the heights: each height gets all directions.
    for turn, spread, (near, far), count in ((0., math.pi, (0., END_RIGHT_MM), 2), (0., .5, END_OFF_MM[:2], 3), (math.pi, .5, END_OFF_MM[1:], 3)):
        goals = []
        for _ in range(12):
            angle, off = first + turn + rng.uniform(-spread, spread), rng.uniform(near, far) / 1e3
            goal = centre + off * np.array([math.cos(angle), math.sin(angle)])
            if len(goals) < count and tree.query(goal)[0] > reach + .005 and continuation.walled_in(scene, goal) == inside:
                goals.append(goal.tolist())
        lists.append(goals)
    return lists


def hangs(arm, joints, bodies, recording, frames):
    """Which of these camera frames of an attempt show the held piece over its goal while the hand hardly moves, as ``--hanging`` wants them."""
    piece, goal, found = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float), []
    cloud = planner.surface_points(recording.pile.part_bytes[piece])
    top = int(bodies[:, piece, 2].argmax())
    for frame in frames:
        if not 6 < frame < len(joints) or frame < top - 90 or joints[frame, 5] > joints[top, 5] + LET_GO / 4:
            found.append(False)
            continue
        pose = bodies[frame, piece].astype(float)
        points = cloud @ planner.rotation(pose[3:]).T + pose[:3]
        up = (points[:, 2].min() - planner.TABLE_Z) * 1e3
        moved = np.linalg.norm(arm.site(joints[frame])[:3] - arm.site(joints[frame - 6])[:3]) * 1e3  # Over 0.2 s.
        found.append(bool(HANG_UP_MM[0] <= up <= HANG_UP_MM[1] and moved < 2. and np.linalg.norm(planner.box_centre(points)[:2] - goal) * 1e3 <= HANG_OFF_MM[1]))
    return found


def neighbours(scene, piece, within):
    """The other pieces that have a point ``within`` so many metres of ``piece``."""
    tree = cKDTree(scene.clouds[piece])
    return [i for i, cloud in enumerate(scene.clouds) if i != piece and tree.query(cloud, distance_upper_bound=within)[0].min() <= within]


def goals_around(scene, piece, own, number, rng):
    """``[(goal, how it differs)]`` for a piece on its way down: its own where that is near enough, then others, all evenly around it."""
    centre, height = planner.box_centre(scene.clouds[piece])[:2], (scene.clouds[piece][:, 2].min() - planner.TABLE_Z) * 1e3
    most = min(LOWER_OFF_MM[1], (height - LOWER_UP_MM[0]) / LOWER_UP_MM[1])
    off, found = (np.asarray(own) - centre) * 1e3, []
    if np.linalg.norm(off) <= LOWER_OFF_MM[1]:
        found.append((list(own), 'own'))
    first = math.atan2(off[1], off[0]) if np.linalg.norm(off) > LOWER_OFF_MM[0] and found else evenly(number)
    if most > LOWER_OFF_MM[0]:
        for turn in rng.permutation([1, 2] if found else [0, 1, 2]):
            angle, far = first + turn * 2 * math.pi / 3 + rng.uniform(-.4, .4), rng.uniform(LOWER_OFF_MM[0], most)
            found.append(((centre + np.array([math.cos(angle), math.sin(angle)]) * far / 1e3).tolist(), 'close goal'))
    return [(goal, differs) for goal, differs in found if differs == 'own' or continuation.walled_in(scene, np.asarray(goal)) == continuation.walled_in(scene, centre)]


def from_goal(cloud, goal):
    """Where a piece is from its goal in millimetres: ``out`` away from the arm's base, ``side`` to the left seen from there, ``up`` its lowest point above the table. ``goal`` names that: below, too_near, too_far, too_left or too_right."""
    away, out = (planner.box_centre(cloud)[:2] - goal) * 1e3, np.asarray(goal, float) / np.linalg.norm(goal)
    far, side = float(away @ out), float(away @ [-out[1], out[0]])
    where = 'below' if np.linalg.norm(away) < (BELOW_MM[1] + CLOSE_MM[0]) / 2 else ('too_far' if far > 0 else 'too_near') if abs(far) > abs(side) else 'too_left' if side > 0 else 'too_right'
    return dict(out=far, up=float((cloud[:, 2].min() - planner.TABLE_Z) * 1e3), side=side, goal=where)


def keep(args, recording, going, row, state):
    """Save the whole episode, the recording's part and then the planner's, as a correction."""
    recorder, old = going.recorder, recording.doc
    channels = recorder.channels()
    digest = hashlib.sha256(f"{state['id']} {row['variant']}".encode())
    for name in sorted(channels):
        digest.update(name.encode() + np.ascontiguousarray(channels[name]).tobytes())
    checksum, tick, last = digest.hexdigest(), state['tick'], row['tries'][-1]
    if tick not in np.rint(channels['time_s'] / DT).astype(int):
        raise RuntimeError('the decision is not at a camera frame')
    placement = dict(old['placement'] or {}, target_azimuth_rad=row['azimuth_rad'], target_radius_m=row['reach_m'])
    doc = dict(
        trajectory_id='traj_' + checksum[:20], recording_id=f"{old['pile_id']}-correction-{state['id']}-{row['variant']}-{checksum[:8]}", recording_sha256=checksum,
        source='scripts/continue_commands.py', **{key: old[key] for key in ('pile_id', 'pile_sha256', 'robot_sha256', 'seed', 'static_boxes')}, placement=placement,
        command=dict(phrase=row['command'], target_index=row['target'], goal_xy=row['goal'], **(BOX_GOAL if row['command'] == 'place' else {})),
        target_boxes=None, control_dt_s=DT, success=True, sft_exclusion=None, prefix_ticks=None, prefix_sha256=None,
        engine=dict(version=sys.modules['legophys'].__version__, commit=demo_recorder.ENGINES[ENGINE_SHA256]['commit'], native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS),
        outcome={key: value for key, value in last.items() if key.endswith(('_mm', '_ticks', '_share', '_pixels', '_centre', '_deg')) or key in ('strokes', 'lifts', 'ends')},
        correction=dict(**({'use': 'evaluation only'} if args.validation else {}), attempt=state['id'], decision=state.get('decision', row['variant']), decision_tick=tick, policy_from_tick=state['policy_from_tick'], recording=state['recording'], late=state['late'],
                        weights=state['weights'], **{key: state[key] for key in ('source_state', 'policy', 'made', 'twin', 'miss', 'still_s', 'replaces') if key in state}, variant=row['variant'],
                        kind=last['kind'], **({'from_goal_mm': row['from_goal_mm']} if 'from_goal_mm' in row else {}), tries=row['tries'],        state_repeats=True, stuck=row['stuck'], order_ahead=row['order_ahead'], spreads=row['spreads'], moment=row['moment'], stage=row['stage'], differs=row['differs'], shift_mm=state['shift_mm'],
                        same_state=dict(id=state['id'], original_target=state['own'][1], original_command=state['own'][0], original_goal=state['own'][2], target_pixels=row['target_pixels'])))
    return str(save_trajectory(args.out / 'trajectories', doc, channels, piles=args.data / 'piles'))


def recorded_state(args, arm, name, seed, rng):
    """A moment of a training recording, as ``explore`` takes it. With ``--starts`` the moment is given, and the hand may first come to rest there."""
    start = None
    if args.starts:
        start = next(row for row in json.loads(args.starts.read_text()) if row['name'] == name)
        name = start['recording']
    recording = load_trajectory(args.data / 'trajectories' / name)
    if start:
        late, shift = start['late'], start['shift_mm']
        trial = PolicyTrial(arm, recording, None, late, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        rest = next_frame_tick(round(len(trial.demo.recorder.requested) * DT * 30) + start['hold_frames'])
        while len(trial.demo.recorder.requested) < rest:
            trial._tick(trial.demo.recorder.request)
        if not args.after_strokes and (trial.demo.recorder.touched_piece or arm_touches(trial.demo.world)):
            raise ValueError('touched a piece on the way')
    else:
        made = None
        if args.mid_stroke:
            trial, late, shift, made = stand_mid_stroke(arm, recording, seed, rng)
        elif args.above:
            trial, late, shift, made = stand_above(arm, recording, seed, rng, args.one_push)
        elif args.before_push:
            trial, late, shift = stand_before_push(arm, recording, rng, args.go_round)
        else:
            trial, late, shift = lowered(arm, recording, seed, rng) if args.lowering else ending(arm, recording, seed, rng, args.up_mm) if args.endings else hanging(arm, recording, seed, rng) if args.hanging else stand(arm, recording, rng, args.near_goal, args.near_push, args.far, args.now, args.low, args.close_goals)
    still = 0
    if args.hanging or (args.now or args.close_goals or args.endings) and rng.random() < STILL or args.mid_stroke and ('stopped' in made or rng.random() < STILL):
        still = round(rng.uniform(*(HANG_S if args.hanging else STILL_S)) * 30)
        rest = next_frame_tick(round(len(trial.demo.recorder.requested) * DT * 30) + still)
        while len(trial.demo.recorder.requested) < rest:
            trial._tick(trial.demo.recorder.request)
    if args.above:
        still = round(rng.uniform(*ABOVE_S) * 30)
        rest = next_frame_tick(round(len(trial.demo.recorder.requested) * DT * 30) + still)
        while len(trial.demo.recorder.requested) < rest:
            trial._tick(trial.demo.recorder.request)
        if trial.demo.recorder.touched_piece or arm_touches(trial.demo.world):
            raise ValueError('touched a piece on the way')
    if args.now == 'close' and (recording.command['target_index'] in arm_touches(trial.demo.world) or not grasping.Continuation(trial, arm.site(trial.demo.world.joints())).surrounds()):
        raise ValueError('the hand is not in place')
    recorder, tick = trial.demo.recorder, len(trial.demo.recorder.requested)
    state = dict(id=f"{recording.doc['pile_id']}-{hashlib.sha256(f'{name} {tick} {late}'.encode()).hexdigest()[:10]}", recording=name, late=late, tick=tick, policy_from_tick=tick, shift_mm=shift,
                 seed=seed, weights=dict(name='recording'), source_state='recording')
    ahead = at_frames(recording['requested_joint_targets_rad'], tick, 50) + np.asarray(late.get('joint_offset', np.zeros(6)))
    if start and not args.after_strokes or args.now:
        ahead = np.repeat(recorder.request[None], 50, 0)
    if start:
        state.update(id=f"rec-{recording.doc['recording_id']}-{start['name']}-{tick}", made=start['made'], **({} if args.after_strokes else dict(moment='hovering')), **(dict(asked_goal=start['goal']) if 'goal' in start else {}))
    if args.now:
        state.update(made=dict(close='in place', lower='over the goal', release='at the goal')[args.now] + (', still' if still else ''), still_s=still / 30, now=args.now)
    if args.mid_stroke:
        state.update(made=made + (', still' if still else ''), still_s=still / 30)
        if still:
            ahead = np.repeat(recorder.request[None], 50, 0)
    if args.above:
        state.update(made=made, still_s=still / 30)
        ahead = np.repeat(recorder.request[None], 50, 0)
    if args.hanging:
        state.update(made='held still over its goal', still_s=still / 30)
        ahead = np.repeat(recorder.request[None], 50, 0)
    if args.lowering:
        state.update(made='on the way down')
    if args.close_goals or args.endings:
        state.update(made='held near its goal' + (', still' if still else ''), still_s=still / 30)
        if still:
            ahead = np.repeat(recorder.request[None], 50, 0)

    def repeats(again):
        for _ in range(100):
            trial._tick(recorder.request)
            again._tick(again.demo.recorder.request)
        return np.array_equal(recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
    yield recording, trial, state, ahead, repeats


def goal_moments(path, recording, ticks, within, up=HELD_UP, below=math.inf):
    """Which of these ticks of a failed place are near its goal: ``(held up, set down and let go)``, the target within ``within`` metres.

    Set down counts only after the target was lifted, with the jaws clearly more open than when it was highest.
    """
    with np.load(path, allow_pickle=False) as file:
        times, places, jaw = file['time_s'], file['body_poses_xyz_wxyz'][:, recording.command['target_index'], :3], file['joint_positions_rad'][:, 5]
    frames = np.minimum(np.searchsorted(times, np.array(ticks) * DT - 1e-6), len(times) - 1)
    near = np.linalg.norm(places[frames, :2] - np.asarray(recording.command['goal_xy']), axis=1) < within
    lift, top = places[:, 2] - places[:, 2].min(), int(places[:, 2].argmax())
    return near & (lift[frames] > up) & (lift[frames] < below) & (jaw[frames] < jaw[top] + LET_GO), near & (lift[frames] < SET_DOWN) & (jaw[frames] > jaw[top] + LET_GO) & (frames > top)


def used_decisions(outs, name, seed):
    """The decisions of this attempt that the sets ``outs`` have already."""
    paths = [out / 'states' / f"{'-'.join(name.split('/')[-2:])}-{seed}.json" for out in outs]
    return {state['decision'] for path in paths if path.exists() for state in json.loads(path.read_text())['states']}


def policy_states(args, arm, name, seed, rng):
    """Some decisions of a policy's attempt, clearly apart, as ``explore`` takes them. More of a failed attempt than of a good one."""
    folder, _, attempt = name.rpartition('/')
    folder = Path(folder)
    line = next(row for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if row['attempt'] == attempt)
    recording = load_trajectory(args.data / 'trajectories' / line['trajectory'])
    names, hashes = reserved_piles(args.data)
    if recording.doc['pile_id'] in names or recording.doc['pile_sha256'] in hashes:
        raise ValueError('not a training pile')
    with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    with np.load(folder / 'decisions' / f'{attempt}.npz', allow_pickle=False) as file:
        taken = [(round(float(t) / DT), np.asarray(plan, float)) for t, plan in zip(file['time_s'], file['plan_rad'])]
    made, first, chosen = [], line['outcome']['late_start']['tick'], []

    def replay():  # One episode for all decisions, repeated from the start only if it is needed.
        if not made:
            made.append(PolicyTrial(arm, recording, None, line['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS)))
            if len(made[0].demo.recorder.requested) != first:
                raise RuntimeError('the attempt began at another tick')
        return made[0]
    hands = [arm.site(motion['tick_joint_positions_rad'][tick]) for tick, _ in taken]
    still = [np.linalg.norm(hands[min(k + 2, len(hands) - 1)][:3] - hands[k][:3]) < .008 for k in range(len(hands))]
    order = [k for pair in itertools.zip_longest(*([k for k in rng.permutation(len(taken)) if still[k] == wanted] for wanted in (True, False))) for k in pair if k is not None]
    if args.lowering:  # Every decision on the way down, of good attempts too, but none that other sets have answers for.
        with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
            shown, piece = np.searchsorted(file['time_s'], np.array([tick for tick, _ in taken]) * DT - 1e-6), recording.command['target_index']
            down = on_the_way_down(arm, file['joint_positions_rad'], file['body_poses_xyz_wxyz'], piece, recording.pile.part_bytes[piece])[0]
        used = {state.get('decision') for out in args.unlike or () for path in (out / 'states').glob(f'{folder.name}-{attempt}-*.json')
                for state in json.loads(path.read_text())['states'] if any(row.get('saved') for row in state['rows'])}
        chosen, groups = [k for k in range(len(taken)) if shown[k] < len(down) and down[shown[k]] and k not in used], ()
    elif args.at:
        wrong = given_moments([tick * DT for tick, _ in taken], json.loads(args.at.read_text()).get(attempt, ()))
        chosen, groups = list(wrong), ()
    elif args.after_pick:
        with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
            shown = np.searchsorted(file['time_s'], np.array([tick for tick, _ in taken]) * DT - 1e-6)
            wrong = dict(after_pick(arm, file['joint_positions_rad'], file['body_poses_xyz_wxyz'], recording, taken, shown, args.decisions))
        chosen, groups = list(wrong), ()
    elif args.before_push and line['command'] == 'push':
        with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
            shown = np.searchsorted(file['time_s'], np.array([tick for tick, _ in taken]) * DT - 1e-6)
            course = arm, file['joint_positions_rad'], file['body_poses_xyz_wxyz'], recording, taken, shown, args.decisions
            wrong = dict(stroke_moments(*course, used_decisions(args.unlike or (), name, seed), [mm / 1e3 for mm in args.left] if args.left else (TO_GO, math.inf), args.leaving) if args.after_strokes else push_moments(*course))
        chosen, groups = list(wrong), ()
    elif args.hanging:
        with np.load(folder / 'motion' / f'{attempt}.npz', allow_pickle=False) as file:
            shown = np.searchsorted(file['time_s'], np.array([tick for tick, _ in taken]) * DT - 1e-6)
            there = hangs(arm, file['joint_positions_rad'], file['body_poses_xyz_wxyz'], recording, shown)
        groups = ([k for k in rng.permutation(len(taken)) if there[k]], args.decisions),
    elif args.near_goal:
        used = used_decisions(args.unlike, name, seed)
        held, down = ([k for k in order if wanted[k] and k not in used] for wanted in goal_moments(folder / 'motion' / f'{attempt}.npz', recording, [tick for tick, _ in taken], args.near_goal / 1e3))
        groups = (held, args.decisions - args.decisions // 3), (down, args.decisions // 3)
    else:
        groups = (order, 1 if line['success'] else args.decisions),
    for order, most in groups:
        most += len(chosen)
        for k in order:  # Every other one from where the hand stays about where it is: there a policy is stuck.
            if len(chosen) < most and all(
                    abs(taken[k][0] - taken[j][0]) * DT >= 1. and np.linalg.norm(hands[k][:3] - hands[j][:3]) + LEVER * turn_between(hands[k][3:], hands[j][3:]) > .008 for j in chosen):
                chosen.append(k)
    for k in sorted(chosen):
        tick, plan = taken[k]
        trial = at_decision(folder, attempt, arm, tick, motion, replay)
        played = folder.parent.name if folder.name == 'attempts' else folder.name  # Each round of play has its own ``attempts``.
        state = dict(id=f"{played.removeprefix('attempts-')}-{attempt}-{k}", recording=line['trajectory'], late=line['late'], tick=tick, policy_from_tick=first, shift_mm=float(line.get('beside_mm') or 0), seed=seed, weights=line['weights'],
                     policy=dict(set=played, attempt=attempt, decision=int(k), still=bool(still[k]), of=len(taken), success=line['success'], start=line['kind']), decision=int(k), begun_from=trial.begun_from)
        if args.at:
            state['made'] = f"{line['command']}: {wrong[k]}"
        elif args.after_pick:
            state['made'] = f'after the pick: {wrong[k]}'
        elif args.before_push and line['command'] == 'push':
            state['made'] = f'push: {wrong[k]}'
        yield recording, trial, state, plan, lambda again, off=OTHER_BUILD if trial.begun_from.startswith('kept state') else 0.: advance(again, motion, min(tick + 100, len(motion['requested_joint_targets_rad']))) <= off


def given_moments(times, wanted):
    """``{decision: what}`` for the moments ``[[seconds, what], ...]``: of each the last decision taken by then, so that what follows can still be done otherwise. The first word on a decision stays."""
    found = {}
    for second, what in wanted:
        before = [k for k, time in enumerate(times) if time <= second + 1e-6]
        if before:
            found.setdefault(before[-1], what)
    return dict(sorted(found.items()))


def after_pick(arm, joints, bodies, recording, taken, shown, most):
    """What went wrong after a place attempt had lifted its piece, as ``[(decision, what)]``: at most ``most`` decisions, a second or more apart.

    ``held`` in the hand but not where it should be; ``not let go`` at its goal with the jaws still shut; ``let go beside`` its goal; ``lost`` on the way, the jaws still shut or the
    piece still far off. ``about to let go beside``: still in the hand, but the plan opens the jaws where the piece would lie beside its goal.
    That kind comes first, twice where there are four moments or more; then one of each other kind, soon after it began for the last two; then more of ``held``, the nearest to the goal first.
    """
    piece, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud, poses = planner.surface_points(recording.pile.part_bytes[piece]), bodies[:, piece].astype(float)
    points = [cloud @ planner.rotation(pose[3:]).T + pose[:3] for pose in poses]
    up = np.array([some[:, 2].min() for some in points]) - planner.TABLE_Z
    off = np.array([np.linalg.norm(planner.box_centre(some)[:2] - goal) for some in points])
    sites = [arm.site(q) for q in joints]
    near = np.array([np.linalg.norm(some - site[:3], axis=1).min() for some, site in zip(points, sites)])  # Between the jaws, not tipped up by them.
    rises = np.flatnonzero((up - up[0] > PICKED) & (near < CAUGHT))
    if not len(rises):
        return []
    picked, shut = int(rises[0]), joints[int(rises[0]), 5]
    out_of_hand = (near > OUT_OF_HAND) | (joints[:, 5] > shut + LET_GO)  # A held piece may shift; it is out of the hand when it is no longer at the jaws, or they have opened.
    gone = np.flatnonzero(out_of_hand & (np.arange(len(near)) > picked))
    lost = int(gone[0]) if len(gone) else len(near)
    chosen, soon = {name: [] for name in ('not let go', 'let go beside', 'lost', 'held')}, []

    def lets_go_off(k, frame):
        """Metres from the goal at which the plan opens the jaws, if the piece stays in the hand as it is until then; 0 if they stay shut.

        From where the arm really stands: its orders are some millimetres off that.
        """
        opens = np.flatnonzero(taken[k][1][:, 5] > joints[frame, 5] + LET_GO)
        if not len(opens):
            return 0.
        now, then = sites[frame], arm.site(taken[k][1][opens[0]])
        middle = then[:3] + planner.rotation(then[3:]) @ planner.rotation(now[3:]).T @ (planner.box_centre(points[frame]) - now[:3])
        return float(np.linalg.norm(middle[:2] - goal))
    for k, frame in enumerate(shown):
        if frame <= picked or frame >= len(near):
            continue
        if frame < lost:
            if joints[frame, 5] < shut + LET_GO / 2 and lost - frame <= LAST_S * 30 and lets_go_off(k, frame) > OPENS_OFF:
                soon.append(k)
            if joints[frame, 5] < shut + LET_GO / 2:
                chosen['not let go' if off[frame] <= .008 and up[frame] < SET_DOWN / 2 else 'held'].append(k)
        elif frame > lost + 9 and off[frame] > .010 and out_of_hand[frame]:  # 0.3 s later, and not caught again.
            chosen['let go beside' if joints[lost, 5] > shut + LET_GO and off[lost] < NEAR_GOAL else 'lost'].append(k)
    carried = list(chosen['held'])
    chosen['held'].sort(key=lambda k: off[shown[k]] + up[shown[k]])
    if len(carried) > 2:  # Then one from the middle of the carrying: the nearest ones often lie side by side at the very end.
        chosen['held'].insert(1, carried[len(carried) // 2])
    found = []

    def apart(k, name):
        """A second or more from the others, and once the piece is out of the hand not again while it lies where it lay: that would be the same situation."""
        lies = lambda j: poses[shown[j], :3]
        return all(abs(taken[k][0] - taken[j][0]) * DT >= 1. and not (name in OUT and other in OUT and np.linalg.norm(lies(k) - lies(j)) < MOVED) for j, other in found)
    for k in soon:  # From the first on, so that a second one fits in.
        if len(found) < (2 if most > 3 else 1) and apart(k, 'about to let go beside'):
            found.append((k, 'about to let go beside'))
    for name in chosen:
        if (first := next((k for k in chosen[name] if apart(k, name)), None)) is not None:
            found.append((first, name))
    for name in ('held', 'lost', 'let go beside', 'not let go'):
        for k in chosen[name]:
            if len(found) < most and apart(k, name):
                found.append((k, name))
    return sorted(found[:most])


def blade(arm, q):
    """The middle of the closed jaws, which belongs behind a piece to be pushed."""
    site = arm.site(q)
    return site[:3] + planner.rotation(site[3:]) @ planner.JAW_FACE


def off_course(hand, middle, goal):
    """Radians between the way hand to piece and the way piece to goal: 0 right behind the piece, pi on the side of the goal."""
    to, way = np.subtract(middle[:2], hand[:2]), np.subtract(goal, middle[:2])
    return math.acos(float(np.clip(to @ way / max(np.linalg.norm(to) * np.linalg.norm(way), 1e-9), -1, 1)))


def push_moments(arm, joints, bodies, recording, taken, shown, most):
    """Where a failed push should have gone on otherwise, as ``[(decision, what)]``: at most ``most`` decisions, a second or more apart.

    ``before a wrong touch``: some seconds before the hand first meets the piece, which it then does from the wrong side or in front of its back edge; of a hand that never gets there, before it is nearest.
    ``hesitates``: right behind the piece, but the plan hardly goes on. ``wrong side``: beside or in front of the piece after a first touch. ``other``: any decision, where there are too few of these.
    """
    piece, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud, poses = planner.surface_points(recording.pile.part_bytes[piece]), bodies[:, piece].astype(float)
    points = [cloud @ planner.rotation(pose[3:]).T + pose[:3] for pose in poses]
    hands = np.array([blade(arm, q) for q in joints])
    gaps = np.array([np.linalg.norm(some - hand, axis=1).min() for some, hand in zip(points, hands)])
    middles = np.array([planner.box_centre(some)[:2] for some in points])
    begun = int(shown[0])
    met = np.flatnonzero(gaps[begun:] < MEETS)
    touch = begun + int(met[0] if len(met) else gaps[begun:].argmin())
    way = (goal - middles[touch]) / max(np.linalg.norm(goal - middles[touch]), 1e-9)
    back = float((middles[touch] - points[touch][:, :2]).dot(way).max())  # From the middle to the back edge.
    wrong = not len(met) or off_course(hands[touch], middles[touch], goal) > BEHIND or (middles[touch] - hands[touch, :2]) @ way < back
    kinds = {name: [] for name in ('before a wrong touch', 'hesitates', 'wrong side', 'other')}
    for k, frame in enumerate(shown):
        if frame >= len(gaps) or np.linalg.norm(goal - middles[frame]) < TO_GO:
            continue
        early, course, before = taken[k][0], off_course(hands[frame], middles[frame], goal), (touch - frame) / 30
        if frame < touch:
            if wrong and SOON_S[0] <= before <= SOON_S[1]:
                kinds['before a wrong touch'].append((abs(before - SOON_S[2]), k))
        elif gaps[frame] < AT_PIECE and course <= BEHIND:
            ahead = (goal - middles[frame]) / np.linalg.norm(goal - middles[frame])
            if (blade(arm, taken[k][1][-1]) - blade(arm, taken[k][1][0]))[:2] @ ahead < HARDLY:
                kinds['hesitates'].append((early, k))
        elif gaps[frame] < NEAR and course > BEHIND:
            kinds['wrong side'].append((early, k))
        if before <= SOON_S[1]:  # Spread over the whole attempt, not one after the other.
            kinds['other'].append((k * .618034 % 1, k))
    found = []

    def take(name, number):
        for _, k in sorted(kinds[name]):
            here = np.r_[hands[shown[k]], middles[shown[k]]]
            if number and len(found) < most and all(abs(taken[k][0] - taken[j][0]) * DT >= 1. and (name == 'before a wrong touch' or np.linalg.norm(here - np.r_[hands[shown[j]], middles[shown[j]]]) > .008) for j, _ in found):
                found.append((k, name))
                number -= 1
    for name, number in (('before a wrong touch', 2), ('hesitates', 2 if most > 3 else 1), ('wrong side', 1), ('wrong side', 1), ('before a wrong touch', 1), ('hesitates', 1), ('other', most)):
        take(name, number)
    return sorted(found)


def stroke_moments(arm, joints, bodies, recording, taken, shown, most, used=(), left=(TO_GO, math.inf), leaving=False):
    """The strokes of a failed push, as ``[(decision, what)]``: at most ``most`` decisions, none of ``used`` nor one where hand and piece are as there.

    Only where the piece has between ``left[0]`` and ``left[1]`` metres to go.

    ``after a stroke``: the first decision once the piece has come to rest again, short of its goal or beside its way. ``at the piece``: the last one before it begins to move, the hand
    at most ``AT_ONCE`` away. A stroke moves the piece by ``STROKE`` or more; pauses under half a second belong to it. With ``leaving``, instead of ``at the piece``, the first decisions after the stroke
    at which the hand has gone ``LEAVES`` from the piece, as if it were done: ``leaves its piece`` and ``gone from its piece``.
    """
    piece, goal = recording.command['target_index'], np.asarray(recording.command['goal_xy'], float)
    cloud, poses = planner.surface_points(recording.pile.part_bytes[piece]), bodies[:, piece].astype(float)
    points = [cloud @ planner.rotation(pose[3:]).T + pose[:3] for pose in poses]
    hands, middles = np.array([blade(arm, q) for q in joints]), np.array([planner.box_centre(some)[:2] for some in points])
    gaps = np.array([np.linalg.norm(some - hand, axis=1).min() for some, hand in zip(points, hands)])
    goes = np.flatnonzero(np.linalg.norm(middles[6:] - middles[:-6], axis=1) > .001) + 3  # Over 5 mm/s, in the middle of a fifth of a second.
    goes = goes[goes > shown[0]]
    strokes = [run for run in np.split(goes, np.flatnonzero(np.diff(goes) > 15) + 1) if len(run) and np.linalg.norm(middles[min(run[-1] + 3, len(middles) - 1)] - middles[max(run[0] - 3, 0)]) >= STROKE]
    after, at, leaves, gone = [], [], [], []
    for number, run in enumerate(strokes):
        rest = [k for k, frame in enumerate(shown) if run[-1] + 3 <= frame < (strokes[number + 1][0] - 3 if number + 1 < len(strokes) else len(gaps))]
        before = [k for k, frame in enumerate(shown) if (strokes[number - 1][-1] + 3 if number else 0) <= frame < run[0] - 3 and gaps[frame] < AT_ONCE]
        after += rest[:1]
        at += before[-1:]
        leaves += [k for k in rest if LEAVES[0] <= gaps[shown[k]] < LEAVES[1]][:1]
        gone += [k for k in rest if gaps[shown[k]] >= LEAVES[1]][:1]
    here, found = lambda k: np.r_[hands[shown[k]], middles[shown[k]]], []
    kinds = {'after a stroke': after, 'leaves its piece': leaves, 'gone from its piece': gone} if leaving else {'after a stroke': after, 'at the piece': at}
    for k, name in [pair for pairs in itertools.zip_longest(*([(k, name) for k in some] for name, some in kinds.items())) for pair in pairs if pair]:
        if len(found) < most and left[0] <= np.linalg.norm(goal - middles[shown[k]]) < left[1] and all(k != j and np.linalg.norm(here(k) - here(j)) > .005 for j in [*used, *(j for j, _ in found)] if shown[j] < len(gaps)):
            found.append((k, name))
    return sorted(found)


def asked_again(args, row):
    """Whether ``--remake`` gives this old answer again."""
    if args.grasp_too:
        return bool(row.get('saved')) and row['command'] == 'push'
    if args.only:
        return bool(row.get('saved')) and Path(row['saved']).name in args.only.read_text().split()
    return bool(row.get('saved')) and (row['kind'] not in UNCHANGED or row['kind'] in args.again)


def kept_states(args, arm, name, seed, rng):
    """The states of one old result again, to give new answers in place of those whose ways the planner now goes differently.

    The old recording itself is repeated up to the decision. ``asked`` are the same commands, targets and goals, each with the old recording's id.
    """
    result, reserved = json.loads(Path(name).read_text()), reserved_piles(args.data)[0]
    if result.get('validation', False) != args.validation:
        raise ValueError('training and evaluation states must not be mixed')
    for old in result['states']:
        rows = [row for row in old['rows'] if asked_again(args, row) and Path(row['saved']).exists()]
        if not rows:
            continue
        recording, tick = load_trajectory(args.data / 'trajectories' / old['recording']), old['tick']
        if (recording.doc['pile_id'] in reserved) != args.validation:
            raise ValueError('a pile of the other kind')
        with np.load(Path(rows[0]['saved']) / 'motion.npz', allow_pickle=False) as file:
            motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
        trial = PolicyTrial(arm, recording, None, old['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
        if off := advance(trial, motion, tick):
            raise RuntimeError(f'the old recording does not repeat: {off} rad at tick {tick}')
        if args.standing_only and not grasping.Continuation(trial, arm.site(trial.demo.world.joints())).stands:
            continue
        request = trial.demo.recorder.request.copy()
        if 'first_targets' in old or 'now' in old or old.get('moment') == 'hovering' or old.get('still_s'):  # As when the state was made: the other hand held its order.
            ahead = np.repeat(request[None], 50, 0)
        elif 'policy' in old:
            plans = f"{old['policy']['set']}/decisions/{old['policy']['attempt']}.npz"
            plans = next((place for place in (args.data.parent / plans, args.data.parent / 'results/attempt-plans' / plans) if place.exists()), args.data.parent / plans)  # Of deleted attempts only the plans are kept.
            with np.load(plans, allow_pickle=False) as file:
                ahead = np.asarray(file['plan_rad'][old['policy']['decision']], float)
        else:
            ahead = at_frames(recording['requested_joint_targets_rad'], tick, 50) + np.asarray(old['late'].get('joint_offset', np.zeros(6)))
        state = {key: value for key, value in old.items() if key not in ('rows', 'own', 'pressed', 'lifted', 'touches', 'hand', 'joints')}
        state['asked'] = [(Path(row['saved']).name, (row['command'], row['target'], row['goal'], row['differs'])) for row in rows]
        if args.grasp_too:  # Not the old answers but one more, and only where several goals make the command and not the picture tell.
            if len(rows) < 2 or len({row['target'] for row in rows}) > 1:
                continue
            state.update(asked=[(None, ('grasp', rows[0]['target'], None, 'other command'))], answered=len(old['rows']))

        def repeats(again, trial=trial):
            for _ in range(100):
                trial._tick(trial.demo.recorder.request)
                again._tick(again.demo.recorder.request)
            return np.array_equal(trial.demo.recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
        yield recording, trial, state, ahead, repeats


def early_state(args, arm, name, seed, rng):
    """A state of the list ``--early``, from which others have grasped already: their saved recording is repeated up to its decision, and the state keeps its id."""
    row = next(row for row in json.loads(args.early.read_text()) if row['id'] == name)
    recording, tick = load_trajectory(args.data / 'trajectories' / row['recording']), row['decision_tick']
    names, hashes = reserved_piles(args.data)
    if recording.doc['pile_id'] in names or recording.doc['pile_sha256'] in hashes:
        raise ValueError('not a training pile')
    told = json.loads((Path(row['folder']) / 'trajectory.json').read_text())['correction']
    if told.get('use') or told['decision_tick'] != tick or told['late'] != row['late']:
        raise ValueError('the list and its recording differ')
    with np.load(Path(row['folder']) / 'motion.npz', allow_pickle=False) as file:
        motion = {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}
    trial = PolicyTrial(arm, recording, None, row['late'], dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    if off := advance(trial, motion, tick):
        raise RuntimeError(f'the recording of the list does not repeat: {off} rad at tick {tick}')
    recorder = trial.demo.recorder
    state = dict(id=row['id'], recording=row['recording'], late=row['late'], tick=tick, policy_from_tick=told['policy_from_tick'], shift_mm=told.get('shift_mm', 0.), seed=seed, weights=told.get('weights'),
                 source_state=told.get('source_state', row['source']), from_rest=row['from_rest'], first_targets=row['grasp_targets'], **{key: told[key] for key in ('decision', 'policy') if key in told})

    def repeats(again):
        for _ in range(100):
            trial._tick(recorder.request)
            again._tick(again.demo.recorder.request)
        return np.array_equal(recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
    yield recording, trial, state, np.repeat(recorder.request[None].copy(), 50, 0), repeats


def whole_state(args, arm, name, seed, rng):
    """The very start of a recording: the pile has settled and the arm is at home. The planner is asked for the recording's own task from there to the end."""
    recording = load_trajectory(args.data / 'trajectories' / name)
    if (recording.doc['pile_id'] in reserved_piles(args.data)[0]) != args.validation:
        raise ValueError('a pile of the other kind')
    trial = PolicyTrial(arm, recording, None, None, dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS))
    recorder, tick = trial.demo.recorder, len(trial.demo.recorder.requested)
    state = dict(id=f"whole-{recording.folder.name}", recording=name, late=None, tick=tick, policy_from_tick=tick, shift_mm=0., seed=seed, weights=dict(name='recording'), source_state='recording', from_rest=True, made='from the very start', replaces=recording.folder.name)

    def repeats(again):
        for _ in range(100):
            trial._tick(recorder.request)
            again._tick(again.demo.recorder.request)
        return np.array_equal(recorder.q[-1], again.demo.recorder.q[-1]) and np.array_equal(trial.demo.world.poses(), again.demo.world.poses())
    yield recording, trial, state, np.repeat(recorder.request[None].copy(), 50, 0), repeats


def grips(recorder):
    """Whether the jaws hold the target between them. Closed jaws that push it press on one side of it only."""
    force = {link: np.zeros(3) for link in planner.FINGERS}
    for kind, link, _, impulse in recorder._contacts()[0]:
        if kind == 'arm' and link in force:
            force[link] = force[link] + impulse
    one, two = force.values()
    return bool(one @ two < -.3 * np.linalg.norm(one) * np.linalg.norm(two))


def explore(args, arm, recording, trial, state, ahead, repeats, rng):
    """Go on from where ``trial`` stands in every way. ``ahead`` is what the other hand meant to do next."""
    demo, recorder = trial.demo, trial.demo.recorder
    command, tick = recording.command, state['tick']
    goal = state.get('asked_goal', command['goal_xy'])  # A start of ``--starts`` may set its own: then the piece was to go there from the beginning.
    own = command['phrase'], command['target_index'], None if goal is None else [float(v) for v in goal]
    pressed = both_jaws_press(recorder) and grips(recorder)
    lifted = pressed and bool(recorder.carriers()[1] < .1)
    moment, slot = Moment(trial), Slot()
    if not repeats(slot.begin(moment)):  # A kept state must go on exactly as the episode does.
        raise RuntimeError('a kept state does not repeat the episode')
    begin_at = lambda: slot.begin(moment)
    now = continuation.start_command(begin_at(), *own, True).demo
    scene, joints = now.scene, np.asarray(now.world.joints(), float)
    hand, touched = arm.site(joints)[:3], arm_touches(now.world)
    pixels = planner.WristViewAside(arm, scene).seen(joints, scene.poses)
    state.update(own=own, pressed=pressed, lifted=lifted, touches=touched, hand=hand.tolist(), joints=joints.tolist(), rows=[])
    if 'asked' in state:
        before = state.pop('answered', 0)  # Of other answers that this state has already.
        for replaces, choice in state.pop('asked'):
            replaced = {} if replaces is None else dict(replaces=replaces)
            state.update(replaced)
            state['rows'].append(dict(answer(args, arm, recording, state, begin_at, ahead, scene, hand, touched, pixels, before + len(state['rows']), *choice), **replaced))
        state.pop('replaces', None)
        return state
    listed = [(1, [(*own, 'own')])] if args.own_only else variants(own, scene, pixels, directions(arm.site(joints, 'wrist_cam'), [scene.centre(i) for i in range(len(pixels))]), pressed or lifted, args.commands, rng, state.get('first_targets', ()), 0 if state.get('from_rest') else LEAST_PIXELS)  # From rest the wrist camera sees hardly any piece, in recordings too.
    if args.above:  # Only what is asked for tells whether to go down onto the piece, or down on one side of it or the other.
        goals = opposite_pushes(scene, own[1], rng, args.one_push)
        for number, choice in enumerate([('grasp', own[1], None, 'other command')] + [('push', own[1], goal, 'opposite goal') for goal in goals] if goals else []):
            state['rows'].append(answer(args, arm, recording, state, begin_at, ahead, scene, hand, touched, pixels, number, *choice))
            if not state['rows'][-1].get('saved') and not (args.one_push and choice[0] == 'push' and 'too slow' not in str(state['rows'][-1].get('why'))):  # One push is enough: after a failed one the other is tried.
                break
        return state
    if args.lowering:
        number = int(hashlib.sha256(state['id'].encode()).hexdigest()[:6], 16)
        listed = [(3, [('place', own[1], goal, differs) for goal, differs in goals_around(scene, own[1], own[2], number, rng)])] if lifted else []
    elif args.endings:
        listed = [(1, [('place', own[1], goal, 'right below' if not side else 'close goal') for goal in goals]) for side, goals in enumerate(end_goals(scene, own[1], state['seed'], rng))] if lifted else []
        listed = listed if listed and all(goals for _, goals in listed) else []  # Only states with room below the piece and on both sides, so that each gives all three.
    elif args.after_stroke:
        listed = [(1, [(*own, 'own')]), (1, [('push', own[1], there, 'close goal') for there in goals_ahead(recording, scene, own[1], tick, rng)])]
    elif args.beside_goal:
        resting = planner.box_centre(scene.clouds[own[1]])[:2]
        beside = [there for there in close_goals(scene, own[1], rng) if math.dist(resting, there) * 1e3 >= BESIDE_GOAL_MM]
        listed = [(1, [(*own, 'own')]), (1, [('place', own[1], there, 'close goal') for there in beside])] if pressed else []
    elif args.close_goals:
        listed = [(5, [('place', own[1], there, 'close goal') for there in close_goals(scene, own[1], rng)])] if pressed or lifted else []
    elif args.answers < 4 and not args.own_only and not args.near_goal and not args.mid_stroke:  # With room for few answers, each state gives other ones.
        first = int(bool(listed and listed[0][1]) and listed[0][1][0][3] == 'own')
        listed[first:] = [listed[first + i] for i in rng.permutation(len(listed) - first)]
    if args.near_push or args.mid_stroke:  # The same piece to another goal comes before other pieces, two of which are enough.
        listed = [(min(wanted, 2), rows) for wanted, rows in sorted(listed, key=lambda group: not group[1] or ('own', 'other goal', 'other target').index(group[1][0][3]))]
    if args.around:
        listed = []
        pieces = [i for i in planner.target_order(scene.clouds, 'push', rng) if WITHIN[0] < np.hypot(*scene.centre(i)[:2]) < WITHIN[1] and not planner.covered(scene, i)]
        if args.before_push:  # Only the recording's own piece, which the hand is about to come down at.
            gap = float(np.linalg.norm(scene.clouds[own[1]] - blade(arm, joints), axis=1).min())
            beside = not set(touched) - {own[1]} if args.after_strokes else not touched and CLOSE_BY[0] <= gap <= CLOSE_BY[1]  # Right after a stroke the hand still lies at its piece.
            pieces = [i for i in pieces if i == own[1]] if beside and not pressed else []
            for piece in pieces:
                goals = several_goals(scene, piece, blade(arm, joints), own[2] if own[0] == 'push' else None, rng, args.go_round)
                listed = [(len(goals), [('push', piece, goal, 'own' if goal == own[2] else 'opposite goal') for goal in goals])] if goals else []
            pieces = []
        elif args.far:  # On its way: any piece that it is not down beside yet, the recording's own first. From rest the wrist camera sees hardly any, in recordings too.
            unseen = pixels[own[1]] < LEAST_PIXELS
            pieces = sorted((i for i in pieces if (unseen or pixels[i] >= LEAST_PIXELS or i == own[1]) and not grasping.low_beside(hand, scene.clouds[i])), key=lambda i: i != own[1])
            if args.crowded:
                pieces = [i for i in pieces if neighbours(scene, i, args.crowded / 1e3) or len(neighbours(scene, i, args.crowded / 500)) > 1]
        else:  # Down beside a piece, which is the wrong side for at least one of the goals.
            pieces = [] if touched or pressed else [i for i in pieces if grasping.low_beside(hand, scene.clouds[i]) or np.linalg.norm(scene.centre(i)[:2] - hand[:2]) < BESIDE and hand[2] - planner.TABLE_Z < BESIDE_UP]
            pieces.sort(key=lambda i: np.linalg.norm(scene.centre(i)[:2] - hand[:2]))
        for piece in pieces:
            if goals := continuation.pushes_around(scene, piece, rng, math.radians(60 if args.crowded else 110), behind=FINGER if args.crowded else 0.):  # A crowded piece hardly ever has room on opposite sides.
                listed = [(3, [('push', piece, goal, 'opposite goal') for goal in goals])]
                break
    room, began = args.answers, time.time()
    for wanted, choices in listed:
        for choice in choices:
            if args.far and (touched or grasping.low_beside(hand, scene.clouds[choice[1]])):
                continue
            if wanted and room and time.time() - began < STATE_S * args.patience:
                row = answer(args, arm, recording, state, begin_at, ahead, scene, hand, touched, pixels, len(state['rows']), *choice)
                state['rows'].append(row)
                if args.before_push and args.around and 'too slow' in str(row.get('why')):
                    return state  # A pile whose physics is too slow for one goal is so for the others.
                wanted -= bool(row.get('saved'))
                room -= bool(row.get('saved')) or choice[3] == 'own'  # The recording's own command takes its place even if it fails.
    return state


def ladder(arm, begin, goings, row):
    """``goings(begin)``, and if nothing works the same with hands that may do more, step by step (``SHOVES``), as the planner of the play page. ``row['shoves']`` tells the step in use."""
    avoid, poses = [], lambda demo: np.asarray(demo.world.poses(), float)[:, :3]

    def begin_shoving():
        trial = begin()
        trial.demo.arm.shover, trial.demo.arm.avoid = shover, tuple(avoid)
        return trial
    try:
        before = poses(begin().demo)
        for limits in (None, *SHOVES):
            shover, worked = limits and arm.shoving(**limits), False
            row['shoves'] = limits
            for report, going in goings(begin_shoving):
                if limits and report['success']:
                    moved = np.delete(np.linalg.norm(poses(going.demo) - before, axis=1), going.demo.target)
                    if moved.max() > SHOVED[0] or (moved > SHOVED[1]).sum() > SHOVED[2]:
                        report = dict(report, success=False, why='other pieces are shoved too far')
                worked |= report['success']
                if 'grasp' in report and not report['success']:
                    avoid.append(np.array(report['grasp']))
                yield report, going
            if worked or len(avoid) >= MOST_GRASPS:
                return
    finally:
        arm.shover, arm.avoid = None, ()


def answer(args, arm, recording, state, begin_at, ahead, scene, hand, touched, pixels, number, phrase, target, goal, differs):
    """Try one command from the state and save what works."""
    began, centre, mine = time.time(), scene.centre(target), target == state['own'][1]
    pressed, lifted = mine and state['pressed'], mine and state['lifted']
    gap = float(np.linalg.norm(scene.clouds[target] - hand, axis=1).min())
    stage = 'holding' if lifted else 'gripped' if pressed else 'touching' if target in touched else 'touching others' if touched else 'near' if gap < NEAR else 'on the way'
    row = dict(variant=number, command=phrase, target=target, goal=goal, differs=differs, stage=stage, moment=state.get('moment') or ('early' if stage == 'on the way' else 'late'), target_pixels=int(pixels[target]),
               reach_m=float(np.hypot(*centre[:2])), azimuth_rad=math.atan2(centre[1], centre[0]), tries=[])
    if args.close_goals or args.lowering or args.endings:
        row['from_goal_mm'] = from_goal(scene.clouds[target], goal)
    toward, going = aim(arm, ahead) if differs == 'own' and phrase in ('grasp', 'place') else None, None
    demo_recorder.ATTEMPT_LIMIT = TRY_S[phrase] * args.patience
    try:
        ends = rest_of_recording(lambda: continuation.start_command(begin_at(), phrase, target, goal, True), recording, state['tick']) if state.get('made') == 'moving' or state.get('made') == 'after a stroke' and differs == 'own' else None
        fresh = lambda: continuation.start_command(begin_at(), phrase, target, goal, differs == 'own')
        usual = lambda begin: continuation.goings(phrase, begin, pressed=pressed, lifted=lifted, over_first=args.over_first,
                                                  closing=mine and state.get('made') not in ('missed', 'dropped') and (state.get('now') == 'close' or shut(ahead[:16]) is not None), toward=toward)
        for report, going in ends or (ladder(arm, fresh, usual, row) if args.shove and phrase in ('grasp', 'place') and not pressed else usual(fresh)):
            row['tries'].append(report)
            if time.time() - began > ANSWER_S[phrase] * args.patience:
                break
    except demo_recorder.Failed as error:  # Even taking the order back can jam.
        row['tries'].append(dict(success=False, kind=None, why=str(error)))
    demo_recorder.ATTEMPT_LIMIT = PATIENT_S * args.patience
    last = row['tries'][-1] if row['tries'] else dict(success=False, no_plan=True, why='no plan: nothing to try', kind=None)
    row.update(success=last['success'], kind=last['kind'], why=last['why'], seconds=time.time() - began)
    if row['success']:
        recorder, tick = going.recorder, state['tick']
        applied, joints = np.asarray(recorder.applied[tick - 1]), np.asarray(recorder.q[tick])
        row.update(stuck=grasping.is_stuck(begin_at().demo.recorder, arm), order_ahead=float((np.abs(np.degrees(applied - joints)[:5]) / FARTHEST_ORDER).max()),
                   spreads=spreads(at_frames(recorder.requested, tick, 50), applied), seconds_long=(len(recorder.requested) - tick) * DT)
        rise = max(row['tries'][-1].get(key) or 0. for key in ('back_up_mm', 'bend_mm')) / 1e3 if row['kind'] in ('back up', 'small move') else 0.
        row['left_out'] = ('the order was too far ahead of the hand' if row['order_ahead'] > 1 else 'the answer changes too abruptly' if row['spreads'] > MOST_SPREADS
                           else 'rises too far' if rise > MOST_RISE else 'does not close at once' if state.get('now') == 'close' and row['kind'] != 'carry on'
                           else f'stops above the goal first: {going.not_steered}' if (args.lowering or args.hanging or args.endings and differs == 'right below' and row['kind'] != 'let go') and getattr(going, 'not_steered', 'not carried')
                           else 'ends too far off its goal' if args.endings and last['goal_error_mm'] > END_ERROR_MM else 'let go and grasped again' if args.endings and row['kind'] not in ('carry', 'let go') else None)
        row['saved'] = None if row['left_out'] else keep(args, recording, going, row, state)
    return row


def state_file(args, name, seed):
    return args.out / 'states' / f"{'-'.join(name.split('/')[-2:])}-{seed}.json"


def begun_states(path):
    """The finished states of a job that was cut off in the middle, None if it is not begun or done."""
    result = json.loads(path.read_text()) if path.exists() else {}
    return result['states'] if result.get('part') else None


def is_done(path):
    return path.exists() and begun_states(path) is None


def tell(sender, function, job):
    sender.send(function(job))


def in_own_process(job, function=None, times=2):
    """``work`` in a process of its own, again if that is killed, for example because memory ran out.

    A multiprocessing.Pool would lose the job and wait for it for ever. What dies every time gets a result that says so, so
    that it is counted apart from what the planner could not do.
    """
    args, name, seed = job
    path, codes = state_file(args, name, seed), []
    if is_done(path):
        return name, 'done before'
    context = multiprocessing.get_context('spawn')
    while len(codes) < times:
        receiver, sender = context.Pipe(False)
        process = context.Process(target=tell, args=(sender, function or work, job))
        process.start()
        sender.close()
        try:
            return receiver.recv()
        except EOFError:
            process.join()
            codes.append(process.exitcode)
            print(time.strftime('%H:%M:%S'), name, f'process died, exit code {process.exitcode}', flush=True)
        finally:
            receiver.close()
            process.join()
    write_result(path, dict(states=[], name=name, seed=seed, died=codes, error=f'process died {times} times', validation=args.validation))
    return name, f'process died {times} times'


def write_result(path, result):
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(result))
    partial.rename(path)


def work(job):
    args, name, seed = job
    path = state_file(args, name, seed)
    began, states, words = time.time(), begun_states(path) or [], ''
    finished = {state['id'] for state in states}  # The same states are found again, as ``seed`` draws them.
    most = getattr(args, 'this_time', None)
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S * args.patience
        demo_recorder.engine(wheels=args.data / 'engine')
        arm, rng = planner.Arm(str(args.data / 'robot' / ROBOT)), np.random.default_rng(seed)
        arm.slanted = True  # Goals far out are beyond an upright hand.
        for found in (kept_states if args.remake else early_state if args.early else policy_states if args.attempts else empty_states if args.empty else missed_states if args.missed else struck_state if args.after_stroke else whole_state if args.whole else recorded_state)(args, arm, name, seed, rng):
            if finished and found[2]['id'] in finished:
                continue
            if most and len(states) - len(finished) >= most:
                return name, words + 'more later'  # What is done is written, as a part.
            states.append(explore(args, arm, *found, rng))
            words += ' '.join(f"{row['command']}:{row['kind'] if row['success'] else '-' if row['tries'] and not row['tries'][-1].get('no_plan') else 'x'}" for row in states[-1]['rows']) + ' | '
            if args.live:  # A round may be cut off at any time: what is done counts.
                write_result(path, dict(states=states, part=True, validation=args.validation, seconds=time.time() - began))
        result = dict(states=states)
    except Exception as error:
        result = dict(states=states, name=name, seed=seed, error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-1500:])
        words += result['error']
    write_result(path, dict(result, validation=args.validation, seconds=time.time() - began))
    return name, words


def arriving(args):
    """Jobs for the attempts of a folder while it still grows, until the file ``--live`` is there and no attempt is left. An attempt is taken once its motion and decisions can be read."""
    given = set()
    while True:
        closed, left = args.live.exists(), 0
        path = args.attempts / 'attempts.jsonl'
        for text in path.read_text().split('\n')[:-1] if path.exists() else ():  # The last line may still be on its way.
            if not text.strip():
                continue
            line = json.loads(text)
            name = f"{args.attempts}/{line['attempt']}"
            if name in given or not line['motion'] or line['command'] not in args.from_commands or (args.near_goal or args.after_pick) and line['command'] != 'place' or (args.near_goal or args.after_pick or args.failed_only) and line['success']:
                continue
            try:
                for kind in ('motion', 'decisions'):
                    with np.load(args.attempts / kind / f"{line['attempt']}.npz", allow_pickle=False) as file:
                        file['time_s']
            except Exception:
                left += 1
                continue
            given.add(name)
            yield args, name, args.seed
        if closed:
            if left:
                print(left, 'attempts whose files cannot be read', flush=True)
            return
        time.sleep(5)


def each_once_first(jobs, processes, allowed, run=in_own_process):
    """Work on live ``jobs`` so that every attempt gets one state answered before any gets its second. Yields what ``run`` returns.

    ``allowed`` says how many may be worked on right now. A job that ends as a part comes back behind all fresh ones and is then finished.
    """
    waiting, results, lock, state = [], queue.Queue(), threading.Lock(), dict(busy=0, more=True)

    def feed():
        try:
            for number, (args, name, seed) in enumerate(jobs):
                with lock:
                    heapq.heappush(waiting, (0, number, (argparse.Namespace(**{**vars(args), 'this_time': 1}), name, seed)))
        except Exception as error:
            results.put(error)
        finally:
            state['more'] = False

    def serve():
        while True:
            with lock:
                over = not state['more'] and not waiting and not state['busy']
                turn, number, job = heapq.heappop(waiting) if waiting and state['busy'] < allowed() else (None, None, None)
                state['busy'] += job is not None
            if over:
                return results.put(None)
            if job is None:
                time.sleep(.5)
                continue
            try:
                result = run(job)
            except Exception as error:
                result = error
            with lock:
                state['busy'] -= 1
                if turn == 0 and begun_states(state_file(*job)) is not None:
                    heapq.heappush(waiting, (1, number, (argparse.Namespace(**{**vars(job[0]), 'this_time': None}), *job[1:])))
            results.put(result)
    for target in [feed] + [serve] * processes:
        threading.Thread(target=target, daemon=True).start()
    ended = 0
    while ended < processes:
        result = results.get()
        if isinstance(result, Exception):
            raise result
        if result is None:
            ended += 1
        else:
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--states', type=int, default=100)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--shove', action='store_true', help='grasps and places for which nothing works: again with fingers that shove neighbours aside, slanted jaws, wider pieces and finer leans')
    parser.add_argument('--patience', type=float, default=1., help='all limits in seconds times this: 3 for processes at nice 10 to 19, which the Mac runs at a third of the speed')
    parser.add_argument('--limit', type=Path, help='a file with the number of states to work on at once, up to --processes; read again before every state')
    parser.add_argument('--commands', nargs='+', choices=COMMANDS, default=list(COMMANDS))
    parser.add_argument('--from-commands', nargs='+', choices=COMMANDS, default=list(COMMANDS), help='recordings to take states from')
    parser.add_argument('--over-first', action='store_true', help='pushes go to their next stroke over the piece where they can, and along the table only if that fails')
    parser.add_argument('--own-only', action='store_true', help='only go on with the recording\'s own command')
    parser.add_argument('--attempts', type=Path, help='a folder of policy attempts: take the states from their decisions instead of from recordings')
    parser.add_argument('--starts', type=Path, help='a JSON list of moments shared with other sets: name, recording, late, shift_mm, hold_frames, made; with --after-strokes the hand may still touch the piece and goes on as recorded')
    parser.add_argument('--early', type=Path, help='a JSON list of early states that others have grasped from (id, pile, recording, late, decision_tick, folder, grasp_targets, from_rest): start there, and ask for their pieces first')
    parser.add_argument('--decisions', type=int, default=4, help='with --attempts: the most from one failed attempt')
    parser.add_argument('--at', type=Path, help='with --attempts: a JSON file {attempt: [[seconds, what went wrong], ...]} in the attempt\'s own time. Takes the last decision by each of these moments, and only the attempts it names')
    parser.add_argument('--near-goal', type=float, help='only places, from when the piece is this close to its goal in millimetres. With --attempts failed ones: two thirds held up, one third set down and let go. Otherwise recordings, held up and the hand shifted')
    parser.add_argument('--close-goals', action='store_true', help='with --near-goal and recordings: ask only for goals right below the held piece and 5 to 30 mm away on all sides')
    parser.add_argument('--places-of', type=Path, nargs='+', help='with --close-goals and --validation: evaluation sets like OUT; take the states from their places, on piles that have no place among the recordings')
    parser.add_argument('--mid-stroke', action='store_true', help='pushes from the middle of a recorded stroke, the hand carried past the middle of the piece, to one side of it, or too high')
    parser.add_argument('--recordings', type=Path, help='a file with the only recordings (pile/trajectory) to take states from')
    parser.add_argument('--not-piles', type=Path, help='a file with piles to take no recordings from')
    parser.add_argument('--near-push', action='store_true', help='states of push recordings during a stroke or shortly before one')
    parser.add_argument('--far', action='store_true', help='states of recordings before anything is grasped or pushed, and only pieces the hand is not low beside: these ways go to rest above the piece, as recordings do')
    parser.add_argument('--now', choices=('close', 'lower', 'release'), help='places of recordings from right before the jaws close at the grasp, right before the piece is let down, or right before the jaws open at the goal')
    parser.add_argument('--low', action='store_true', help='places of recordings from the second half of the way down to the grasp, the hand 5 to 20 mm off')
    parser.add_argument('--unlike', type=Path, nargs='+', help='with --near-goal: the sets made from the same attempts without it; their decisions are not taken again')
    parser.add_argument('--remake', type=Path, help='an older OUT: ask its states again for the same commands, targets and goals, where the planner now moves differently (scripts/list_remade.py lists old and new)')
    parser.add_argument('--again', nargs='+', default=[], help='with --remake: kinds of answers to give again although the planner usually goes on as before')
    parser.add_argument('--only', type=Path, help='with --remake: a file with the ids of the recordings to give again, instead of choosing by kind')
    parser.add_argument('--standing-only', action='store_true', help='with --remake: only states in which the hand stands; the others stay as they are')
    parser.add_argument('--skip', type=Path, nargs='+', help='other folders like OUT, which must not grow any more: leave out what they have finished')
    parser.add_argument('--lowering', action='store_true', help='places on the way down, the hand still sinking and the piece 3 to 15 mm off: from recordings with the hand carried aside, or with --attempts every such decision that the sets --unlike have no answer for. Asks for the own goal and others evenly around the piece')
    parser.add_argument('--hanging', action='store_true', help='places whose hand stands still with the piece 5 to 40 mm up over its goal, up to 10 mm off: from recordings stopped there, or with --attempts the decisions where a policy hangs')
    parser.add_argument('--around', action='store_true', help='one piece of each state is pushed to three goals about 120 degrees apart, so that only the goal tells from which side to come: with --far a piece ahead, with --near-push or --attempts one that the hand is down beside')
    parser.add_argument('--missed', action='store_true', help='pairs of states from one moment of the first stroke of a recorded push: once the hand made it too high, beside the piece or too short and never touched it, once the piece moves')
    parser.add_argument('--after-stroke', action='store_true', help='recorded pushes right after their last stroke, the piece at its goal: asked for that goal, where the recording itself ends, and for one farther ahead')
    parser.add_argument('--empty', action='store_true', help='pairs of states from one moment of a recorded place shortly after the jaws have closed: once they are shut on nothing, because they closed beside the piece or lost it on the way, once they hold it')
    parser.add_argument('--beside-goal', action='store_true', help='with --now release: the piece rests at its goal, and is asked for there and for a goal 10 to 30 mm away')
    parser.add_argument('--endings', action='store_true', help='places with the piece in the hand 5 to 50 mm up: one goal right below it and one 5 to 35 mm away on each of two opposite sides; kept only if it ends within 4 mm')
    parser.add_argument('--up-mm', type=float, nargs=2, default=END_UP_MM, help='with --endings: lowest and highest that the piece is held')
    parser.add_argument('--after-pick', action='store_true', help='with --attempts: failed places, from what went wrong after the piece had been lifted, at most 3 decisions of each')
    parser.add_argument('--before-push', action='store_true', help='with --attempts: failed pushes, from some seconds before the hand first meets the piece at a wrong place, from where it hesitates behind the piece, and from its wrong side. '
                        'With recordings and --around: pushes shortly before the first touch, the hand carried aside. With --around the piece is asked for in up to four clearly different directions, one of which suits the hand')
    parser.add_argument('--after-strokes', action='store_true', help='with --before-push and --attempts: instead right after every stroke that left the piece short of its goal, and right before one; none that the sets --unlike have')
    parser.add_argument('--left', type=float, nargs=2, metavar=('MM', 'MM'), help='with --after-strokes and --attempts: only where the piece has so many millimetres to go, from .. to; otherwise 15 or more. A push must move its piece by 10')
    parser.add_argument('--leaving', action='store_true', help='with --after-strokes and --attempts: right after a stroke, once the hand leaves the piece, and once it is gone from it, as if the push were done; instead of right before a stroke')
    parser.add_argument('--go-round', type=float, default=0., help='with --before-push and --around: one goal lies at least so many degrees off the direction that suits the hand')
    parser.add_argument('--crowded', type=float, default=0., metavar='MM', help='with --around and --far: only pieces with another one this close, or two within twice that')
    parser.add_argument('--above', action='store_true', help='the hand stands still straight above a piece: it is asked to grasp it and to push it to two opposite sides')
    parser.add_argument('--one-push', action='store_true', help='with --above: also pieces with room for a push to one side only')
    parser.add_argument('--grasp-too', action='store_true', help='with --remake: from every state with two pushes or more also a grasp of the same piece, and nothing else')
    parser.add_argument('--each-once-first', action='store_true', help='with --live: one state of every attempt before the second of any')
    parser.add_argument('--live', type=Path, help='with --attempts: take attempts as they are written, until this file is there')
    parser.add_argument('--failed-only', action='store_true', help='with --live: nothing from attempts that succeeded')
    parser.add_argument('--whole', type=Path, help='a file with recordings (pile/trajectory): do their own tasks again from the very start; needs --own-only')
    parser.add_argument('--answers', type=int, default=4, help='the most to save from one state')
    parser.add_argument('--validation', action='store_true', help='states on validation piles, marked "evaluation only"; give it an OUT of its own')
    args = parser.parse_args()
    kinds = {json.loads(path.read_text()).get('validation', False) for path in args.out.glob('states/*.json')}
    if kinds - {args.validation}:
        parser.error('training and evaluation states must not share a folder')
    if args.validation and args.attempts:
        parser.error('--validation takes its states from recordings')
    if args.near_goal and (args.starts or not args.attempts and args.from_commands != ['place']):
        parser.error('--near-goal needs --attempts or --from-commands place')
    if args.mid_stroke and (args.near_push or args.lowering or args.near_goal or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.remake or args.attempts or args.from_commands != ['push'] or args.commands != ['push']):
        parser.error('--mid-stroke needs --from-commands push --commands push, and recordings')
    if args.near_push and (args.starts or args.attempts or args.near_goal or args.from_commands != ['push'] or args.commands != ['push']):
        parser.error('--near-push needs --from-commands push --commands push, and recordings')
    if args.close_goals and (not args.near_goal or args.attempts):
        parser.error('--close-goals needs --near-goal and recordings')
    if args.places_of and not (args.close_goals and args.validation):
        parser.error('--places-of needs --close-goals and --validation')
    if args.far and (args.near_goal or args.near_push or args.attempts):
        parser.error('--far is for moments of recordings, without --near-goal or --near-push')
    if args.now and (args.far or args.near_goal or args.near_push or args.attempts or args.starts or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--now needs --from-commands place --commands place, and recordings')
    if args.low and (args.far or args.now or args.near_goal or args.near_push or args.attempts or args.starts or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--low needs --from-commands place --commands place, and recordings')
    if args.at and not (args.attempts and args.own_only and (args.before_push or args.after_pick) and not args.after_strokes):
        parser.error('--at needs --attempts, --own-only and either --before-push or --after-pick, without --after-strokes')
    if args.left and not (args.after_strokes and args.attempts and 8 < args.left[0] < args.left[1]):
        parser.error('--left belongs to --after-strokes with --attempts, and begins above the 8 mm within which a push has succeeded')
    if args.after_strokes and not (args.before_push and (args.attempts or args.starts and args.around != args.own_only) and args.commands == ['push']):
        parser.error('--after-strokes belongs to --before-push --commands push with --attempts, or with --starts and either --around or --own-only')
    if args.leaving and not (args.after_strokes and args.attempts):
        parser.error('--leaving belongs to --after-strokes with --attempts')
    if bool(args.unlike) != bool(args.near_goal and args.attempts) and not args.lowering and not args.after_strokes:
        parser.error('--unlike belongs to --near-goal with --attempts')
    if (args.lowering or args.hanging) and (args.lowering and args.hanging or args.near_goal or args.near_push or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--lowering and --hanging need --from-commands place --commands place, and recordings or --attempts')
    if (args.missed or args.after_stroke) and (args.missed and args.after_stroke or args.empty or args.lowering or args.hanging or args.near_goal or args.near_push or args.mid_stroke or args.around or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.remake
                                               or args.attempts or args.missed != args.own_only or args.from_commands != ['push'] or args.commands != ['push']):
        parser.error('--missed (with --own-only) and --after-stroke (without) need --from-commands push --commands push, and recordings')
    if args.empty and (args.lowering or args.hanging or args.near_goal or args.near_push or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.remake or args.attempts or not args.own_only or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--empty needs --from-commands place --commands place --own-only, and recordings')
    if args.endings and (args.lowering or args.hanging or args.empty or args.near_goal or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.remake or args.attempts or args.own_only or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--endings needs --from-commands place --commands place, and recordings')
    if args.after_pick and (not args.attempts or args.near_goal or args.lowering or args.hanging or args.from_commands != ['place'] or args.commands != ['place']):
        parser.error('--after-pick needs --attempts, --from-commands place and --commands place')
    if args.before_push and (args.after_pick or args.near_goal or args.near_push or args.mid_stroke or args.lowering or args.hanging or args.endings or args.empty or args.missed or args.after_stroke or args.far or args.now or args.low or args.close_goals or args.starts and not args.after_strokes or args.early or args.remake
                             or args.commands != ['push'] and args.commands != ['push', 'view'] or not args.attempts and (not args.around and not args.starts or args.from_commands != ['push'])):
        parser.error('--before-push needs --commands push (or push view), and --attempts, or recordings with --from-commands push and --around')
    if args.above and (args.before_push or args.around or args.near_goal or args.near_push or args.mid_stroke or args.lowering or args.hanging or args.endings or args.empty or args.missed or args.after_stroke or args.far or args.now or args.low or args.close_goals or args.starts or args.early or args.remake or args.attempts or args.whole
                       or args.own_only or set(args.from_commands) - {'grasp', 'place'} or set(args.commands) != {'grasp', 'push'}):
        parser.error('--above needs --commands grasp push, --from-commands grasp and/or place, and recordings')
    if args.crowded and not (args.around and args.far):
        parser.error('--crowded belongs to --around --far')
    if args.one_push and not args.above:
        parser.error('--one-push belongs to --above')
    if args.grasp_too and (not args.remake or args.only):
        parser.error('--grasp-too belongs to --remake')
    if args.beside_goal and (args.now != 'release' or args.own_only):
        parser.error('--beside-goal needs --now release, without --own-only')
    if args.whole and not args.own_only:
        parser.error('--whole needs --own-only')
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    for name in ('piles', 'robot', '.rust-pile-flat-index.json'):  # Readers look for them beside the recordings.
        if not (args.out / name).exists():
            (args.out / name).symlink_to(os.path.relpath(args.data / name, args.out))
    if args.remake:
        jobs = [(args, str(path), 0) for path in sorted((args.remake / 'states').glob('*.json'))
                if any(asked_again(args, row) for state in json.loads(path.read_text())['states'] for row in state['rows'])]
    elif args.early:  # Hands at rest first, and one state of each pile before a second.
        shown = {}
        for row in sorted(json.loads(args.early.read_text()), key=lambda row: not row['from_rest']):
            shown.setdefault(row['pile'], []).append(row['id'])
        jobs = [(args, name, args.seed) for names in itertools.zip_longest(*(names[:2] for names in shown.values())) for name in names if name][:args.states]
    elif args.attempts and args.live:
        jobs = arriving(args)
    elif args.attempts:
        lines = [json.loads(line) for line in (args.attempts / 'attempts.jsonl').read_text().splitlines()]
        jobs = [(args, f"{args.attempts}/{line['attempt']}", args.seed) for line in lines if line['motion'] and line['command'] in args.from_commands]
        if args.at:
            asked = json.loads(args.at.read_text())
            if unknown := set(asked) - {line['attempt'] for line in lines}:
                parser.error(f'--at names attempts that are not there: {sorted(unknown)}')
            jobs = [job for job in jobs if job[1].rsplit('/', 1)[1] in asked]
        if (args.near_goal or args.after_pick) and not args.at:  # With ``--at`` the file says which, also of those that succeeded.
            failed = {f"{args.attempts}/{line['attempt']}" for line in lines if line['command'] == 'place' and not line['success']}
            jobs = [job for job in jobs if job[1] in failed]
        if args.before_push and not args.at:
            failed = {f"{args.attempts}/{line['attempt']}" for line in lines if not line['success']}
            jobs = [job for job in jobs if job[1] in failed]
    elif args.starts:
        piles, shown = {name.split('/')[0] for name, _ in draw_states(args.data, 10000, 0, list(COMMANDS), args.validation)}, {}  # Many more than there are piles, as each round goes through all of them once.
        for row in json.loads(args.starts.read_text()):
            shown.setdefault(row['recording'].split('/')[0], []).append(row['name'])
        if wrong := set(shown) - piles:
            parser.error(f'piles of the other kind: {sorted(wrong)}')
        jobs = [(args, name, args.seed) for names in itertools.zip_longest(*shown.values()) for name in names if name]  # One of each pile, then a second.
    elif args.whole:
        jobs = [(args, name, args.seed) for name in args.whole.read_text().split()]
    elif args.places_of:
        jobs = [(args, *state) for state in draw_places(args.data, args.places_of, args.states, args.seed)]
    else:
        jobs = [(args, *state) for state in draw_states(args.data, args.states, args.seed, args.from_commands, args.validation)]
        if args.recordings:
            only = set(args.recordings.read_text().split())
            jobs = [job for job in jobs if job[1] in only]
        if args.not_piles:
            without = set(args.not_piles.read_text().split())
            jobs = [job for job in jobs if job[1].split('/')[0] not in without]
        if args.lowering or args.mid_stroke or args.endings or args.hanging or args.empty or args.missed or args.above:  # Numbered, so that their directions, heights, or the ways to be off, are even.
            jobs = [(args, name, args.seed * 10000 + number) for number, (_, name, _) in enumerate(jobs)]
    if args.skip:  # Finished there already.
        jobs = [job for job in jobs if not any(state_file(argparse.Namespace(out=out), *job[1:]).exists() for out in args.skip)]
    if args.each_once_first:
        for name, words in each_once_first(jobs, args.processes, lambda: int(args.limit.read_text()) if args.limit else args.processes):
            print(time.strftime('%H:%M:%S'), name, words, flush=True)
        return
    busy, lock = [0], threading.Lock()

    def when_free(job):
        """Wait until fewer jobs run than the file ``--limit`` allows right now, so that a long run can make room and take it back."""
        while args.limit and not is_done(state_file(*job)):
            with lock:
                if busy[0] < int(args.limit.read_text()):
                    busy[0] += 1
                    break
            time.sleep(2)
        else:
            return in_own_process(job)
        try:
            return in_own_process(job)
        finally:
            with lock:
                busy[0] -= 1
    with ThreadPool(args.processes) as pool:
        for name, words in pool.imap_unordered(when_free, jobs, chunksize=1):
            print(time.strftime('%H:%M:%S'), name, words, flush=True)


if __name__ == '__main__':
    sys.exit(main())
