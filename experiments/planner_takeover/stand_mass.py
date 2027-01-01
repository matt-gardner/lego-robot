"""Many hands that stand at a piece with open jaws, a little off or right, each with the planner's answer: shift and turn, close, lift.

usage: stand_mass.py DATA OUT --not-piles FILE [FILE ...] [--piles N] [--pieces 10] [--each 4] [--processes 8] [--seed 1]     goes on where it stopped; OUT/states/PILE-SEED.json, OUT/all/trajectories

The policy's commonest failure from rest (31 Dec): it stands open at the piece, mostly turned wrong, and doesn't close. No travelling here: the joints are set where nothing is touched, the hand stands there for half a second and is then asked.
A pile is placed as for a recording, with its walls, but anew, and settles once. For every told piece the grasp comes first, as recordings choose it, and the hands are drawn around it: 0 to 30 mm beside, 0 to 30 mm higher, wrist 0 to 90 degrees off either way;
every fourth stands right and only has to close. The answer goes to the grasp nearest to the hand, in one try; what fails is left out. Cheap checks come first: free of pieces, in the picture, one clear way round.
``correction.side``: place "stands off" or "stands right", what was drawn and what the nearest grasp is off. ``correction.right_grasps``: every grasp that fits there, at most one in 4 mm: hand position (3), turn as a quaternion wxyz (4), closing way in degrees.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import types
import zlib

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

import elsewhere
import flowing
from guard import guard_piles
import new_starts
from other_targets import evaluation_piles, in_reach, reserved_piles
import rulers
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.pile_state import load_pile
from so101.policy_trial import SETTLE_S, PolicyTrial
import turned_near_piece

turning = side.turning
BESIDE, HIGH, RIGHT = .025, .025, .06  # Metres, metres; share that stands right.
TURNS = (.03, 0., 10.), (.24, 10., 30.), (.46, 30., 60.), (.27, 60., 90.)  # Shares of the others' turns, in degrees: asked for are 15, 30, 40 and 15% of all, and large ones fail more often or end at a nearer grasp.
NEAR, OVER = .030, .035  # The hand point from the piece's origin, as standing hands of the policy are counted.
DRAWS, OPTIONS, STAYS, ONE_TRY_S = 12, 80, .002, 60.
GOLDEN = 2.39996  # Radians, 137.5 degrees: between the places of the robot round one pile, so that any number of them is spread evenly.
LITTLE, NOT_OFF = ((.005, .015), (.005, .020), (10., 35.)), (.003, .003, 4.)  # Near misses, which the policy takes for right and closes at (126 plays of 31 Dec): metres beside, metres too high, degrees turned, one to three of them at once; the others stay below the second values.
COMES_DOWN, TAKES_UP_S, WAYS = (.010, .040), .3, []  # Metres over the grasp of a hand that is still coming down; seconds in which it takes up the play's motion.
WAYS_DOWN = Path('/mnt/data/lego-planner-takeover/work/ways-down.npz')
SHUT = .22  # Share of the others whose jaws are shut, 4 to 20 mm beside, as right after closing on nothing.
SWITCH = .005, 15., .003, 60.  # Another grasp this many metres farther at most counts as as near; degrees of turn between them; metres to go, and degrees between the two ways, from which they are different motions.
FLOW = 'arrived'  # How the way goes over into closing and lifting: one of ``flowing.KINDS``. Set by --flow in every process.


class Standing(PolicyTrial):
    """An episode that begins with the arm standing at ``q``."""

    def __init__(self, arm, scene, target, q):
        self.own_build, self.command, self.goal = True, 'grasp', None
        self.start(Demonstration(elsewhere.posed(arm, q), scene, 'grasp', target, {}, saved=True), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm = arm
        recorder = self.demo.recorder
        for _ in range(round(SETTLE_S / DT)):
            self._tick(recorder.request)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(recorder.request)
        self.begin(30.)


class Coming(Standing):
    """An episode that begins with the arm coming down to ``q`` as the policy did in a play: that play's last second of orders, moved over to ``q`` joint by joint and carried out in the engine, so that joints, speeds and orders before the decision belong together.

    The arm begins at rest where the second begins and takes up the play's motion within ``TAKES_UP_S``."""

    def __init__(self, arm, scene, target, q, way):
        joints, orders = (np.c_[part[:, :5], np.zeros(len(part))] for part in way)  # The jaws stay as they are.
        self.own_build, self.command, self.goal = True, 'grasp', None
        self.start(Demonstration(elsewhere.posed(arm, q + joints[0]), scene, 'grasp', target, {}, saved=True), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm = arm
        recorder, rest = self.demo.recorder, q + joints[0]
        for _ in range(round(SETTLE_S / DT)):
            self._tick(recorder.request)
        begins = np.array(recorder.request, float) - rest
        for tick, order in enumerate(orders):
            share = min(1., (tick + 1) * DT / TAKES_UP_S)
            share *= share * (3 - 2 * share)
            self._tick(q + share * order + (1 - share) * (joints[0] + begins))
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(q + orders[-1])
        self.begin(30.)


def coming_down(arm, obstacles, q, rng):
    """One of the policy's ways down whose whole second is free when it ends at ``q``, as ``(joints, orders)`` from there, or None."""
    if not WAYS:
        with np.load(WAYS_DOWN) as file:
            fit = (file['info'][:, 2] < -20) & (file['info'][:, 2] > -150) & (np.hypot(file['info'][:, 0], file['info'][:, 1]) < 80)
            WAYS.extend(zip(file['joints'][fit].astype(float), file['orders'][fit].astype(float)))
    for i in rng.permutation(len(WAYS))[:12]:
        joints, orders = WAYS[i]
        if all(side.free(arm, obstacles, q + np.r_[row[:5], 0.]) for row in joints[::50]):
            return joints, orders
    return None


class Careful(flowing.KeepsOthers, flowing.Flowing):
    """Gives up on arrival if another piece was pushed or the told one: the audit would refuse the answer."""


def one_try(arm, slot, moment, hand, make):
    """In place of ``turn_data.grasp``: the nearest grasp once, or nothing."""
    demo_recorder.ATTEMPT_LIMIT, done = ONE_TRY_S, []
    for report, going in grasping.corrections(lambda: slot.begin(moment), hand, 1, most=1, make=Careful if FLOW == 'arrived' else flowing.KINDS[FLOW]):
        done.append(report)
    demo_recorder.ATTEMPT_LIMIT = turning.PATIENT_S
    return done, going


LIKE = {'too high': ((0., .010), (.012, .040)), 'far beside': ((.020, .065), (0., .020))}  # Metres beside and over the grasp of hands like those in Matt's plays that closed on nothing (31 Dec: 0 to 9 mm beside and 18 to 27 over it, 14 to 63 beside and 4 to 16 over it).


EMPTY, EMPTY_OFF = False, ((.005, .025), (0., .006), (12., 60.))  # Set by --empty in every process. Metres beside and over the grasp and degrees of turn, all at once, of hands that have just closed on nothing at the right height: of 300 such closings in the loop's plays the middle half stood 5 to 15 mm beside and 10 to 48 degrees off.


def drawn(arm, scene, target, obstacles, grasp, right, rng, limits, shut=False, like=None, little=False, coming=False):
    """``(joints, what was drawn)`` of a hand near ``grasp`` that is free and near the piece, or None."""
    origin = scene.poses[target][:3]
    near, over = (NEAR, OVER) if like is None else (NEAR + LIKE[like][0][1], OVER + LIKE[like][1][1])
    for _ in range(DRAWS):
        way, size = rng.uniform(-math.pi, math.pi), 0. if right else rng.uniform(0., BESIDE)
        least, most = TURNS[int(rng.choice(len(TURNS), p=[share for share, *_ in TURNS]))][1:]
        high, turn = (rng.uniform(0., .002), rng.uniform(-3., 3.)) if right else (HIGH * rng.uniform(0., 1.) ** 2, rng.choice([-1., 1.]) * rng.uniform(least, most))
        jaw = float(grasp['opened'] if rng.random() < .5 else rng.uniform(grasp['opened'], max(grasp['opened'], arm.opened)))
        if little:
            off = rng.permutation(3)[:rng.integers(1, 4)]
            size, high, turn = (rng.uniform(*LITTLE[k]) if k in off else rng.uniform(0., NOT_OFF[k]) for k in range(3))
            turn *= rng.choice([-1., 1.])
            if coming:
                high = rng.uniform(*COMES_DOWN)
        if shut:  # As right after closing on nothing.
            size, jaw = rng.uniform(.004, .020), float(rng.uniform(planner.CLOSED, planner.CLOSED + .08))
            if EMPTY:
                size, high, turn = rng.uniform(*EMPTY_OFF[0]), rng.uniform(*EMPTY_OFF[1]), rng.choice([-1., 1.]) * rng.uniform(*EMPTY_OFF[2])
        if like is not None:
            size, high = rng.uniform(*LIKE[like][0]), rng.uniform(*LIKE[like][1])
        moved = grasping.move_hand(arm, np.r_[grasp['at'], jaw], [size * math.cos(way), size * math.sin(way), high])
        if moved is None:
            continue
        q = np.r_[moved, jaw]
        q[4] += math.radians(turn)
        if not limits[4, 0] + .05 < q[4] < limits[4, 1] - .05:
            continue
        hand = arm.site(q)[:3]
        if np.linalg.norm(hand[:2] - origin[:2]) > near or hand[2] - origin[2] > over + (COMES_DOWN[1] - LITTLE[1][1] if coming else 0.) or not side.free(arm, obstacles, q) or arm.jams(q):
            continue
        return q, dict(beside_mm=round(size * 1e3, 1), high_mm=round(high * 1e3, 1), turn_deg=round(turn, 1), jaw=round(jaw, 3))
    return None


TURNED = 10., 40.  # Degrees.
NEAREST, NEAR_ONES = .080, 2  # Metres from the camera beyond which the nearer hands of a set stand where they can, and how many: after sets with one such hand and up to four farther ones, plans from 80 to 95 mm went over 10 mm too far in 14% instead of 2%.
LADDER, FARTHEST, HARD, FAR_ONES, LEAST_SHORT = 1.12, .130, .095, 2, .006  # Picture sizes of pieces on a line of sight are powers of the first, or half way between two, so that pieces of different real size are met at the same picture size; metres from the camera to the grasp: the farthest, and from where the policy reads the distance wrong (1 January: 37% of its plans end over 10 mm short there, 13% at 80 to 95 mm); hands of a set that stand so far off; metres short at least. The camera is 69 mm from the grasp point between the fingers.
SAME_GRASP, LEANS = (.003, 8.), []  # Metres and degrees within which two grasps are the same one.
LEANS_OF_PLAYS = Path('/mnt/data/lego-planner-takeover/work/leans-of-short-closings.json')  # Degrees the fingers lean toward the camera in the 34 first closings of rounds 1 to 7 that were short along the line of sight.


GRASPS, LEANS_TRIED = 4, 3  # Grasps of a piece at which a hand can stand, and leans of the policy's hands, that are looked at for a set. With more leans tried, those for which there is room would prevail over those the policy has.


def stands(arm, obstacles, q):
    return q is not None and side.free(arm, obstacles, q) and not arm.jams(q)


def lean_of(arm, q):
    """Radians that the fingers lean toward the camera at joints ``q``."""
    down = planner.rotation(arm.site(q)[3:]).T @ [0., 0., -1.]
    return math.atan2(down[1], -down[2])


def sight_set(arm, scene, target, obstacles, options, seed, rng, turned, least, outward=False):
    """The first ``line_of_sight`` with the hand that stands right and at least ``least`` hands in all, over the grasps among ``options`` at which a hand can stand, and for each the policy's leans in a drawn order. Or why there is none. Mostly the first grasp and lean will do, so others are looked for only when they are needed.

    ``outward``: the leans count from the grasp's own, for pieces far from the robot, where the arm can only lean outward (26 instead of 13 of 49 such grasps then have a line)."""
    if not LEANS:
        LEANS.extend(json.loads(LEANS_OF_PLAYS.read_text()))
    turn, grasps, why = math.radians(rng.choice([-1., 1.]) * rng.uniform(*TURNED)) if rng.random() < turned else 0., [], 'no grasp fits'
    leans = np.radians(rng.permutation(LEANS)[:LEANS_TRIED].astype(float))
    for option in options:
        grasp = grasping.fit(arm, obstacles, option, seed)
        if grasp is None:
            continue
        if not stands(arm, obstacles, np.r_[grasp['at'], grasp['opened']]):
            why = why if grasps else 'no hand can stand at a grasp'
            continue
        if any(same_grasp(arm, grasp, other) for other in grasps):
            continue
        grasps.append(grasp)
        why, own = 'no line of sight with enough free hands', lean_of(arm, np.r_[grasp['at'], 0.]) if outward else 0.
        for lean in leans + own:
            if (line := line_of_sight(arm, scene, target, obstacles, grasp, rng, float(lean), turn, least)) is not None:
                return line
        if len(grasps) == GRASPS:
            break
    return why


def drawn_hands(rng, rows, most):
    """At most ``most`` of ``rows``, drawn at random and in their order."""
    return [rows[i] for i in sorted(rng.permutation(len(rows))[:most])]


def line_of_sight(arm, scene, target, obstacles, grasp, rng, lean, turn, least):
    """``(grasp, what was drawn, hands)``: a list of ``(metres short, step of the ladder of picture sizes, joints or None if not free)``, first the hand that stands right, then the others from far to near. All see ``grasp`` at the same place of the wrist picture, between the fingers. None if the first or too many of the others are not free for ``least`` in all.

    The short ones have the same attitude: turned by ``turn`` off the grasp, and leaning by ``lean``. The grasp is the one that is nearest from 30 mm, so that the answers of all lead to it; that is asked last, as it costs most."""

    def hand(grasp, short):
        seed = np.r_[grasp['at'], grasp['opened']]
        attitude = lambda q: planner.rotation(arm.site(q)[3:])
        def leans(q):
            down = attitude(q).T @ [0., 0., -1.]
            return math.atan2(down[1], -down[2])
        pitch, q, heading = grasp['pitch'], seed, grasp['heading'] + turn
        for _ in range(3):  # Its sign and size follow from the arm's own plane.
            at = arm.ik(grasp['site'], heading, seed, pitch)
            if at is None:
                return None
            q, off = np.r_[at, grasp['opened']], lean - leans(np.r_[at, 0.])
            if abs(off) < math.radians(1):
                break
            more = arm.ik(grasp['site'], heading, seed, pitch + .05)
            if more is None:
                return None
            slope = (leans(np.r_[more, 0.]) - leans(np.r_[at, 0.])) / .05
            if abs(slope) < .3:  # The jaws lie across the arm's plane: this arm cannot lean so.
                break
            pitch += off / slope
            if abs(pitch - min(0., grasp['pitch'])) > .5:  # From the grasp's own: far from the robot all lean outward.
                return None
        sight = grasp['site'] - arm.site(q, 'wrist_cam')[:3]
        at = arm.ik(grasp['site'] - short * sight / np.linalg.norm(sight), heading, q, pitch)
        return None if at is None else np.r_[at, grasp['opened']]

    def ladder(grasp):
        """``(hands, metres across, metres from the camera)``, or None as above."""
        right, at_grasp = np.r_[grasp['at'], grasp['opened']], hand(grasp, 0.)
        if at_grasp is None or not stands(arm, obstacles, right):
            return None
        camera = arm.site(at_grasp, 'wrist_cam')
        seen = (scene.clouds[target] - camera[:3]) @ planner.rotation(camera[3:])
        flat = seen[:, :2] / np.abs(seen[:, 2:])
        angles = np.arange(0, math.pi, math.pi / 12)
        away = float(np.linalg.norm(grasp['site'] - camera[:3]))
        extent = float(np.ptp(flat @ np.array([np.cos(angles), np.sin(angles)]), axis=0).max()) * away  # Metres across, as it is seen from here.
        steps = range(math.ceil(2 * math.log(extent / FARTHEST, LADDER)), math.floor(2 * math.log(extent / (away + LEAST_SHORT), LADDER)) + 1)  # Half steps, from far to near.
        short = [(extent / LADDER ** (step / 2) - away, step / 2) for step in steps]
        near, far = ([row for row in short if (row[0] + away >= HARD) == hard] for hard in (False, True))
        some = drawn_hands(rng, far, FAR_ONES) + drawn_hands(rng, [row for row in near if row[0] + away >= NEAREST] or near, NEAR_ONES)
        hands, missing = [(0., None, right)], 0
        for short, step in some:
            q = hand(grasp, short)
            hands.append((short, step, q if stands(arm, obstacles, q) else None))
            missing += hands[-1][2] is None
            if 1 + len(some) - missing < least:
                return None
        return (hands, extent, away) if 1 + len(some) >= least else None
    for _ in range(3):
        if ladder(grasp) is None or (from_there := hand(grasp, .030)) is None:
            return None
        nearest = side.right_grasp(arm, scene, target, from_there)[0]
        if nearest is None:
            return None
        same, grasp = same_grasp(arm, nearest, grasp), nearest
        if same:
            break
    else:
        return None
    if (found := ladder(grasp)) is None:
        return None
    hands, extent, away = found
    return grasp, dict(lean_deg=round(math.degrees(lean), 1), turned_deg=round(math.degrees(turn), 1), across_mm=round(extent * 1e3, 1), camera_mm=round(away * 1e3, 1)), hands


def same_grasp(arm, one, other):
    here, there = (arm.site(np.r_[grasp['at'], 0.]) for grasp in (one, other))
    return np.linalg.norm(here[:3] - there[:3]) <= SAME_GRASP[0] and math.degrees(grasping.turn_between(here[3:], there[3:])) <= SAME_GRASP[1]


def switches(arm, joints, fits):
    """Whether another grasp is about as near as the nearest one but asks for another motion: the wrist to turn otherwise, or the hand to go another way. Close to such a switch like pictures would get unlike answers."""
    hand = arm.site(joints)
    costs = [float(np.linalg.norm(site - hand[:3]) + grasping.LEVER * grasping.turn_between(turn, hand[3:])) for site, turn, _ in fits]
    best = int(np.argmin(costs))
    way = fits[best][0][:2] - hand[:2]
    for cost, (site, turn, closing) in zip(costs, fits):
        if cost > costs[best] + SWITCH[0]:
            continue
        other = site[:2] - hand[:2]
        sizes = np.linalg.norm(way), np.linalg.norm(other)
        if abs(turning.signed(fits[best][2], closing)) > math.radians(SWITCH[1]) or min(sizes) > SWITCH[2] and way @ other < math.cos(math.radians(SWITCH[3])) * sizes[0] * sizes[1]:
            return True
    return False


def one_pile(job):
    global FLOW, EMPTY
    args, state = job
    name = state.split('-')[0]
    if args.until and time.time() > args.until:
        return name, 'not begun'
    FLOW, EMPTY = args.flow, args.empty
    began, path, rng, rows, clock = time.process_time(), args.out / 'states' / f'{state}-{args.seed}.json', np.random.default_rng([args.seed, zlib.crc32(state.encode())]), [], Counter()

    def spent(what, since):
        clock[what] += time.process_time() - since
        return time.process_time()
    try:
        arm = new_starts.begin(args.data)
        pile = load_pile(args.data / 'piles' / name)
        given, told = None, None
        if args.states:  # A pile from which pieces were laid aside, at rest, by unpile.py.
            with np.load(args.states / f'{state}.npz') as file:
                given, told = file['poses'].astype(float), json.loads(str(file['info']))
            assert told['pile_id'] == name and told['pile_sha256'] == pile.sha256
        middles = np.array([cloud.mean(0)[:2] for cloud in planner.Scene(pile.part_bytes, pile.poses, []).clouds])
        middle = int(np.linalg.norm(middles - np.median(middles, 0), axis=1).argmin())  # The piece at the middle of the pile.
        first_turn = float(np.random.default_rng(zlib.crc32(name.encode())).uniform(-math.pi, math.pi))  # The same for every place of this pile.
        for number in range(0 if given is not None else 60):  # As recordings place a pile: some piece within reach, turned until the robot's base is free.
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(args.nearest, args.farthest) if args.nearest else rng.uniform(*planner.REACH) if not args.farthest or rng.random() < .5 else rng.uniform(planner.REACH[1], args.farthest)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            whole_in_reach = args.place is not None and number < 40
            if whole_in_reach:
                placement.update(target_azimuth_rad=float(rng.uniform(-.7, .7)), target_radius_m=float(rng.uniform(.19, .27)), pile_turn_rad=float(math.remainder(first_turn + args.place * GOLDEN + rng.uniform(-.2, .2), math.tau)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [(centre, half) for centre, half, *_ in pile.static_boxes], middle if whole_in_reach else int(rng.integers(len(pile.poses))), *placement.values())
            if planner.base_is_clear(arm, scene):
                break
        else:
            if given is None:
                raise planner.NoPlan('the pile overlaps the robot base')
            placement, scene = told['placement'], planner.Scene(pile.part_bytes, given, [tuple(wall) for wall in told['static_boxes']])
        settled = np.asarray(Demonstration(arm, scene, 'grasp', 0, {}).world.poses(), float)
        scene = planner.Scene(pile.part_bytes, settled, scene.walls)
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=scene.walls, placement=dict(placement, pieces_above=None))
        limits, view = np.asarray(arm.world.arm_limits(), float), planner.WristViewAside(arm, scene)
        rulers_view = planner.WristViewAside(arm, scene, rulers.Rulers)

        def in_view(arm, scene, target, joints, poses):
            def ask(view):
                pixels = view.seen(joints, poses)[target]
                local = (scene.clouds[target] - view.data.cam_xpos[view.camera]) @ view.data.cam_xmat[view.camera].reshape(3, 3)
                ahead, half = -local[:, 2], math.tan(math.radians(view.model.cam_fovy[view.camera]) / 2)
                return json.dumps([int(pixels), float(np.mean((ahead > 0) & (np.abs(local[:, 1]) < half * ahead) & (np.abs(local[:, 0]) < half * ahead * 4 / 3)))])
            return json.loads(view.answer(ask))
        turning.in_view, turning.grasp, turning.OFF_LEAST, fitting = in_view, one_try, 5., turned_near_piece.fitting_as_asked
        since, pieces = spent('begin', began), 0
        used = {row['piece'] for folder in (*args.used, *([args.out] if told else [])) for path in (folder / 'states').glob(f'{name}-*.json') for row in json.loads(path.read_text())['rows'] if 'saved' in row}
        if told:
            used |= set(told['moved']) | set(range(len(scene.clouds))) - set(map(int, told['grasps']))
        for target in map(int, rng.permutation(len(scene.clouds))):
            if len({row['piece'] for row in rows if 'saved' in row}) == args.pieces or pieces == 4 * args.pieces:
                break
            since = time.process_time()
            if args.until and time.time() > args.until:
                break
            if args.longest and not args.longest[0] <= 1e3 * np.ptp(planner.surface_points(scene.parts[target]), axis=0).max() <= args.longest[1]:
                continue
            if target in used or not (in_reach(scene.centre(target)) or args.farthest and planner.REACH[0] <= np.hypot(*scene.centre(target)[:2]) <= args.farthest and abs(math.atan2(scene.centre(target)[1], scene.centre(target)[0])) <= planner.AZIMUTH) or planner.covered(scene, target) > args.under:
                continue
            if args.nearest and np.hypot(*scene.centre(target)[:2]) < args.nearest:
                continue
            plain = not args.sight or bool(rng.random() < args.plain)  # Whether a piece that shows no ruler will do.
            if not plain and not rulers.has_ruler(scene.parts[target]):
                continue
            obstacles = grasping.Obstacles(scene, target)
            seed, options = grasping.recorded_grasps(arm, scene, target, np.r_[scene.centre(target), arm.site(arm.home)[3:]])
            if args.sight:
                line = sight_set(arm, scene, target, obstacles, options[:args.options], seed, rng, args.turned, args.least_of_a_set, bool(args.nearest))
                grasp = None if line == 'no grasp fits' else line
            else:
                grasp = next((found for option in options[:args.options] if (found := grasping.fit(arm, obstacles, option, seed)) is not None), None)
            since = spent('grasp', since)
            if grasp is None:
                rows.append(dict(piece=target, result='no grasp fits'))
                continue
            pieces += 1
            room = float(obstacles.others.query(scene.clouds[target][scene.clouds[target][:, 2] > scene.clouds[target][:, 2].min() + .003])[0].min(initial=1.)) if len(scene.others(target)) else 1.  # To the nearest other piece, beside it rather than below.
            if not args.sight:
                line = None
            else:
                if isinstance(line, str):
                    rows.append(dict(piece=target, result=line))
                    continue
                moving = bool(rng.random() < args.coming)
                looks = json.loads(rulers_view.answer(lambda view: json.dumps([q is not None and view.look(q, scene.poses, target) for *_, q in line[2]])))
                ruler = all(rulers.is_ruler(look) for look in looks if look)
                since = spent('view', since)
                if not ruler and not plain:
                    rows.append(dict(piece=target, result='too few studs or tubes in view'))
                    continue
            for number in range(len(line[2]) if line else args.tries or args.each):
                if line:
                    done = ['saved' in row for row in rows if row['piece'] == target and 'line' in row]
                    if done and not done[0] or sum(done) + sum(q is not None for *_, q in line[2][number:]) < args.least_of_a_set:
                        break  # No set any more.
                elif sum(row['piece'] == target and 'saved' in row for row in rows) == args.each or args.until and time.time() > args.until:
                    break
                right, since = bool(rng.random() < args.right), time.process_time()
                like = str(rng.choice(args.like)) if args.like else None
                right = right and like is None
                little = bool(not right and like is None and rng.random() < args.little)
                coming = bool(little and rng.random() < args.coming)
                shut = bool(not right and not little and (args.empty or rng.random() < (SHUT if like is None else .5)))
                if line:
                    short, step, q = line[2][number]
                    line[1]['ruler'] = ruler
                    right, little, shut, coming = not short, bool(short), False, moving and short >= .015
                    found = None if q is None else (q, dict(line[1], short_mm=round(short * 1e3, 1), picture_step=step))
                else:
                    found = drawn(arm, scene, target, obstacles, grasp, right, rng, limits, shut, like, little, coming)
                way = coming_down(arm, obstacles, found[0], rng) if coming and found else None
                if coming and way is None:
                    found = None
                since = spent('draw', since)
                about = dict(piece=target, place=(f'closed {like}' if shut else f'stands {like}') if like else 'stands right' if right else 'after an empty closing' if shut else 'on the way down' if coming else 'off by little' if little else 'stands off')
                if line:
                    about.update(line=f'{state}-{args.seed}-p{target}', place=('comes down short on the line of sight' if coming else 'stands short on the line of sight') if short else 'stands right')
                if found is None:
                    rows.append(dict(about, result='no free hand'))
                    continue
                q, wanted = found
                pixels, share = in_view(arm, scene, target, q, scene.poses)
                since = spent('view', since)
                if pixels < turning.SEEN or share < turning.INSIDE:
                    rows.append(dict(about, wanted=wanted, result='piece not in view'))
                    continue
                trial = Coming(arm, scene, target, q, way) if coming else Standing(arm, scene, target, q)
                since = spent('stand', since)
                poses, start = np.asarray(trial.demo.world.poses(), float), np.asarray(trial.demo.recorder.q[-1], float)
                if np.linalg.norm(poses[:, :3] - scene.poses[:, :3], axis=1).max() > STAYS:
                    rows.append(dict(about, wanted=wanted, result='the pile moves'))
                    continue
                nearest, _ = side.right_grasp(arm, planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls), target, start)
                since = spent('nearest', since)
                if nearest is None:
                    rows.append(dict(about, wanted=wanted, result='no grasp fits from there'))
                    continue
                if line and not same_grasp(arm, nearest, line[0]):
                    rows.append(dict(about, wanted=wanted, result='another grasp is nearer'))
                    continue
                level, above = side.beside(arm, start, nearest)
                fits = fitting(arm, planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls), target, arm.site(start), start)
                turning.fitting = lambda *_: fits  # Asked again there.
                if fits and switches(arm, start, fits):
                    rows.append(dict(about, wanted=wanted, result='another grasp is as near'))
                    since = spent('nearest', since)
                    continue
                off = dict(away_mm=round(float(np.hypot(*scene.centre(target)[:2])) * 1e3), above=int(planner.covered(scene, target)), beside_mm=round(float(np.linalg.norm(level)) * 1e3, 1), high_mm=round(above * 1e3, 1), roll_deg=round(math.degrees(float(nearest['at'][4] - start[4])), 1), neighbour_mm=round(room * 1e3, 1))
                label = f'{state}-stand{args.seed}-p{target}-{number}'
                doc = dict(whole, command=dict(phrase='grasp', target_index=target, goal_xy=None))
                mark = dict(id=label, place=about['place'], way='stand', wanted=wanted, off=off, source=f'{name}/none', piece=target, own=None, **(dict(line=about['line']) if line else {}))
                row = turning.answer(args, arm, trial, types.SimpleNamespace(doc=doc), dict(recording=f'{name}/none', late=None, what='W', turned=None, side=mark, more=dict(made=about['place'], same_state=dict(id=label), **(dict(peeled=dict(round=told['round'], moved=told['moved'], place=told['place'])) if told and told['moved'] else {}), flow=FLOW, right_grasps=[[*np.round(np.r_[site, turn], 5).tolist(), round(math.degrees(way), 1)] for site, turn, way in fits]), target=target, weights=elsewhere.MADE_BY), label,
                                     dict(about, wanted=wanted, off=off))
                since = spent('answer', since)
                rows.append(row)
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    seconds = time.process_time() - began
    path.write_text(json.dumps(dict(pile=name, state=state, rows=rows, seconds=round(seconds, 1), clock={key: round(value, 1) for key, value in clock.items()}), default=float, indent=1))
    return state, sum('saved' in row for row in rows), 'of', len(rows), dict(Counter(row['result'][:46] for row in rows)), {key: round(value) for key, value in clock.items()}, round(seconds)


def mine(pile):
    """Whether lessons may use this pile of work/far; the other half of that list is for the loop's tasks."""
    return int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 2 == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--piles', type=int, default=10 ** 6)
    parser.add_argument('--pieces', type=int, default=10)
    parser.add_argument('--each', type=int, default=4)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--flow', choices=flowing.KINDS, default=FLOW)
    parser.add_argument('--panel', type=Path, help='only the piles named in this file, for measuring; never for training. All must be ask-only or guard piles')
    parser.add_argument('--first', type=Path, help='piles that come before all others')
    parser.add_argument('--fewest', type=int, default=2, help='pieces a pile must have')
    parser.add_argument('--right', type=float, default=RIGHT, help='share of the hands that stand right and only have to close')
    parser.add_argument('--little', type=float, default=0., help='share of the hands that do not stand right which are near misses: a little too high, beside or turned, jaws open')
    parser.add_argument('--coming', type=float, default=0., help='share of the near misses whose hand is still coming down, as in the plays')
    parser.add_argument('--like', nargs='*', choices=LIKE, default=[], help='hands as in these failures of Matt\'s plays, half of them with shut jaws, instead of the usual draw')
    parser.add_argument('--sight', action='store_true', help='sets on one line of sight instead: hands that see the piece at the same place of the picture, the grasp 69 to 130 mm from the camera, most beyond 90 mm, and one that stands right; --coming is then the share of sets whose farther hands still come down')
    parser.add_argument('--plain', type=float, default=1., help='with --sight: share of the pieces without two clear studs or tubes at every distance that are taken all the same')
    parser.add_argument('--turned', type=float, default=0., help='with --sight: share of the sets whose short hands are turned 10 to 40 degrees off the grasp, all alike')
    parser.add_argument('--least-of-a-set', type=int, default=4, help='answers below which a set is given up')
    parser.add_argument('--longest', type=float, nargs=2, help='only pieces whose longest side is between these, in mm')
    parser.add_argument('--farthest', type=float, help='metres from the robot up to which pieces are told, instead of the .26 of recordings; every second pile then lies farther out as a whole')
    parser.add_argument('--nearest', type=float, help='with --farthest: metres from the robot from which pieces are told; every pile then has a piece at that distance')
    parser.add_argument('--under', type=int, default=0, help='pieces with so many others partly above them are tried too')
    parser.add_argument('--place', type=int, help='number of the robot\'s place round each pile: its middle 19 to 27 cm away, turned by 137.5 degrees from one to the next; with --used every place only takes the pieces that are still without an answer')
    parser.add_argument('--options', type=int, default=OPTIONS, help='grasps looked at for a piece')
    parser.add_argument('--tries', type=int, help='hands drawn for a piece until --each of them have an answer; without it --each are drawn, whatever becomes of them')
    parser.add_argument('--used', type=Path, nargs='*', default=[], help='folders of earlier runs: pieces of a pile that have an answer there are passed over')
    parser.add_argument('--until', type=float, help='seconds since 1970 after which no other hand is begun; piles then under way are written as far as they are')
    parser.add_argument('--states', type=Path, help='folder with states of unpile.py, used instead of the piles as they were poured; pieces laid aside are not told')
    parser.add_argument('--empty', action='store_true', help='all hands that are neither right nor near misses have shut jaws and stand turned and beside at once, as after closing on nothing')
    parser.add_argument('--half', action='store_true', help='with --states: only the piles that are not for the loop\'s tasks')
    parser.add_argument('--not-again', type=Path, nargs='*', default=[], help='folders of earlier runs, whose piles are left out')
    args = parser.parse_args()
    assert not args.panel or 'EVALUATION-ONLY' in str(args.out), 'a panel needs EVALUATION-ONLY in its folder name'
    vars(args).update(near=True, three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=bool(args.panel), corrections=args.out / 'all')
    for name in ('states', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    everything, first = {path.name for path in (args.data / 'piles').glob('pile_*')}, set(args.first.read_text().split()) if args.first else set()
    asked = {name for name in everything if int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0}  # Only ever asked about.
    banned = names | asked | evaluation_piles(args.data) | guard_piles(args.data) | set().union(*(path.read_text().split() for path in args.not_piles))
    if args.panel:
        only = set(args.panel.read_text().split())
        assert only <= asked | guard_piles(args.data), 'a panel pile that training may use'
        banned = everything - only | names
    banned |= {path.name.split('-')[0] for folder in args.not_again for path in (folder / 'states').glob('*.json')}
    sizes = {'small': [], 'middle': [], 'large': []}
    for path in sorted((args.data / 'piles').glob('pile_*/pile.json')):
        if path.parent.name not in banned:
            doc = json.loads(path.read_text())
            count = len(doc['plan'])
            if args.fewest <= count <= 170 and planner_sha(path) not in hashes:
                sizes['small' if count < 40 else 'middle' if count < 80 else 'large'].append(path.parent.name)
    order = np.random.default_rng(args.seed)
    lots = {key: iter(sorted((some[i] for i in order.permutation(len(some))), key=lambda name: name not in first)) for key, some in sizes.items()}
    mixed = []
    while len(mixed) < min(args.piles, sum(map(len, sizes.values()))):  # Mostly crowded ones, as long as there are any.
        mixed += [name for key in ('large', 'middle', 'large', 'small') if (name := next(lots[key], None))]
    mixed = mixed[:args.piles]
    if args.states:
        mixed = [path.stem for path in sorted(args.states.glob('pile_*.npz')) if path.name.split('-')[0] in set(sum(sizes.values(), [])) and (not args.half or mine(path.name.split('-')[0]))][:args.piles]
    todo = [name for name in mixed if not (args.out / 'states' / f'{name}-{args.seed}.json').exists()]
    print({key: len(value) for key, value in sizes.items()}, 'piles;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_pile, [(args, name) for name in todo], chunksize=1):
            print(*row, flush=True)


def planner_sha(path):
    from so101.pile_state import load_pile
    return load_pile(path).sha256


if __name__ == '__main__':
    main()
