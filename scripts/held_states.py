"""Many states with a piece in the hand on its way to its goal, a little or clearly off, each with the planner's answer: carry on, set down, open, leave.

usage: held_states.py DATA OUT --not-piles FILE [FILE ...] [--piles N] [--pieces 4] [--each 6] [--processes 8] [--seed 1]     goes on where it stopped; OUT/states/PILE-SEED.json, OUT/trajectories

A pile is placed as for a recording, with its walls, but anew, and settles once. A piece is gripped and lifted once, as recordings choose the grasp; every state goes on from that moment, so its grip is a real one.
From there the hand carries the piece quickly to a place drawn around a goal of its own, turned by up to 40 degrees, and stands there for a moment or is still under way. Kinds, by what was drawn:
``over``   up to 8 mm beside the goal, 2 to 50 mm up: only has to go down        ``near``  8 to 40 mm beside, 2 to 50 mm up
``low``    40 to 130 mm beside and only 2 to 15 mm over the table, lower than recordings carry      ``far``   40 to 130 mm beside, at the usual height
``correction.held``: the kind, what was drawn, what the piece is off, and whether another piece stands in the straight way at that height. One try each; what fails is left out.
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
from continue_commands import FARTHEST_ORDER, MOST_SPREADS, at_frames, keep, spreads
from planner_takeover import Moment
from so101 import arm_planner as planner
from so101 import command_continuation as continuation
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.arm_planner import CLOSED, TABLE_Z, rotation
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.other_targets import in_reach
from so101.pile_state import load_pile
from so101.policy_trial import PolicyTrial

KINDS = dict(over=.2, near=.4, low=.2, far=.2)  # Shares of the states asked for.
DOWN = dict(down=.75, off=.25)  # With --down.
BESIDE = dict(over=(0., .008), near=(.008, .040), low=(.040, .130), far=(.040, .130), down=(0., .0075), off=(.010, .022), short=(.010, .020), almost=(.005, .010), there=(0., .005), aside=(.008, .020))
FAR, SHORTER = (.27, .33), math.radians(60)  # With --aim: metres from the robot of far goals; by how much the side on which a piece is short of a far one differs from straight inward.
HEIGHT = dict(over=(.002, .050), near=(.002, .050), low=(.002, .015), far=(.030, .050), down=(0., 0.), off=(0., 0.), short=(0., .008), almost=(.006, .010), there=(0., 0.), aside=(0., .030))
STANDS = dict(down=3., off=3., short=1., almost=1., there=1., aside=.5)  # Seconds, at most, that the hand stands there, its jaws shut.
PAIR, OPENING, OPENED = .8, .4, (math.radians(2), math.radians(6))  # With --short: share of ``short`` rather than ``almost``; share of pairs whose jaws had begun to open, and by how much.
TURN, MOVING, CARRIES = math.radians(40), .3, .16  # The most that the hand is turned more; share decided while the hand is still moving; metres a second on the way there, which nobody learns.
DRAWS, OPTIONS, GRIPPED, STAYS, TRY_S = 25, 80, .010, .002, 60.


class Held(PolicyTrial):
    """An episode in which the arm begins above the piece and grips and lifts it at once."""

    def __init__(self, arm, scene, target, grasp, saved=True):
        self.own_build, self.command, self.goal = True, 'place', scene.centre(target)[:2].tolist()
        above = grasping.move_hand(arm, np.r_[grasp['at'], grasp['opened']], (0., 0., .02))
        if above is None:
            raise demo_recorder.Failed('no way down to the piece')
        posed, robot = copy.copy(arm), copy.copy(arm.robot)
        robot.doc = dict(arm.robot.doc, description=arm.robot.doc['description'] | dict(q=[float(value) for value in np.r_[above[:5], grasp['opened']]]))
        posed.robot = robot
        self.start(Demonstration(posed, scene, 'place', target, dict(grasp, goal=np.asarray(self.goal)), saved=saved), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm = arm
        demo, recorder = self.demo, self.demo.recorder
        demo.phase('descend').move([np.r_[grasp['at'], grasp['opened']]], .8)
        recorder.settle_at(grasp['at'], .2)
        lead, near = recorder.request[:5] - grasp['at'], min(grasp['opened'], grasp['meets'] + .05)
        demo.phase('close').move([np.r_[grasp['at'] + lead, near], np.r_[grasp['grip'] + lead, grasp['meets']], np.r_[grasp['grip'] + lead, CLOSED]], .8)
        recorder.hold(.15)
        demo.phase('lift').move([np.r_[grasp['lift'], CLOSED]], 1.)
        recorder.hold(.1)

    def holds(self):
        """Whether the piece is up and both jaws press on it."""
        return self.demo.pose[2] - self.demo.start[2] > .01 and grasping.both_jaws_press(self.demo.recorder)


def held_at(arm, demo, q):
    """The held piece's points with the arm at ``q``."""
    now, there = arm.site(demo.world.joints()), arm.site(q)
    return (demo.points() - now[:3]) @ rotation(now[3:]) @ rotation(there[3:]).T + there[:3]


def drawn(arm, trial, goal, grasp, kind, rng):
    """``(way, what was drawn)`` to a place around ``goal`` as joints, free of other pieces, or None."""
    demo = trial.demo
    others = cKDTree(demo.scene.others(demo.target))
    far = np.linalg.norm(goal) >= FAR[0]
    for _ in range(DRAWS):
        way, size, height, turn = rng.uniform(-math.pi, math.pi), rng.uniform(*BESIDE[kind]), rng.uniform(*HEIGHT[kind]), rng.uniform(-TURN, TURN)
        if far and kind == 'aside':  # A policy stops short of far goals: nearer to the robot, by and large.
            way = math.atan2(goal[1], goal[0]) + math.pi + rng.uniform(-SHORTER, SHORTER)
        spot = np.asarray(goal) + size * np.array([math.cos(way), math.sin(way)])
        if not .13 <= np.linalg.norm(spot) <= (FAR[1] + .01 if arm.slanted else .30) or abs(math.atan2(spot[1], spot[0])) > math.pi / 2:
            continue
        path = next((path for slanted in ((False, True) if arm.slanted else (False,)) if (path := planner.carry_path(
            arm, arm.site(demo.world.joints()), grasp['heading'], grasp['pitch'], demo.pose, demo.cloud, spot, demo.recorder.request, slanted=slanted)) is not None), None)
        if path is None:
            continue
        across, down, _ = path
        across, down = np.asarray(across, float).copy(), np.asarray(down, float).copy()
        across[:, 4] += turn * np.linspace(0, 1, len(across)) ** 2
        if len(down):
            down[:, 4] += turn
        whole = np.vstack([across, *down[:max(0, len(down) - round(height / .002))][None]])
        limits = trial.limits
        if (whole[:, :5] < limits[:5, 0] + .02).any() or (whole[:, :5] > limits[:5, 1] - .02).any():
            continue
        shown = whole[np.unique(np.linspace(0, len(whole) - 1, 14).astype(int))]
        if any(arm.hits(q, others) or others.query(held_at(arm, demo, q))[0].min() < .003 for q in shown[1:]) or not arm.passes_itself([*shown]) or not arm.camera_clear([*shown], others):
            continue
        return whole, dict(beside_mm=round(size * 1e3, 1), high_mm=round(height * 1e3, 1), turn_deg=round(math.degrees(turn), 1))
    return None


def in_the_way(demo, goal):
    """Whether another piece stands in the held piece's straight way to over its goal at the height it has."""
    points, others = demo.points(), demo.scene.others(demo.target)
    middle = planner.box_centre(points)[:2]
    low = others[others[:, 2] > points[:, 2].min() - .001]
    if not len(low):
        return False
    tree = cKDTree(low)
    return bool(any(tree.query(points[::2] + np.r_[(np.asarray(goal) - middle) * share, 0.])[0].min() < .002 for share in np.linspace(.1, 1., 10)))


def one_state(args, arm, slots, lifted, grasp, goal, kind, rng, whole, label, opens=0., pair=None):
    """Go on from ``lifted`` to a drawn place and answer there. Returns the row. ``opens``: radians by which the jaws have begun to open, still pressing."""
    row = dict(id=label, held=kind, goal=[round(float(value), 5) for value in goal])
    trial = slots[0].begin(lifted)
    demo, recorder = trial.demo, trial.demo.recorder
    found = drawn(arm, trial, goal, grasp, kind, rng)
    if found is None:
        return dict(row, result='no free place drawn')
    way, wanted = found
    before, others = demo.in_hand(), np.asarray(demo.world.poses(), float)
    length = np.linalg.norm(np.diff([arm.site(q)[:3] for q in way], axis=0), axis=1).sum()
    moving = bool(rng.random() < MOVING and length > .02) and kind not in STANDS
    seconds = max(.6, 1.5 * length / CARRIES)
    ends = len(recorder.requested) + round(seconds * rng.uniform(.75, .95) / DT) if moving else None
    recorder.phase = 'transport'
    recorder.move(list(way), seconds, stop=(lambda: len(recorder.requested) >= ends) if moving else None)
    if not moving:
        recorder.hold(rng.uniform(0., STANDS.get(kind, .4)))
    if opens:
        recorder.move([recorder.request + np.r_[np.zeros(5), opens]], .1)
    while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
        recorder.tick()
    now = np.asarray(demo.world.poses(), float)
    shifted = np.linalg.norm(now[:, :3] - others[:, :3], axis=1)
    shifted[demo.target] = 0.
    if not grasping.both_jaws_press(recorder) or np.linalg.norm(demo.in_hand() - before) > GRIPPED:
        return dict(row, wanted=wanted, result='the piece slipped on the way there')
    if shifted.max() > STAYS or any(body not in (0, demo.target + 1) for _, body, *_ in demo.world.current_arm_contacts()):
        return dict(row, wanted=wanted, result='another piece was touched on the way there')
    trial.goal = list(map(float, goal))
    trial.begin(30.)
    tick, moment = len(recorder.requested), Moment(trial)
    points = demo.points()
    off = dict(beside_mm=round(float(np.linalg.norm(planner.box_centre(points)[:2] - goal)) * 1e3, 1), high_mm=round(float(points[:, 2].min() - TABLE_Z) * 1e3, 1), way_blocked=in_the_way(demo, goal), moving=moving)
    begun = time.time()

    def begin():
        return continuation.start_command(slots[1].begin(moment), 'place', demo.target, trial.goal, True)
    report, going = None, None
    demo_recorder.ATTEMPT_LIMIT = TRY_S * args.patience
    try:
        for report, going in continuation.places(begin, pressed=True, lifted=True):
            if report['success'] or time.time() - begun > TRY_S * args.patience:
                break
    except demo_recorder.Failed as error:
        report = dict(success=False, kind=None, why=str(error))
    demo_recorder.ATTEMPT_LIMIT = 3600.
    row.update(wanted=wanted, off=off, seconds=round(time.time() - begun, 1))
    if report is None or not report['success']:
        return dict(row, result='not answered: ' + str((report or {}).get('why'))[:80])
    took = going.recorder
    applied, joints = np.asarray(took.applied[tick - 1]), np.asarray(took.q[tick])
    centre = demo.scene.centre(demo.target)
    told = dict(variant=0, command='place', target=int(demo.target), goal=trial.goal, reach_m=float(np.hypot(*centre[:2])), azimuth_rad=math.atan2(centre[1], centre[0]), tries=[report], kind=report['kind'], stuck=False,
                order_ahead=float((np.abs(np.degrees(applied - joints)[:5]) / FARTHEST_ORDER).max()), spreads=spreads(at_frames(took.requested, tick, 50), applied), moment='late', stage='holding', differs='own', target_pixels=None)
    if told['order_ahead'] > 1:
        return dict(row, result='the order was too far ahead of the hand')
    if kind in ('short', 'almost', 'there', 'aside') and told['spreads'] > MOST_SPREADS:
        return dict(row, result='the answer changes too abruptly')
    if kind in ('short', 'almost', 'aside') and report['kind'] == 'let go' or kind == 'there' and report['kind'] != 'let go':
        return dict(row, result=f"{kind}, but the answer is to {report['kind']}")
    made = dict(over='over its goal', near='near its goal', low='carried too low', far='on its way', down='set down at its goal, jaws shut', off='set down beside its goal, jaws shut', short='short of its goal, moves on, then opens', almost='short of its goal, moves on, then opens', there='at its goal, opens', aside='low beside its goal, moves over it, then opens')[kind]
    state = dict(id=label, tick=tick, policy_from_tick=tick, recording=f"{whole['pile_id']}/none", late=None, weights=dict(name='planner start'), shift_mm=0., own=('place', int(demo.target), trial.goal), made=f'held: {made}')
    saved = keep(args, types.SimpleNamespace(doc=whole), going, told, state)
    file = Path(saved) / 'trajectory.json'
    doc = json.loads(file.read_text())
    doc['correction']['held'] = dict(kind=kind, wanted=wanted, off=off, steered=bool(going.steered), opens_deg=round(math.degrees(opens), 1), pair=pair)
    file.write_text(json.dumps(doc))
    return dict(row, result='saved', saved=saved, kind=report['kind'], steered=going.steered, error_mm=round(float(report['goal_error_mm']), 2), seconds_long=round((len(took.requested) - tick) * DT, 2))


def yield_to_plays():
    """Wait while the file named by SO101_YIELD_TO is there and was touched within a minute: more urgent work runs."""
    path = os.environ.get('SO101_YIELD_TO')
    while path:
        try:
            if time.time() - os.stat(path).st_mtime > 60:
                return
        except FileNotFoundError:
            return
        time.sleep(3)


def one_pile(job):
    yield_to_plays()
    args, name = job
    began, path, rng, rows, clock = time.process_time(), args.out / 'states' / f'{name}-{args.seed}.json', np.random.default_rng([args.seed, 7, zlib.crc32(name.encode())]), [], Counter()

    def spent(what, since):
        clock[what] += time.process_time() - since
        return time.process_time()
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = 3600.
        demo_recorder.engine(wheels=args.data / 'engine')
        arm, pile = planner.Arm(str(args.data / 'robot' / ROBOT)), load_pile(args.data / 'piles' / name)
        arm.slanted = args.aim
        arm.near_twins = arm.faces = False  # As in ``continue_commands.py``.
        arm.shut_again_s = .2
        for _ in range(60):  # As recordings place a pile: some piece within reach, turned until the robot's base is free.
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [], int(rng.integers(len(pile.poses))), *placement.values())  # An open table, as on the play page.
            if planner.base_is_clear(arm, scene):
                break
        else:
            raise planner.NoPlan('the pile overlaps the robot base')
        settled = np.asarray(Demonstration(arm, scene, 'grasp', 0, {}).world.poses(), float)
        scene = planner.Scene(pile.part_bytes, settled, scene.walls)
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=scene.walls, placement=dict(placement, pieces_above=None))
        slots, pieces, since = (Slot(), Slot()), 0, spent('begin', began)
        for target in map(int, rng.permutation(len(scene.clouds))):
            if pieces == args.pieces:
                break
            since = time.process_time()
            if not in_reach(scene.centre(target)) or planner.covered(scene, target):
                continue
            obstacles = grasping.Obstacles(scene, target)
            seed, options = grasping.recorded_grasps(arm, scene, target, np.r_[scene.centre(target), arm.site(arm.home)[3:]])
            far = args.aim and rng.random() < args.far
            if far:  # Only a hand that leans outward puts anything down far out.
                options = sorted(options, key=lambda option: option[-1] > -.24)
            grasp = next((found for option in options[:OPTIONS] if (found := grasping.fit(arm, obstacles, option, seed)) is not None), None)
            goals = continuation.places_free(scene, target, 'place', rng, args.each, **(dict(away=FAR if grasp['pitch'] <= -.24 else (FAR[0], .29)) if far else {})) if grasp is not None else []
            since = spent('grasp', since)
            if not goals:
                rows.append(dict(piece=target, result='no grasp fits' if grasp is None else 'no goal is free'))
                continue
            try:
                trial = Held(arm, scene, target, grasp)
                good = trial.holds()
            except demo_recorder.Failed:
                good = False
            since = spent('lift', since)
            if not good:
                rows.append(dict(piece=target, result='the lift failed'))
                continue
            others = np.linalg.norm(np.asarray(trial.demo.world.poses(), float)[:, :3] - scene.poses[:, :3], axis=1)
            others[target] = 0.
            pieces += 1
            trial.demo.scene = planner.Scene(scene.parts, np.asarray(trial.demo.world.poses(), float), scene.walls)
            trial.begin(30.)
            lifted = Moment(trial)
            for number in range(args.each if args.short or args.aim else 0):  # Pairs: the same piece in the same grip and with the same goal, short of it and at it.
                goal, pair = goals[number % len(goals)], f'{name}-short{args.seed}-p{target}-{number}'
                opens = float(rng.uniform(*OPENED)) if rng.random() < OPENING else 0.
                for kind in ('aside' if args.aim else 'short' if rng.random() < PAIR else 'almost', 'there'):
                    rows.append(dict(one_state(args, arm, slots, lifted, grasp, goal, kind, rng, whole, f'{pair}-{kind}', opens, pair), piece=target, pair=pair, opens_deg=round(math.degrees(opens), 1)))
            for number in range(0 if args.short or args.aim else args.each):
                shares = DOWN if args.down else KINDS
                goal, kind = goals[number % len(goals)], str(rng.choice(list(shares), p=list(shares.values())))
                since = time.process_time()
                rows.append(dict(one_state(args, arm, slots, lifted, grasp, goal, kind, rng, whole, f'{name}-held{args.seed}-p{target}-{number}'), piece=target, moved_by_lift_mm=round(float(others.max()) * 1e3, 1)))
                since = spent('states', since)
    except Exception as error:  # noqa: BLE001 - one pile must not stop the others; the file tells it.
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    seconds = time.process_time() - began
    path.write_text(json.dumps(dict(pile=name, pieces_in_pile=len(rows) and len(load_pile(args.data / 'piles' / name).poses), rows=rows, seconds=round(seconds, 1), clock={key: round(value, 1) for key, value in clock.items()}), default=float, indent=1))
    return name, sum('saved' in row for row in rows), 'of', len(rows), dict(Counter(row['result'][:60] for row in rows)), {key: round(value) for key, value in clock.items()}, round(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True, help='files that name piles never to be used, in any form')
    parser.add_argument('--piles', type=int, default=10 ** 6)
    parser.add_argument('--pieces', type=int, default=4)
    parser.add_argument('--each', type=int, default=6)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--patience', type=float, default=3.)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--down', action='store_true', help='only pieces that stand on the table already, still in the shut jaws: up to 7.5 mm beside the goal, where all that is missing is to open and leave, or 10 to 22 mm')
    parser.add_argument('--aim', action='store_true', help='pairs: a piece held up to 30 mm high 8 to 20 mm beside its goal, and the same one at it; the hand may put it down leaning')
    parser.add_argument('--far', type=float, default=.55, help='with --aim: share of pieces with goals at 27 to 33 cm from the robot')
    parser.add_argument('--short', action='store_true', help='pairs: a piece held low 5 to 20 mm short of its goal, and the same one at it; --each counts pairs')
    args = parser.parse_args()
    args.validation = False
    for name in ('states', 'trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    banned = set(names).union(*(planner_names(path) for path in args.not_piles))
    sizes = dict(small=[], middle=[], large=[])
    for path in sorted((args.data / 'piles').glob('pile_*/pile.json')):
        name = path.parent.name
        if name not in banned and int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5:  # The others are only ever asked about.
            count = len(json.loads(path.read_text())['plan'])
            if 1 < count <= 170 and load_pile(path.parent).sha256 not in hashes:
                sizes['small' if count < 40 else 'middle' if count < 80 else 'large'].append(name)
    order = np.random.default_rng(args.seed)
    lots, mixed = {key: iter([some[i] for i in order.permutation(len(some))]) for key, some in sizes.items()}, []
    while len(mixed) < min(args.piles, sum(map(len, sizes.values()))):
        mixed += [name for key in ('large', 'middle', 'small', 'middle') if (name := next(lots[key], None))]
    todo = [name for name in mixed[:args.piles] if not (args.out / 'states' / f'{name}-{args.seed}.json').exists()]
    print({key: len(value) for key, value in sizes.items()}, 'piles;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_pile, [(args, name) for name in todo], chunksize=1):
            print(time.strftime('%H:%M:%S'), *row, flush=True)


def planner_names(path):
    """Every pile that a file names."""
    import re
    return set(re.findall(r'pile_\d+', path.read_text()))


if __name__ == '__main__':
    main()
