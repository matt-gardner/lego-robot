"""Whole grasps with the robot somewhere else and the arm where a command left it: the piece 13 to 32 cm away, no walls, any free start pose.

usage: elsewhere.py DATA OUT --ends ENDS.json --not-piles FILE [FILE ...] [--processes 8] [--seed 1] [--count N]     goes on where it stopped

Matt's tries on the play page (31 Dec) failed where nothing had been taught: 98% of 400 grasps and places had the piece 15 to 26 cm from the base, and every recording begins with all joints at 0.
Here the pile is turned and shifted under the robot, which is the same as moving the robot, and its walls are gone. ENDS is from command_ends.py. The start is made as the play page makes it: the arm stands there, half a second passes in
which the jaws open, then the command counts. The hand looks first and turns once the camera has the piece; it rises before that where it stands between pieces. Limits as in hemmed_ladder.json, the usual ones first; answers that need
looser ones are held to the limits of hemmed_make.py on how the other pieces move, and all are held two seconds longer. Every second pile has 40 pieces or more. The distance is drawn first and kept until a piece is found that can be
grasped there, so that far ones are not lost. OUT/states/NUMBER.json tells everything, OUT/all/trajectories has the recordings: ``correction.made`` is "elsewhere, after a place" and so on.
"""
import argparse
import copy
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import signal
import time
import traceback
import types

import turn_data  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

import flowing
from guard import guard_piles
from hemmed_in import loosened
from hemmed_make import FAR, MANY, LadderLook
from hemmed_try import LADDER, MOVED, TRY_S, held_longer, shifts
import look_first_replan as looking
import new_starts
from other_targets import evaluation_piles, reserved_piles
from planner_takeover import Moment, at_frames, keep_correction
from so101 import arm_planner as planner
from so101 import command_continuation, demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.pile_state import load_pile
from so101.policy_trial import SETTLE_S, PolicyTrial

RADII = ((.05, .13, .15), (.45, .15, .24), (.5, .24, .32))  # Share, metres from the base: Matt puts pieces far away most often.
MADE_BY = dict(name='planner start')  # No policy brought the arm to its start; the training build wants a name here.
STARTS = {'after a grasp': .25, 'after a place': .2, 'after a push': .15, 'after a view': .15, 'anywhere free': .25}
RISES, HIGH = (.03, .06, .10, .15), (.03, .25)  # Metres straight up before looking, the least that will do; and of a free start over what lies below.
PLACES, POSES, TRIES, STAYS, FIT_S = 30, 60, 4, .003, 30.  # Places of the pile and poses of the arm tried; tries in physics; metres that a piece may move while the scene settles; processor's seconds to look for a grasp that fits.
LOOKS_FROM = .045, .055, .065, .075, .085
MORE_ROLL, SEARCH_S, WHOLE_S = math.radians(5), 150., 250.  # Processor's seconds after which no further place is begun, and after which a number is given up: 84 large piles that worked took 127 s at the median, 81% of them under 250.
FEWEST_BIG = 40
FROM_REST = 'from rest'  # With --states: every second start stands as recordings begin.


def posed(arm, q):
    """``arm``, but worlds built with it start at joints ``q``. As on the play page."""
    other, robot = copy.copy(arm), copy.copy(arm.robot)
    robot.doc = dict(arm.robot.doc, description=arm.robot.doc['description'] | dict(q=[float(value) for value in q]))
    other.robot = robot
    return other


class FreeTrial(PolicyTrial):
    """An episode that begins where the arm stands, with no recording before it."""

    def __init__(self, arm, scene, target, q, command='grasp', goal=None):
        self.own_build, self.command, self.goal = True, command, goal
        self.start(Demonstration(posed(arm, q), scene, command, target, {} if goal is None else dict(goal=np.asarray(goal, float))), np.asarray(arm.world.arm_limits(), float))
        self.demo.arm = arm
        recorder = self.demo.recorder
        recorder.request[5] = arm.opened
        for _ in range(round(SETTLE_S / DT)):
            self._tick(recorder.request)
        while len(recorder.requested) != round(recorder.observations[-1][0] / DT):
            self._tick(recorder.request)
        self.begin(30.)


class SmallerTurn:
    """Leaves out a grasp to which the wrist would roll farther than to the same one with the jaws the other way round, if that lies within its limits. ``recorded_grasps`` compares the turns of the hand in space, which says little about
    a wrist that is far from its middle already."""

    def fit(self, obstacles, option, joints, as_recorded=False):
        grasp = super().fit(obstacles, option, joints, as_recorded)
        if grasp is None:
            return None
        now, roll, (low, high) = self.recorder.request[4], grasp['at'][4], self.trial.limits[4]
        others = [other for other in (roll - math.pi, roll + math.pi) if low <= other <= high]
        return None if any(abs(other - now) < abs(roll - now) - MORE_ROLL for other in others) else grasp


class GraspFit(SmallerTurn, grasping.Continuation):
    pass


class PlaceFit(SmallerTurn, command_continuation.Place):
    pass


class Elsewhere(SmallerTurn, flowing.Flow, LadderLook):
    """Rises first where the hand stands too low to look; needs no look where the camera has the piece already. Closes and lifts without waiting."""

    after_s = 0.

    def way_to_look(self, obstacles):
        """``(metres straight up, joints there, height of the look)`` from where the first look is free: as high as the hand is already, within ``LOOKS_FROM``, and higher only where that way is blocked. Raises ``NoPlan``."""
        why, arm, joints = None, self.arm, self.recorder.request.copy()
        lowest = float(np.clip(arm.site(joints)[2] - planner.TABLE_Z, LOOKS_FROM[0], LOOKS_FROM[-1]))
        for rise in (0., *RISES):
            up = joints if not rise else (None if (found := grasping.move_hand(arm, joints, (0., 0., rise))) is None else np.r_[found, joints[5]])
            if up is None:
                continue
            for height in (lowest, *(height for height in LOOKS_FROM if height > lowest)):
                first = looking.look_way(arm, up, np.zeros(6), self.told, height, self.trial.limits)
                if first is None or not self.free(obstacles, first) or rise and not self.free(obstacles, np.linspace(joints, up, 8), True):
                    why = planner.NoPlan('look 1: way not free')
                    continue
                return rise, up, height
        raise why or planner.NoPlan('look 1: out of reach')

    def look_until_seen(self, obstacles):
        if looking.enough(at := self.now()):
            self.story.update(seen_tick=len(self.recorder.requested), seen_frame=len(self.recorder.observations) - 1, look_height_mm=None, seen=at, number=0)
            return
        joints = self.recorder.request.copy()
        rise, up, looking.HIGH = self.way_to_look(obstacles)  # The height from which ``look_until_seen`` looks first.
        if rise:
            self.story['rises_mm'] = rise * 1e3
            for order in grasping.smooth_way([joints, up], np.zeros(6), [max(.4, 1.5 * math.sqrt(rise / .05) / 2)]):
                self.recorder.request, frames = np.clip(order, self.trial.limits[:, 0], self.trial.limits[:, 1]), len(self.recorder.observations)
                self.recorder.tick()
                if len(self.recorder.observations) > frames and looking.enough(at := self.now()):
                    self.story.update(seen_tick=len(self.recorder.requested), seen_frame=len(self.recorder.observations) - 1, look_height_mm=None, seen=at, number=0)
                    return
        super().look_until_seen(obstacles)


class ElsewherePlace(Elsewhere, command_continuation.Place):
    """The same, and then on to the goal: only grasps with which it can be reached, and put down with a slanted hand where an upright one does not get to."""


FAR_RADII = ((.04, .13, .15), (.26, .15, .24), (.25, .24, .30), (.45, .30, .36))  # With --far: doors 345 mm away on the play page were missed by 5 to 6 cm (Matt's plays of 31 Dec).
THIN, STANDS, THIN_SHARE = .010, .022, .3  # Metres: a panel, door or window no thicker than this that stands at least so high; share of the tries that take one, if the pile has any.


def thin_standing(scene):
    """Pieces that stand upright on a narrow edge."""
    found = []
    for i, cloud in enumerate(scene.clouds):
        if np.ptp(cloud[:, 2]) >= STANDS:
            level = cloud[:, :2] - cloud[:, :2].mean(0)
            if np.ptp(level @ np.linalg.eigh(np.cov(level.T))[1][:, 0]) <= THIN:
                found.append(i)
    return found


def drawn_radius(rng, far=False):
    radii = FAR_RADII if far else RADII
    return float(rng.uniform(*radii[int(rng.choice(len(radii), p=[share for share, *_ in radii]))][1:]))


def under_foot(points):
    x, y = points[:, 0], points[:, 1]
    return bool(((np.hypot(x, y) < .085) | ((x < 0) & (x > -.12) & (np.abs(y) < .07))).any())  # As arm_planner.base_is_clear.


def start_pose(arm, scene, kind, ends, target, rng):
    """Free joints of this kind of start, or None."""
    points = np.vstack(scene.clouds)
    tree, limits = cKDTree(points), np.asarray(arm.world.arm_limits(), float)
    rows = ends.get(kind.split()[-1])
    for _ in range(POSES):
        if rows:
            q = np.array(rows[int(rng.integers(len(rows)))], float)
        else:
            spot = scene.centre(int(rng.integers(len(scene.clouds))))[:2] + rng.normal(0., .04, 2)
            if not .10 < np.linalg.norm(spot) < .36:
                continue
            below = points[np.linalg.norm(points[:, :2] - spot, axis=1) < .04, 2]
            height = max(below.max() if len(below) else planner.TABLE_Z, planner.TABLE_Z) + rng.uniform(*HIGH)
            found = arm.ik([*spot, height], rng.uniform(-math.pi, math.pi), np.r_[math.atan2(spot[1], spot[0]), arm.home[1:]], rng.uniform(-.7, .35))
            if found is None:
                continue
            q = np.r_[found, rng.uniform(planner.CLOSED, 1.)]
        q = np.clip(q, limits[:, 0], limits[:, 1])
        wide = np.r_[q[:5], arm.opened]  # The jaws open in the half second before the command.
        if not any(arm.hits(pose, tree) for pose in (q, wide)) and not arm.jams(q) and arm.site(q)[2] > planner.TABLE_Z + .004:
            return q
    return None


def fits(look):
    """The first step of the ladder with a grasp and a way to it in the recordings' manner, or None. Geometry only, to spare hopeless tries."""
    began = time.process_time()
    for level in LADDER:
        with loosened(look, **{key: tuple(value) if isinstance(value, list) else value for key, value in level.items()}):
            obstacles = grasping.Obstacles(look.demo.scene, look.demo.target)
            seed, options = grasping.recorded_grasps(look.arm, look.demo.scene, look.demo.target, look.toward)
            for option in options:
                if look.fit(obstacles, option, seed, as_recorded=True):
                    return level
                if time.process_time() - began > FIT_S:
                    return None
    return None


class TakesTooLong(Exception):
    pass


def too_long(*_):
    raise TakesTooLong('takes too long')


def study(job):
    signal.signal(signal.SIGPROF, too_long)
    signal.setitimer(signal.ITIMER_PROF, WHOLE_S)
    try:
        return one_number(job)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)


def one_number(job):
    args, number = job
    began, path, rng = time.process_time(), args.out / 'states' / f'{number:05d}.json', np.random.default_rng([args.seed, number])
    big = bool(number % 2) if number < args.more_big_from else bool(number % 4)  # From there on three of four, as they work out less often.
    row = dict(number=number, tries=[], refused=[])
    try:
        arm = new_starts.begin(args.data)
        names = args.big if big else args.small
        name = names[(number if big and number >= args.more_big_from else number // 2) % len(names)]  # No pile twice.
        given = None
        if args.states:  # A scene at rest, as unpile.py and lay_beside.py write them, and its told piece.
            with np.load(args.states[number]) as file:
                given, known = file['poses'].astype(float), json.loads(str(file['info']))
            name = known['pile_id']
        pile, kind = load_pile(args.data / 'piles' / name), str(rng.choice(list(STARTS), p=list(STARTS.values())))
        if given is not None:
            assert known['pile_sha256'] == pile.sha256
            kind = FROM_REST if number % 2 else kind
        radius = drawn_radius(rng, args.far)
        if args.command == 'place':
            arm.slanted = True
            row['goal_radius_m'] = goal_radius = drawn_radius(rng, args.far)
        thin = args.far and (args.only or rng.random() < THIN_SHARE)
        row.update(pile=name, pieces=len(pile.poses), start=kind, radius_m=radius)
        for _ in range(PLACES):
            if time.process_time() - began > SEARCH_S:
                break
            resting = planner.Scene(pile.part_bytes, pile.poses if given is None else given, [])
            targets = [i for i in planner.target_order(resting.clouds, 'grasp', rng) if not planner.covered(resting, i)]
            if not targets:
                break
            if thin and (upright := set(thin_standing(resting))):
                targets = [i for i in targets if i in upright] or targets
                row['thin'] = targets[0] in upright
            target, azimuth, turn = int(targets[0]), float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), float(rng.uniform(-math.pi, math.pi))
            if given is None:
                scene = planner.place_scene(pile.part_bytes, pile.poses, [], target, azimuth, radius, turn)
            else:
                target, scene = int(known['beside']['piece']), resting
                row['radius_m'] = radius = float(np.hypot(*scene.centre(target)[:2]))
                azimuth, turn = math.atan2(*scene.centre(target)[1::-1]), known['placement']['pile_turn_rad']
            if any(under_foot(cloud) for cloud in scene.clouds):
                row['refused'].append('pieces under the foot')
                continue
            goal = None
            if args.command == 'place':
                goals = command_continuation.places_free(scene, target, 'place', rng, 1, away=(goal_radius - .005, goal_radius + .005))
                if not goals:
                    row['refused'].append('no room for a goal')
                    continue
                goal = goals[0]
            q = np.r_[arm.home[:5], 0.] if kind == FROM_REST else start_pose(arm, scene, kind, args.ends, target, rng)
            if q is None:
                row['refused'].append('no free start')
                continue
            trial = FreeTrial(arm, scene, target, q, args.command, goal)
            now, first = np.asarray(trial.demo.world.poses(), float), np.asarray(scene.poses, float)
            if np.linalg.norm(now[:, :3] - first[:, :3], axis=1).max() > STAYS:
                row['refused'].append('the pile moves without its walls or under the arm')
                continue
            if trial.demo.recorder.touched_piece or grasping.arm_touches(trial.demo.world):
                row['refused'].append('the arm touches a piece')
                continue
            eye = Elsewhere(trial, looking.told_point(f'{name}-elsewhere{args.seed}-{number:05d}', scene, target)[0], looking.Eye(arm, trial.demo.scene, target))
            if not looking.enough(eye.now()):
                try:
                    eye.way_to_look(grasping.Obstacles(trial.demo.scene, target))
                except planner.NoPlan as error:
                    row['refused'].append(str(error))
                    continue
            look = (PlaceFit if goal else GraspFit)(trial, arm.site(trial.demo.world.joints()))
            look.look()
            level = fits(look)
            if level is None:
                row['refused'].append('no grasp fits')
                continue
            row.update(target=target, goal=goal, azimuth_rad=azimuth, turn_rad=turn, joints=q.tolist(), hand_mm=(arm.site(q)[:3] * 1e3).round().tolist())
            break
        else:
            row['result'] = 'no place found'
        if 'target' not in row:
            row.setdefault('result', 'no place found')
            path.write_text(json.dumps(dict(row, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
            return number, name, row['result'], row['refused'][-1:], round(time.process_time() - began)
        tick, moment, slot, skip, kept = len(trial.demo.recorder.requested), Moment(trial), Slot(), [], None
        label = f'{name}-elsewhere{args.seed}-{number:05d}'
        for _ in range(TRIES):
            trial = slot.begin(moment)
            told, off = looking.told_point(label, trial.demo.scene, target)
            going = (ElsewherePlace if goal else Elsewhere)(trial, told, looking.Eye(arm, trial.demo.scene, target))
            demo_recorder.ATTEMPT_LIMIT = TRY_S
            report = going.run('as recorded', skip)
            report.update(kind='look twice' if len(going.story['looks']) > 1 else 'look first', look=going.story, told_off_mm=off, hemmed=going.level)
            line = dict(level=going.level, why=report['why'], success=report['success'])
            row['tries'].append(line)
            if report.get('no_plan') and not (goal and report.get('grasp') is not None):  # A place that finds no way to its goal with the piece in hand may do with another grasp.
                break
            if report.get('no_plan'):
                skip.append((np.asarray(report['grasp'], float), json.dumps(going.level)))
                continue
            end, way = shifts(going)
            line['shift_mm'] = report['shift_mm'] = dict(largest=end[:5].round(1).tolist(), median=round(float(np.median(end)), 2), moved=int((end > MOVED * 1e3).sum()), on_the_way=round(float(way[0]), 1)) if len(end) else dict(largest=[0.], median=0., moved=0, on_the_way=0.)
            if report['success'] and (report['shift_mm']['largest'][0] > FAR or report['shift_mm']['moved'] > MANY):
                line['why'] = 'moves the others too much'
            elif report['success']:
                orders, channels = at_frames(going.recorder.requested, tick - 1, 50), going.recorder.channels()
                if goal:
                    signal.setitimer(signal.ITIMER_PROF, 0)
                    report.update(held=None, lean_deg=math.degrees(trial.demo.lean))
                    kept = report
                    break
                signal.setitimer(signal.ITIMER_PROF, WHOLE_S)  # It works; only the longer hold is left.
                demo_recorder.ATTEMPT_LIMIT = 4 * TRY_S
                line['held'] = report['held'] = held_longer(going)
                if 'error' not in line['held'] and line['held']['pressed'] and line['held']['slides_mm'] <= 2.:
                    going.recorder.channels, kept = lambda: channels, report
                    break
                line['why'] = 'lets go of it within two seconds'
            skip.append((np.asarray(report['grasp'], float), json.dumps(going.level)))
        row['result'] = 'works' if kept else row['tries'][-1]['why']
        if kept:
            signal.setitimer(signal.ITIMER_PROF, 0)
            placement = dict(target_azimuth_rad=azimuth, target_radius_m=radius, pile_turn_rad=turn, pieces_above=0)
            doc = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), command=dict(phrase=args.command, target_index=target, goal_xy=goal), static_boxes=[], placement=placement)
            row['saved'] = str(keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'all'), dict(name=label, recording=f'{name}/none', late=None, weights=MADE_BY), types.SimpleNamespace(doc=doc),
                                               dict(decision=0, tick=tick, tries=[kept], kind=kept['kind']), going, orders, tick, None if goal else target,
                                               dict(state_repeats=True, policy_plan_rad=None, attempt=label, source_state='free start', made=f'elsewhere, {kind}', same_state=dict(id=label),
                                                    hemmed=dict(limits=going.level, firm=False, shift_mm=kept['shift_mm'], held=kept['held']), elsewhere=dict(start=kind, joints=q.tolist(), radius_m=radius, walls=len(pile.static_boxes)), **({} if given is None else dict(peeled=dict(round=known['round'], moved=known['moved'], place=known['place']), beside=known['beside'])))))
    except Exception as error:
        row.update(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc())
    path.write_text(json.dumps(dict(row, seconds=round(time.process_time() - began, 1)), default=float, indent=1))
    return number, row.get('pile'), row.get('pieces'), row.get('start'), f"{row.get('radius_m', 0) * 100:.0f} cm", row['result'], [(json.dumps(t['level'])[:14], t.get('shift_mm', {}).get('largest', [None])[0]) for t in row['tries']], round(time.process_time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--ends', type=Path, required=True)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--command', choices=('grasp', 'place'), default='grasp', help='places need another OUT and seed than the grasps')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=1200)
    parser.add_argument('--numbers', type=int, nargs='*', help='only these')
    parser.add_argument('--states', type=Path, help='folder of scenes at rest with one told piece each, by lay_beside.py; their numbers are those of their sorted names')
    parser.add_argument('--far', action='store_true', help='nearly half of the pieces and goals 30 to 36 cm away, and more thin pieces that stand upright')
    parser.add_argument('--only', type=Path, help='with --far: only piles named in this file, and always a thin standing piece if one is free')
    parser.add_argument('--more-big-from', type=int, default=10 ** 6, help='from this number on three of four piles have 40 pieces or more')
    args = parser.parse_args()
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    args.only = set(args.only.read_text().split()) if args.only else None
    banned = names | evaluation_piles(args.data) | guard_piles(args.data) | set().union(*(path.read_text().split() for path in args.not_piles))
    small, big = [], []
    for path in sorted((args.data / 'piles').glob('pile_*/pile.json')):
        if path.parent.name not in banned and (not args.only or path.parent.name in args.only) and not int(hashlib.sha256(path.parent.name.encode()).hexdigest(), 16) % 5 == 0 and ((args.data / 'trajectories' / path.parent.name).is_dir() or args.far and int(path.parent.name.split('_')[1]) > 5000):  # Only piles that training has already, or those built for it.
            count = len(json.loads(path.read_text())['plan'])
            if count > 1 and load_pile(path).sha256 not in hashes:
                (big if FEWEST_BIG <= count <= 170 else small).append(path.parent.name)
    order = np.random.default_rng(args.seed)
    args.small, args.big, args.ends = [small[i] for i in order.permutation(len(small))], [big[i] for i in order.permutation(len(big))], json.loads(args.ends.read_text())
    args.states = sorted(path for path in args.states.glob('*.npz') if path.stem.split('-')[0] not in banned) if args.states else None
    todo = [number for number in (args.numbers or range(min(args.count, len(args.states) if args.states else args.count))) if not (args.out / 'states' / f'{number:05d}.json').exists()]
    print(len(small), 'small piles,', len(big), 'of 40 and more;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=3) as pool:
        for row in pool.imap_unordered(study, [(args, number) for number in todo], chunksize=1):
            print(*row, flush=True)


if __name__ == '__main__':
    main()
