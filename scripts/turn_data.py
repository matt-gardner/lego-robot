"""Grasps that differ only by how the told piece lies (A), or by how the hand is turned (B).

usage: turn_data.py DATA OUT [--groups 30] [--hands 30] [--square .33] [--moments 2] [--processes 4] [--seed 1] [--evaluation]

A, a group: one moment of a recording, 25 to 100 mm from the grasp, moving on or standing, played again from the start with the told piece
turned about the vertical through its middle, so that the hand still has to turn by -67, -22, 22 or 67 degrees, or by -33, -17, 17 or 33 for a
piece that can be gripped across and along. The arm does the same to the bit until the decision, all other pieces lie the same.
B, a hand: near the piece, 30 to 80 mm from the grasp, rolled by -90 to 90 degrees, standing or moving on.
Only answers that turn the least way count, with the piece in view and no other way round nearly as short.

Each is one uninterrupted episode in the engine. It keeps the pile of its recording: a pile is its parts, not where they lie. Its
``correction.turned`` (``id`` of the group, ``angle_deg``, ``source``) says how the piece lies turned; whoever repeats it from ``recording`` must turn it too.
OUT gets ``all/trajectories`` and ``states/NAME.json``.
"""
import argparse
import functools
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import types
import zlib

from planner_takeover import PATIENT_S, TRY_S, Moment, advance, at_frames, keep_correction  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles, in_reach, judged
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101 import policy_trial
from so101.correction_selection import choose
from so101.demo_recorder import DT, ENGINE_SETTINGS, ENGINE_SHA256
from so101.episodes import PreparedStart, Slot
from so101.policy_trial import next_frame_tick, start_tick
from so101.trajectory_data import load_trajectory
from turned_near_piece import between, closing_way, fitting

SQUARE, ROOM, STILL = .85, .0015, (.0005, math.radians(1))  # Width to length; metres free around a turned piece; metres and turn that count as at rest.
SEEN, TIE = int(os.environ.get('SEEN_PIXELS', 200)), 15.  # Pixels of the piece in the wrist picture; degrees by which the best turn must be shorter than the best one the other way round.
WANTED = dict(one=(-67., -22., 22., 67.), both=(-33., -17., 17., 33.))  # Degrees still to turn; ``both``: pieces that can be gripped across and along, where 45 would be a tie.
MOST_TURN = 62.  # With --two; for more there is often a shorter way to another grip.
LAIN = 1e-4  # Metres and parts of a quaternion: the told piece may not move more before the decision, or the training build refuses the answer (so101/corrections.py, STAYS).
SMALL = 6., 14.  # With --small.
INSIDE = .8  # Share of the piece that must lie inside the wrist picture, with --three: cut off by its edge the lie cannot be read.
ROLL_SPEED = math.radians(120)
OFF_LEAST = 15.  # Degrees by which an answer's turn may differ from the least one.
ALIKE, APART = .002, .030  # Metres: two pieces whose three sides differ by no more are of one outline; between a further piece of a pile and those used already.
LIMITED = float(os.environ.get('TRY_SECONDS', TRY_S))  # Physics seconds for one way tried; large heaps take many times those of others.
AS_RECORDED = policy_trial.PolicyTrial._pieces_as_recorded
demo_recorder.time = types.SimpleNamespace(perf_counter=time.process_time)  # The limits on physics count this process's own seconds: on a full machine others have the processor most of the time.


def signed(a, b):
    """The way from closing way ``a`` to ``b``, between -90 and 90 degrees."""
    return (b - a + math.pi / 2) % math.pi - math.pi / 2


def turned_poses(poses, target, middle, angle):
    """``poses`` with ``target`` turned by ``angle`` about the vertical through ``middle``."""
    poses, z = np.array(poses, float), np.array([math.cos(angle / 2), 0., 0., math.sin(angle / 2)])
    c, s = math.cos(angle), math.sin(angle)
    x, y = poses[target, :2] - middle
    w0, _, _, z0 = z
    w, a, b, d = poses[target, 3:]
    poses[target] = [middle[0] + c * x - s * y, middle[1] + s * x + c * y, poses[target, 2], w0 * w - z0 * d, w0 * a - z0 * b, w0 * b + z0 * a, w0 * d + z0 * w]
    return poses


def is_square(cloud):
    """Whether a piece is about as wide as long, seen from above."""
    spread = np.linalg.eigvalsh(np.cov((cloud[:, :2] - cloud[:, :2].mean(0)).T))
    return bool(math.sqrt(spread[0] / spread[1]) > SQUARE)


def lies_free(scene, target):
    """Whether the piece rests on the table and has ``ROOM`` to every other piece and wall."""
    return scene.clouds[target][:, 2].min() < planner.TABLE_Z + .001 and cKDTree(scene.others(target)).query(scene.clouds[target])[0].min() > ROOM


def in_the_way(scene, target, block):
    """Pieces outside of ``target`` and ``block`` that come nearer than ``ROOM`` to these, and -1 if a wall does."""
    own = cKDTree(np.vstack([scene.clouds[i] for i in (target, *block)]))
    near = [i for i, cloud in enumerate(scene.clouds) if i != target and i not in block and own.query(cloud)[0].min() <= ROOM]
    return near + [-1] * bool(len(scene.wall_points) and own.query(np.vstack(scene.wall_points))[0].min() <= ROOM)


def block_lies_free(scene, target, block):
    """Whether nothing else comes nearer than ``ROOM`` to the pieces that turn together. They may rest on each other; whether they stay at rest the engine shows."""
    return not in_the_way(scene, target, block)


def episode(args, arm, job, angle=0.):
    """The job's recording up to ``late`` with its piece, or the job's ``target``, turned; then an attempt's own ``motion`` up to ``tick``. Returns the recording as changed and the running trial."""
    trajectory, late = load_trajectory(args.data / 'trajectories' / job['recording']), job['late']
    trajectory.command = dict(phrase='grasp', target_index=job.get('target', trajectory.command['target_index']), goal_xy=None)
    trajectory.doc = dict(trajectory.doc, command=trajectory.command)  # What is saved takes its command from here; the source may be a place.
    if angle:
        poses, target = np.array(trajectory['body_poses_xyz_wxyz']), trajectory.command['target_index']
        scene, block = planner.Scene(trajectory.pile.part_bytes, poses[0].astype(float), trajectory.static_boxes), job.get('together') or []
        middle = scene.centre(target)[:2]
        for i in (target, *block):
            poses[0] = turned_poses(poses[0], i, middle, angle)
        moved = planner.Scene(trajectory.pile.part_bytes, poses[0].astype(float), trajectory.static_boxes)
        if not (block_lies_free(moved, target, block) if block else lies_free(moved, target)):
            return trajectory, None
        trajectory._decoded['body_poses_xyz_wxyz'] = poses  # Only the first row is used: where the episode begins.
    policy_trial.PolicyTrial._pieces_as_recorded = (lambda *_: True) if angle else AS_RECORDED  # The arm is still compared.
    start = PreparedStart(arm, trajectory, late, build=dict(native_sha256=ENGINE_SHA256, settings=ENGINE_SETTINGS), prove=False)
    trial = Slot().begin(start)
    if job.get('motion'):
        with np.load(job['motion'], allow_pickle=False) as file:
            off = advance(trial, {key: file[key] for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad')}, job['tick'])
        if off and not angle:
            raise RuntimeError(f'the attempt does not repeat: {off} rad')
    return trajectory, trial


def grasp(arm, slot, moment, hand, make):
    demo_recorder.ATTEMPT_LIMIT, done = min(TRY_S, LIMITED), []
    for report, going in continuation.corrections(lambda: slot.begin(moment), hand, 2, most=5, make=make):
        done.append(report)
    demo_recorder.ATTEMPT_LIMIT = PATIENT_S
    return done, going


def course_of(arm, going):
    """The turn done by each camera frame until the jaws close, in radians, added up as it may be more than 90 degrees; and the joints."""
    rows = going.recorder.observations[going.seen - 1:]
    seen, phases = [np.asarray(entry[2], float) for entry in rows], [entry[1] for entry in rows]
    closes = phases.index('close') if 'close' in phases else len(seen) - 1
    ways = [closing_way(planner.rotation(arm.site(q)[3:])) for q in seen[:closes + 1]]
    return np.cumsum([0., *(signed(a, b) for a, b in zip(ways, ways[1:]))]), seen


def in_view(arm, scene, target, joints, poses):
    """``(pixels of the piece in a 640x480 wrist picture, share of its surface inside the picture's edges, hidden or not)``."""
    def ask(view):
        pixels = view.seen(joints, poses)[target]  # Also puts the camera where it is.
        local = (scene.clouds[target] - view.data.cam_xpos[view.camera]) @ view.data.cam_xmat[view.camera].reshape(3, 3)
        ahead, half = -local[:, 2], math.tan(math.radians(view.model.cam_fovy[view.camera]) / 2)
        return json.dumps([int(pixels), float(np.mean((ahead > 0) & (np.abs(local[:, 1]) < half * ahead) & (np.abs(local[:, 0]) < half * ahead * 4 / 3)))])
    return json.loads(planner.WristViewAside(arm, scene).answer(ask))


def answer(args, arm, trial, trajectory, job, name, more):
    """What the planner does from here, saved if it may be used, and how much of its turn is done when."""
    recorder, target, tick = trial.demo.recorder, trial.demo.target, len(trial.demo.recorder.requested)
    joints, poses = np.asarray(recorder.q[-1], float), np.asarray(trial.demo.world.poses(), float)
    hand, scene = arm.site(joints), planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
    now = closing_way(planner.rotation(hand[3:]))
    row = dict(more, name=name, hand_above_mm=round(float(hand[2] - scene.clouds[target][:, 2].max()) * 1e3, 1), speed_mm_s=round(float(np.linalg.norm(hand[:3] - arm.site(recorder.q[-26])[:3]) / .05 * 1e3)))
    if continuation.arm_touches(recorder.world) or recorder.touched_piece:
        return dict(row, result='hand touches a piece')
    ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, hand, joints)]
    if not ways:
        return dict(row, result='no grasp fits')
    least = min(ways, key=abs)
    other = min((abs(way) for way in ways if way * least < 0 and between(way, least) > math.radians(15)), default=math.pi)  # The best one the other way round.
    pixels, share = in_view(arm, scene, target, joints, poses)
    row.update(least_deg=round(math.degrees(least), 1), tie_deg=round(math.degrees(other - abs(least)), 1), pixels=pixels, inside=round(share, 2))
    if row['pixels'] < SEEN or args.three and share < INSIDE:
        return dict(row, result='piece not in view')
    if row['tie_deg'] < TIE:
        return dict(row, result='both ways round are nearly equal')
    policy = at_frames(recorder.requested, tick - 1, 50)
    moment, slot = Moment(trial), Slot()
    if row['speed_mm_s'] >= 20 and job['what'] != 'W':  # For comparison: the usual, soft start.
        tries, going = grasp(arm, slot, moment, hand, continuation.Continuation)
        course, _ = course_of(arm, going)
        row['soft'] = dict(success=bool(tries[-1]['success']), turns_deg=round(math.degrees(course[-1]), 1), after_half_s=round(math.degrees(course[min(15, len(course) - 1)]), 1), closes_after_s=round(len(course) / 30, 2))
    tries, going = grasp(arm, slot, moment, hand, continuation.Sinking if args.sinking else continuation.Early)
    last = tries[-1]
    if not last['success']:
        return dict(row, result='planner fails: ' + str(last['why'])[:60])
    rolled = float(joints[4])
    course, seen = course_of(arm, going)
    at = lambda s: round(math.degrees(course[min(len(course) - 1, round(s * 30))]), 1)
    row.update(turns_deg=at(99), rolls_deg=round(math.degrees(float(seen[len(course) - 1][4]) - rolled), 1), after_half_s=at(.5), after_one_s=at(1.), closes_after_s=round(len(course) / 30, 2), kind=last['kind'],
               went_mm=[round(float(np.linalg.norm(arm.site(seen[min(len(course) - 1, k)])[:3] - hand[:3])) * 1e3, 1) for k in (15, 30, len(course) - 1)])
    if args.sinking and row['hand_above_mm'] >= 25 and row['went_mm'][0] < 4 and not (row['went_mm'][0] >= 2 and row['closes_after_s'] <= 1.6):  # A large turn low above the piece takes the first half second even at full speed.
        return dict(row, result='hardly comes nearer in the first half second')
    if args.alone and abs(row['rolls_deg']) > 4:
        return dict(row, result='does not stay')
    if args.three and args.small and abs(row['rolls_deg'] - more['wanted']) > 4:
        return dict(row, result='not the small turn that was meant')
    if args.three and args.two:  # As it is counted afterwards: what is meant to stay turns the roll at most 8 degrees, the other at least 15.
        if (abs(row['rolls_deg']) > 8) if abs(more['wanted']) <= 5 else (abs(row['rolls_deg']) < 15):
            return dict(row, result='neither stays nor turns')
    if abs(row['turns_deg'] - row['least_deg']) > OFF_LEAST:
        return dict(row, result='not the least turn')
    facts, = judged(dict(name=name, decision=0, tick=tick, time_s=0., target=target, success=True, kind=last['kind'], why=None, tries=tries, stage='before contact', moved_mm=0.), going, arm)
    chosen, left = choose([facts])
    if not chosen:
        return dict(row, result='left out: ' + next(why for why, n in left.items() if n))
    extra = dict(moment=facts['moment'], state_repeats=True, policy_plan_rad=None, attempt=name, source_state='attempt' if job.get('motion') else 'recording')
    if job['turned']:
        extra['turned'] = job['turned']
    if job.get('turned_hand'):
        extra['turned_hand'] = job['turned_hand']
    if job.get('side'):  # side_scenes.py
        extra['side'] = job['side']
    if args.evaluation:
        extra['use'] = 'evaluation only'
    extra.update(job.get('more') or {})  # stand_mass.py
    saved = keep_correction(args, dict(name=name, recording=job['recording'], late=job['late'], weights=job.get('weights')), trajectory, dict(decision=0, tick=tick, tries=tries, kind=last['kind']), going, policy,
                            job.get('first', tick), job.get('target'), extra)
    return dict(row, result='works', saved=saved)


def stand(trial, frames):
    """Keep the last order for ``frames`` camera frames, and end at one."""
    recorder = trial.demo.recorder
    frame = round(len(recorder.requested) * DT * 30) + frames
    while next_frame_tick(frame) < len(recorder.requested):
        frame += 1
    while len(recorder.requested) < next_frame_tick(frame):
        trial._tick(recorder.request)


def group(args, arm, job):
    """The scene as recorded is only looked at: from it follow the angles by which the piece must lie turned so that the hand still has to turn by ``WANTED``."""
    rows, first, wanted = [], None, [None] * 4
    for number in range(5):
        if number > len(wanted):
            break
        if args.three and number > 1 and not any(row.get('saved') for row in rows):
            break  # Without its lie to stay at a scene is not used.
        angle = wanted[number - 1] - needed if number else 0.
        trajectory, trial = episode(args, arm, job, math.radians(angle))
        if trial is None:
            rows.append(dict(angle=round(angle, 1), result='no room to turn'))
            continue
        if job['hold']:
            stand(trial, job['hold'])
        target, recorder = trial.demo.target, trial.demo.recorder
        poses = np.asarray(trial.demo.world.poses(), float)
        scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
        if not number:
            first = np.array(recorder.q), np.array(recorder.requested), poses
            if not lies_free(scene, target):
                return [dict(result='piece does not lie free')]
            square, hand = is_square(scene.clouds[target]), arm.site(recorder.q[-1])
            now = closing_way(planner.rotation(hand[3:]))
            ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, hand, np.asarray(recorder.q[-1], float))]
            if not ways:
                return [dict(result='no grasp fits')]
            needed = math.degrees(min(ways, key=abs))
            both = any(between(way, min(ways, key=abs)) > math.radians(60) for way in ways)  # It can be gripped across and along.
            wanted = WANTED['both' if both else 'one']
            if job['what'] == 'W':  # Not always the same four angles, and one that asks for (nearly) no turn, so that staying is taught as well as turning.
                draw = np.random.default_rng(zlib.crc32(job['name'].encode()))
                wanted = [degrees + shift for degrees, shift in zip(wanted, draw.uniform(*((-3, 3) if both else (-8, 8)), 4))]
                wanted[draw.integers(4)] = draw.uniform(-4, 4)
                if args.three:  # Stay, a middle turn and a large one, either way round; where across and along both fit, over 37 would be a tie.
                    side = draw.choice([-1., 1.])
                    wanted = [draw.uniform(-4, 4), side * draw.uniform(28, 37), -side * draw.uniform(28, 37)] if both else [draw.uniform(-4, 4), side * draw.uniform(30, 45), draw.choice([-1., 1.]) * draw.uniform(60, 75)]
                    wanted = [wanted[0], side * draw.uniform(18, 37 if both else MOST_TURN)] if args.two else wanted
            if args.three:
                to_go, sign = roll_to_go(arm, scene, target, np.asarray(recorder.q[-1], float))
                if to_go is None:
                    return [dict(result='no grasp fits')]
                needed, wanted = sign * to_go, [sign * degrees for degrees in wanted]
            continue
        others = [i for i in range(len(poses)) if i != target]
        begun = np.asarray(trajectory['body_poses_xyz_wxyz'][0, target], float)
        about = dict(angle=round(angle, 1), square=square, both=both, wanted=wanted[number - 1])
        if not (np.array_equal(first[0], np.array(recorder.q)) and np.array_equal(first[1], np.array(recorder.requested))):
            rows.append(dict(about, result='the arm does not do the same'))
            continue
        if np.linalg.norm(poses[target, :3] - begun[:3]) > STILL[0] or continuation.turn_between(poses[target, 3:], begun[3:]) > STILL[1] or np.linalg.norm(poses[others, :3] - first[2][others, :3], axis=1).max(initial=0.) > STILL[0]:
            rows.append(dict(about, result='pieces do not stay at rest'))
            continue
        turned = dict(id=job['name'], angle_deg=round(angle, 3), source=job['recording'], piece=int(target))
        rows.append(answer(args, arm, trial, trajectory, dict(job, turned=turned), f"{job['name']}-{number}", about))
    return rows


def hand(args, arm, job):
    trajectory, trial = episode(args, arm, job)
    recorder = trial.demo.recorder
    begin = recorder.request.copy()
    ticks = round(abs(job['roll']) / ROLL_SPEED / DT)
    if not trial.limits[4, 0] < begin[4] + job['roll'] < trial.limits[4, 1]:
        return [dict(roll=math.degrees(job['roll']), result='wrist cannot turn so far')]
    for k in range(1, ticks + 1):
        u = k / ticks
        trial._tick(begin + np.r_[0., 0., 0., 0., job['roll'] * u * u * (3 - 2 * u), 0.])
    moved = None
    if job['moving']:
        shift = trial.demo.scene.centre(trial.demo.target) - arm.site(recorder.request)[:3]
        moved = continuation.move_hand(arm, recorder.request.copy(), shift / np.linalg.norm(shift) * job['go'])
    order = recorder.request.copy()
    stand(trial, job['hold'])
    if moved is not None:
        go = round(job['go'] / job['speed'] / DT)
        for k in range(1, go + 1):
            trial._tick(np.r_[order[:5] + (moved - order[:5]) * k / go, order[5]])
        frame = round(len(recorder.requested) * DT * 30)
        while next_frame_tick(frame) < len(recorder.requested):
            frame += 1
        while len(recorder.requested) < next_frame_tick(frame):  # Goes on at the same speed to the next camera frame.
            trial._tick(np.r_[recorder.request[:5] + (moved - order[:5]) / go, order[5]])
    return [answer(args, arm, trial, trajectory, dict(job, turned=None), job['name'], dict(roll=round(math.degrees(job['roll']), 1), moving=job['moving']))]


def three_hands(args, arm, job):
    """One moment, 20 to 120 mm from the recording's own grasp, wherever the piece lies, also in a heap; the hand is rolled so that it is right already, or has to turn by 30 to 45 or by 60 to 75 degrees. The arm differs, so
    ``correction.turned_hand`` names the scene. Where the jaws point tells nothing about the turn that is needed: that follows from the piece in the picture alone."""
    draw, rows, needed = np.random.default_rng(zlib.crc32(job['name'].encode())), [], None
    side, wanted = draw.choice([-1., 1.]), None
    for number in range(4):
        if number > len(wanted or [None]):
            break
        if number > 1 and not any(row.get('saved') for row in rows):
            break
        if number and time.time() - began > args.enough_s:
            break
        if not number:
            began = time.time()
            trajectory, trial = episode(args, arm, job)
            moment, slot = Moment(trial), Slot()  # Played again only once; all three go on from this state.
        else:
            trial = slot.begin(moment)
        recorder, target = trial.demo.recorder, trial.demo.target
        begin = recorder.request.copy()
        if not number:
            joints, poses = np.asarray(recorder.q[-1], float), np.asarray(trial.demo.world.poses(), float)
            scene, now = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls), closing_way(planner.rotation(arm.site(joints)[3:]))
            ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, arm.site(joints), joints)]
            if not ways:
                return [dict(result='no grasp fits')]
            needed = math.degrees(min(ways, key=abs))
            both = any(between(way, min(ways, key=abs)) > math.radians(60) for way in ways)
            wanted = [draw.uniform(-4, 4), side * draw.uniform(28, 37), -side * draw.uniform(28, 37)] if both else [draw.uniform(-4, 4), side * draw.uniform(30, 45), draw.choice([-1., 1.]) * draw.uniform(60, 75)]
            wanted = [wanted[0], side * draw.uniform(18, 37 if both else MOST_TURN)] if args.two else wanted
            if args.small:  # A hand that is nearly right: a little to turn one way, as much the other way, or nothing.
                wanted = [side * draw.uniform(*SMALL), -side * draw.uniform(*SMALL), draw.uniform(-3, 3)]
            if args.alone:
                wanted = [draw.uniform(-3, 3)]
            needed, _ = roll_to_go(arm, scene, target, joints)
            if needed is None:
                return [dict(result='no grasp fits')]
            if args.two:  # Rolled towards the middle of the wrist's range in 9 of 10 scenes: else the joint alone would tell which way to turn, as a hand far from the middle would have been rolled there.
                right = math.degrees(joints[4]) + needed
                wanted[1] = math.copysign(wanted[1], right if draw.random() < .9 else -right)
            continue
        rolls = [math.radians(needed - wanted[number - 1] + half) for half in (0., -180., 180.)]  # Half a turn is the same grip.
        rolls = [roll for roll in rolls if trial.limits[4, 0] + .05 < begin[4] + roll < trial.limits[4, 1] - .05 and abs(roll) < math.radians(120)]
        about = dict(both=both, wanted=wanted[number - 1], scene='free' if lies_free(scene, target) else 'heap')
        if not rolls:
            rows.append(dict(about, result='wrist cannot turn so far'))
            continue
        roll = min(rolls, key=abs)
        ticks = max(1, round(abs(roll) / ROLL_SPEED / DT))
        for k in range(1, ticks + 1):
            u = k / ticks
            trial._tick(begin + np.r_[0., 0., 0., 0., roll * u * u * (3 - 2 * u), 0.])
        stand(trial, 18 + int(draw.integers(0, 18)))  # Both answers alike, and long enough that nothing of the roll is left in what a policy sees of the past.
        rows.append(answer(args, arm, trial, trajectory, dict(job, turned=None, turned_hand=dict(id=job['name'], angle_deg=round(math.degrees(roll), 3), source=job['recording'], piece=int(target), lies=about['scene'])), f"{job['name']}-{number}", dict(about, roll=round(math.degrees(roll), 1))))
    return rows


def roll_to_go(arm, scene, target, joints):
    """``(degrees, sign)``: how far the wrist roll is from the one at the nearest fitting grasp, within half a turn, or None; and whether more roll turns the jaws' closing way on (1) or back (-1), seen from above.
    On its way the arm swings, and the roll makes up for it; the closing way alone misses that by up to 15 degrees for a hand 60 mm beside the piece."""
    hand, obstacles = arm.site(joints), continuation.Obstacles(scene, target)
    more = joints + np.r_[0., 0., 0., 0., .02, 0.]
    sign = 1. if signed(closing_way(planner.rotation(hand[3:])), closing_way(planner.rotation(arm.site(more)[3:]))) > 0 else -1.
    for option in continuation.nearest_grasps(arm, scene, target, hand, joints):
        found = continuation.fit(arm, obstacles, option, joints)
        if found is not None:
            return (math.degrees(float(found['at'][4]) - joints[4]) + 90) % 180 - 90, sign
    return None, sign


def is_another(scene, target, taken):
    """Whether ``target`` is a new lesson beside the pieces ``taken`` in the same pile: of another outline than each of them, and ``APART`` from each."""
    size = lambda i: np.sort(np.ptp(planner.surface_points(scene.parts[i]), axis=0))
    return all(np.abs(size(target) - size(i)).max() > ALIKE and np.linalg.norm(scene.centre(target) - scene.centre(i)) >= APART for i in taken)


def scenes_of(out, pile, least=2):
    """The pieces of ``pile`` that have a whole scene, ``least`` answers, in ``out`` already."""
    jobs = [json.loads(path.read_text()) for path in (out / 'states').glob(f'{pile}-*.json')]
    return [int(job['target']) for job in jobs if sum(bool(row.get('saved')) for row in job['rows']) >= least]


def near_own_grasp(args, arm, job, rng, trajectory, joints, poses, ticks, first):
    """The job with a moment of a policy's attempt whose hand is ``--from-mm`` from the nearest grasp that fits, its jaws not closed yet and the told piece where it lay."""
    target = job['aim']
    with np.load(job['motion'], allow_pickle=False) as file:
        told = file['requested_joint_targets_rad']
    shut = np.flatnonzero(told[first:, 5] < continuation.SHUT)
    until = first + int(shut[0]) if len(shut) else len(told)
    rests = np.maximum.accumulate(np.abs(poses[:, target] - poses[:1, target]).max(1)) <= LAIN
    hands = np.array([arm.site(q)[:3] for q in joints])
    middle = planner.Scene(trajectory.pile.part_bytes, poses[0], trajectory.static_boxes).centre(target)
    frames = np.flatnonzero((ticks > first + 100) & (ticks < until - 12) & rests & (np.linalg.norm(hands - middle, axis=1) < args.from_mm[1] / 1e3 + .06))
    for frame in rng.permutation(frames)[:12]:
        scene = planner.Scene(trajectory.pile.part_bytes, poses[frame], trajectory.static_boxes)
        hand, q = arm.site(joints[frame]), np.asarray(joints[frame], float)
        away = min((float(np.linalg.norm(site - hand[:3])) for site, _, _ in fitting(arm, scene, target, hand, q)), default=np.inf)
        if args.from_mm[0] / 1e3 < away < args.from_mm[1] / 1e3:
            return dict(job, target=int(target), from_piece_mm=round(away * 1e3, 1), kind='standing', hold=0, tick=int(ticks[frame]), first=int(first))
    return dict(job, none=True)


def any_piece(args, arm, job):
    """The job with a moment and a piece to turn, 25 to 150 mm from the hand: any that lies free and is seen, whatever the hand was sent for, before anything has moved."""
    rng, trajectory = np.random.default_rng(zlib.crc32(job['name'].encode())), load_trajectory(args.data / 'trajectories' / job['recording'])
    if job.get('motion'):
        with np.load(job['motion'], allow_pickle=False) as file:
            joints, poses, time_s = file['joint_positions_rad'], file['body_poses_xyz_wxyz'].astype(float), file['time_s']
        begins = first = start_tick(trajectory, **{key: job['late'][key] for key in ('phase', 'offset_s', 'occurrence')})
    else:
        joints, poses, time_s = trajectory['joint_positions_rad'], trajectory['body_poses_xyz_wxyz'].astype(float), trajectory['time_s']
        begins, first = start_tick(trajectory, 'approach') + 300, None
    ticks, moved = np.rint(time_s / DT).astype(int), np.abs(poses - poses[:1]).max((1, 2)) > 2e-4
    if args.hands_three:  # Nothing is turned at the start, so others may settle; large heaps nearly always do. Only the told piece must lie where it lay.
        target = trajectory.command['target_index']
        moved = np.abs(poses[:, target] - poses[:1, target]).max(1) > LAIN
    last = int(np.argmax(moved)) if moved.any() else len(ticks)
    frames, scene = np.flatnonzero((ticks > begins) & (np.arange(len(ticks)) < last - 2)), planner.Scene(trajectory.pile.part_bytes, poses[0], trajectory.static_boxes)
    pile, used = job['recording'].split('/')[0], set(map(tuple, json.loads(args.used.read_text()))) if args.used else set()
    if args.near and job.get('motion'):
        return near_own_grasp(args, arm, job, rng, trajectory, joints, poses, ticks, first)
    if args.near:  # On the last way down to the recording's own grasp, where the right turn is done already.
        target, closes = trajectory.command['target_index'], start_tick(trajectory, 'close')
        low = arm.site(trajectory['tick_joint_positions_rad'][closes])[:3]
        away = np.array([np.linalg.norm(arm.site(joints[k])[:3] - low) for k in frames])
        fits = frames[(away > args.from_mm[0] / 1e3) & (away < args.from_mm[1] / 1e3) & (ticks[frames] < closes - 12)]
        if (pile, int(target)) in used or not (args.hands_three or lies_free(scene, target)) or not len(fits):
            return dict(job, none=True)
        if args.further_pieces and (lies_free(scene, target) or not is_another(scene, int(target), {i for name, i in used if name == pile} | set(scenes_of(args.out, pile)))):
            return dict(job, none=True)
        near = away[np.isin(frames, fits)]
        frame, stands = int(fits[np.abs(near - rng.uniform(near.min(), near.max())).argmin()]), rng.random() < .5  # Every distance as often, not every moment: hands rest above the piece.
        return dict(job, target=int(target), from_piece_mm=round(float(away[list(frames).index(frame)]) * 1e3, 1), kind='standing' if stands else 'moving', hold=int(rng.integers(6, 45)) if stands else 0,
                    late=dict(phase='approach', offset_s=round(float((ticks[frame] - begins + 300) * DT), 4), occurrence=0))
    centres = np.array([scene.centre(i) for i in range(len(scene.clouds))])
    free = [i for i in range(len(centres)) if (pile, i) not in used and in_reach(centres[i]) and lies_free(scene, i)]
    if not free or not len(frames):
        return dict(job, none=True)
    frames = np.sort(rng.choice(frames, min(len(frames), 16), replace=False))
    hands = np.array([arm.site(joints[k]) for k in frames])
    own = [i for i in free if i % args.moments == job['nth']]  # So that other states of this pile ask for other pieces, as far as there are.
    square = [i for i in own if is_square(scene.clouds[i])]
    for some in ([square] if square and rng.random() < args.square else []) + [own, [i for i in free if i not in own]]:
        if not some:
            continue
        away = np.linalg.norm(hands[:, None, :3] - centres[None, some], axis=-1)
        away[(away < .025) | (away > .15)] = np.inf
        for _ in range(8):
            k, n = np.unravel_index(np.abs(away - rng.uniform(.025, .15)).argmin(), away.shape)  # Every distance as often.
            if not np.isfinite(away[k, n]):
                break
            target, frame, distance = some[n], int(frames[k]), float(away[k, n])
            away[k, n] = np.inf
            if planner.WristViewAside(arm, scene).seen(np.asarray(joints[frame], float), poses[0])[target] >= SEEN and fitting(arm, scene, target, hands[k], np.asarray(joints[frame], float)):
                found = dict(job, target=int(target), from_piece_mm=round(distance * 1e3, 1), kind='standing' if zlib.crc32(job['name'].encode()) % 2 else 'moving')
                found['hold'] = int(rng.integers(6, 45)) if found['kind'] == 'standing' else 0
                if job.get('motion'):
                    return dict(found, tick=int(ticks[frame]), first=int(first))
                return dict(found, late=dict(phase='approach', offset_s=round(float((ticks[frame] - begins + 300) * DT), 4), occurrence=0))
    return dict(job, none=True)


def wide_jobs(args):
    """One moment of each attempt in ``--attempts``, then of recordings of every command in random order, up to ``--moments`` from one pile and each with other pieces."""
    names, hashes = reserved_piles(args.data)
    present = evaluation_piles(args.data) if args.evaluation else None
    rng, used, attempts, recordings = np.random.default_rng(args.seed), {}, [], []
    allowed = lambda doc: doc['pile_id'] in present if args.evaluation else doc['pile_id'] not in names and doc['pile_sha256'] not in hashes
    kept = lambda doc: allowed(doc) and not doc['sft_exclusion'] and doc['success'] and 'engine' in doc
    read = lambda name: json.loads((args.data / 'trajectories' / name / 'trajectory.json').read_bytes())
    for folder in args.attempts:
        rows = [row for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines()) if row['motion']]
        if args.near:  # Grasps from the arm's home, before anything is held.
            rows = [dict(row) for row in rows if row['command'] in ('grasp', 'place') and row['kind'] == 'whole']
        attempts += [dict(name=f"{folder.name.removeprefix('attempts-')}-{row['attempt']}", recording=row['trajectory'], late=row['late'], motion=str(folder / 'motion' / f"{row['attempt']}.npz"), weights=row['weights'], aim=row.get('target'))
                     for row in rows if kept(read(row['trajectory']))]
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')) if not args.only_attempts else ():
        if kept(doc := json.loads(path.read_bytes())) and (not args.near or doc['command']['phrase'] in ('grasp', 'place')):
            recordings.append(dict(name=path.parent.name[5:17], recording=f'{path.parent.parent.name}/{path.parent.name}', late=None))
    jobs, without = [], set(args.not_piles.read_text().split()) if args.not_piles else set()
    many = functools.cache(lambda pile: len(json.loads((args.data / 'piles' / pile / 'pile.json').read_text())['plan']))
    for job in attempts + [recordings[k] for k in rng.permutation(len(recordings))]:
        pile = job['recording'].split('/')[0]
        if len(jobs) < args.wide and used.get(pile, 0) < args.moments and pile not in without and args.parity in (None, int(pile.split('_')[1]) % 2) and (not args.most_pieces or many(pile) <= args.most_pieces):
            jobs.append(dict(job, what='W', nth=used.get(pile, 0), name=f"{pile}-turnW{args.seed}-{job['name']}"))
            used[pile] = used.get(pile, 0) + 1
    jobs += [dict(job, name=f"{job['name']}-m{more}", nth=job['nth'] + more * args.moments) for more in range(1, args.again) for job in jobs]
    print(len(attempts), 'attempts,', len(recordings), 'recordings,', len(jobs), 'jobs on', len(used), 'piles', flush=True)
    order = {}
    if args.most_pieces:
        jobs.sort(key=lambda job: many(job['recording'].split('/')[0]))  # Small ones first; the order in between stays.
    for job in jobs:
        order.setdefault(job['nth'], []).append(job)
    return [job for nth in sorted(order) for job in order[nth]]  # Every pile once before any comes again.


def check(job):
    args, job = job
    began, path = time.time(), args.out / 'states' / f"{job['name']}.json"
    pile = job['recording'].split('/')[0]
    if args.three and not args.more_pieces and len(scenes_of(args.out, pile, 1 if args.alone else 2)) >= (args.further_pieces or 1):
        return job['name'], ['this pile has its scene'], 0  # Nothing is written, so that another run may still take it.
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        job = job if job['what'] != 'W' else any_piece(args, arm, job)
        rows = [dict(result='no piece to turn')] if job.get('none') else (hand if job['what'] == 'B' else three_hands if args.hands_three else group)(args, arm, job)
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc())]
    path.write_text(json.dumps(dict(job, rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return job['name'], [row['result'] for row in rows], round(time.time() - began)


def candidates(args, arm):
    """``[(folder, whether its piece is about as wide as long, whether it lies free)]`` of all whole successful recordings that grasp a piece, places included."""
    names, hashes = reserved_piles(args.data)
    present = evaluation_piles(args.data) if args.evaluation else None
    found = []
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        doc = json.loads(path.read_bytes())
        fits = doc['pile_id'] in present if args.evaluation else doc['pile_id'] not in names and doc['pile_sha256'] not in hashes
        if not fits or doc['command']['phrase'] not in ('grasp', 'place') or not doc['success'] or doc['sft_exclusion'] or doc['robot_sha256'] != arm.robot.sha256 or 'engine' not in doc:
            continue
        recording = load_trajectory(path.parent)
        scene, target = planner.Scene(recording.pile.part_bytes, np.asarray(recording['body_poses_xyz_wxyz'][0], float), recording.static_boxes), recording.doc['command']['target_index']
        found.append((path.parent, is_square(scene.clouds[target]), lies_free(scene, target)))
    return found


def jobs(args, arm):
    """Moments drawn at random, for A only of pieces that lie free. A pile gives one scene, or ``--moments`` where its piece is near-square or in an evaluation set, each from another height."""
    rng, found = np.random.default_rng(args.seed), []
    known = candidates(args, arm)
    print(len(known), 'recordings;', sum(free for _, _, free in known), 'pieces lie free,', sum(square and free for _, square, free in known), 'of them near-square', flush=True)
    known = [known[k] for k in rng.permutation(len(known))]
    wide, rest = [row for row in known if row[1] and row[2]], [row for row in known if row[2] and not row[1]]
    many = args.moments
    for what, sources, wanted in (('A', wide * many, round(args.groups * args.square)), ('A', rest * (many if args.evaluation else 1), args.groups), ('B', known, args.groups + args.hands)):
        used = {}
        for path, square, _ in sources:
            pile = path.parent.name
            if len(found) == wanted:
                break
            if used.get(pile, 0) >= (many if what == 'A' and (square or args.evaluation) else 1):
                continue
            recording = load_trajectory(path)
            try:
                low, begins, closes = arm.site(recording['tick_joint_positions_rad'][start_tick(recording, 'close')])[:3], start_tick(recording, 'approach'), start_tick(recording, 'close')
            except (ValueError, KeyError):
                continue
            ticks, away = recording.observation_ticks, np.array([np.linalg.norm(arm.site(q)[:3] - low) for q in recording['joint_positions_rad']])
            lowest, highest = (.025, .10) if what == 'A' else (.03, .08)
            fits = np.flatnonzero((away >= lowest) & (away <= highest) & (ticks > begins + 300) & (ticks < closes - 25))
            if not len(fits):
                continue
            tick = ticks[fits[rng.integers(len(fits))]]
            moving = len(found) % 2 == 0
            job = dict(what=what, kind='moving' if moving else 'standing', name=f'{pile}-turn{what}{args.seed}-{len(found):04d}', recording=f'{pile}/{path.name}', late=dict(phase='approach', offset_s=round(float((tick - begins) * DT), 4), occurrence=0))
            if what == 'A':
                job['hold'] = 0 if moving else int(rng.integers(6, 45))
            else:  # Within what the wrist can still turn, with 3 degrees to spare.
                now, least, most = float(recording['requested_joint_targets_rad'][tick][4]), *np.asarray(arm.world.arm_limits(), float)[4]
                spare = math.radians(3)
                job.update(roll=float(rng.uniform(max(-math.pi / 2, least + spare - now), min(math.pi / 2, most - spare - now))), moving=moving, hold=int(rng.integers(6, 45)), go=float(rng.uniform(.01, .02)), speed=float(rng.uniform(.04, .08)))
            found.append(job)
            used[pile] = used.get(pile, 0) + 1
    print({what: sum(job['what'] == what for job in found) for what in 'AB'}, 'jobs', flush=True)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--groups', type=int, default=30)
    parser.add_argument('--hands', type=int, default=30)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--square', type=float, default=1 / 3, help='share of near-square pieces in A, as far as there are any')
    parser.add_argument('--moments', type=int, default=2, help='scenes from one pile, where near-square or for evaluation')
    parser.add_argument('--evaluation', action='store_true')
    parser.add_argument('--wide', type=int, default=0, help='instead: this many scenes of A for variety, with any freely lying piece 25 to 150 mm from the hand, from recordings of every command and --attempts')
    parser.add_argument('--attempts', type=Path, nargs='*', default=[], help='folders of a policy\'s attempts, for --wide')
    parser.add_argument('--only-attempts', action='store_true', help='with --attempts: no recordings; with --near: hands where the policy itself brought them')
    parser.add_argument('--near', action='store_true', help='with --wide: hands on the way to the grasp of the recording itself, --from-mm away, so that one lie asks to go on and close and the others to turn first')
    parser.add_argument('--sinking', action='store_true', help='answers turn while they go down (grasp_continuation.Sinking) instead of turning at their height first')
    parser.add_argument('--alone', action='store_true', help='with --hands-three, not with --two: only a hand that stands right already, one a pile')
    parser.add_argument('--small', action='store_true', help='with --hands-three, not with --two: the hand has to turn by 6 to 14 degrees, by as much the other way, or not at all')
    parser.add_argument('--from-mm', type=float, nargs=2, default=(8., 20.), metavar=('LEAST', 'MOST'), help='for --near')
    parser.add_argument('--three', action='store_true', help='with --wide: three lies a scene, one to stay at, one to turn 30 to 45 degrees for and one 60 to 75; one scene a pile, further moments only until it has one')
    parser.add_argument('--two', action='store_true', help='with --three: only the lie to stay at and one to turn 18 to 75 degrees for, so that more scenes come in the same time')
    parser.add_argument('--more-pieces', action='store_true', help='with --three: a pile may give several scenes, each with another piece, but every pile one before any a second')
    parser.add_argument('--parity', type=int, choices=(0, 1), help='with --wide: only piles with an even (0) or odd (1) number, so that two can share the work')
    parser.add_argument('--most-pieces', type=int, help='with --wide: no larger piles; their simulation takes many times as long')
    parser.add_argument('--enough-s', type=float, default=10 ** 9, help='with --hands-three: no further answer of a scene is begun after so many seconds')
    parser.add_argument('--hands-three', action='store_true', help='with --wide --near --three: the hand is rolled three ways instead of the piece, so that heaps can be used')
    parser.add_argument('--not-piles', type=Path, help='piles that --wide leaves out, separated by blanks')
    parser.add_argument('--again', type=int, default=1, help='moments from each recording, where there are few recordings')
    parser.add_argument('--used', type=Path, help='a JSON list of [pile, piece] that --wide leaves out')
    parser.add_argument('--further-pieces', type=int, default=0, metavar='MOST', help='with --hands-three and --used: up to this many more scenes from a pile, each with a piece in the heap that has another outline than all used pieces of that pile and lies 30 mm or more from them')
    args = parser.parse_args()
    if args.further_pieces and not (args.hands_three and args.used):
        parser.error('--further-pieces needs --hands-three and --used')
    if args.wide and args.evaluation and args.attempts:
        parser.error('no attempts on validation piles')
    args.corrections = args.out / 'all'
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    todo = [job for job in (wide_jobs(args) if args.wide else jobs(args, planner.Arm(str(args.data / 'robot' / ROBOT)))) if not (args.out / 'states' / f"{job['name']}.json").exists()]
    print(len(todo), 'to do', flush=True)
    left, took = len(todo), []
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words, seconds in pool.imap_unordered(check, [(args, job) for job in todo], chunksize=1):
            print(name, seconds, 's', words, flush=True)
            left, took = left - 1, [*took[-39:], seconds]
            if left * sum(took) / len(took) / args.processes < 1800 and len(took) >= min(20, len(todo)) and not (args.out / 'running-out').exists():
                (args.out / 'running-out').write_text(f'{left} starts left, {sum(took) / len(took):.0f} s each of late\n')


if __name__ == '__main__':
    main()
