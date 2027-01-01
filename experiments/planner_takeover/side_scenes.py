"""Side scenes: one pile, one told piece, the same height, and the hand stands over a right grasp, 8 to 15 mm to one side of it and 15 to 35 mm to the other. Whole grasps in heaps close beside the piece because the plan aims there
(crowded.py, 29 Dec: 63 of 65 closings in the wrong place at 40 pieces and more, the piece in view in 58); these answers move over sideways and close.

usage: side_scenes.py DATA OUT --attempts FOLDER [FOLDER ...] --not-piles FILE [--pieces 40 170] [--processes 4] [--seed 1] [--count 400]     goes on where it stopped; OUT/states/NAME.json and OUT/all/trajectories

Two sources, in turns, one scene a pile (a file with two saved answers takes its pile):
own        a failed attempt of a model (whole grasp, or whole place before the first lift): its last decision before the first closing, up to 10 back, with the jaws open, nothing touched, the told piece at rest (also where the hand has pushed it),
           and the hand 5 to 35 mm beside the nearest fitting grasp and at most 25 mm over it. One answer goes on from exactly there (own: state); the others are the right place and the other side, at the same height.
           Where there is none, mostly because the hand touches something by then, only the place counts (own: place): as far beside as the model closed, at a height where nothing is touched.
recording  a moment on the way down to a recording's own grasp.
The way to the side is ``across`` the jaws' closing or ``along`` the piece, by turns of a coin, up to 25 degrees off; which side is near is a coin's too. The height is the lowest of HEIGHTS at which arm and fingers are free of all
pieces at all three places. The distance counts from the nearest fitting grasp: along a long piece the hand goes farther out. The wrist is turned as the right grasp needs, so only the place differs. The hand gets there over the heap, stands 0.6 to 1.2 s and is then asked: planner answers with the turn on the way (Sinking).
Kept: at least 160 pixels (320x240) and half of the piece in the picture; the hand touches nothing; the right place closes within 4 mm of where it stands, the others go 6 mm sideways or more.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import types
import zlib

import turn_data as turning  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT, reserved_piles
from guard import guard_piles
from own_attempts import failed, lift_tick
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory

HEIGHTS, NEAR, FAR, OWN, HIGHEST = (.004, .008, .012, .016, .020, .025), (.008, .015), (.015, .035), (.005, .035), .025
OVER, SPEED, BACK, STAYS, GOES = .035, 1.2, 10, .004, .006  # Metres over the grasp on the way to a side; radians a second; decisions looked back; metres sideways.
turning.INSIDE = .5  # A piece 35 mm beside a hand low over it cannot lie wholly in the picture.


def right_grasp(arm, scene, target, joints):
    """The nearest fitting grasp for a hand at ``joints``, or None."""
    obstacles, usual = grasping.Obstacles(scene, target), 0
    for finer in (False, True):  # The finer ones come after all the usual ones and take long to list; mostly a usual one fits.
        options = grasping.nearest_grasps(arm, scene, target, arm.site(joints), joints, finer)
        for option in options[usual:]:
            found = grasping.fit(arm, obstacles, option, joints)
            if found is not None:
                return found, obstacles
        usual = len(options)
    return None, obstacles


def beside(arm, joints, grasp):
    """Metres (level vector, height) of a hand at ``joints`` from a grasp."""
    off = arm.site(joints)[:3] - grasp['site']
    return off[:2], float(off[2])


def free(arm, obstacles, joints):
    return not arm.hits(joints, obstacles.others) and not arm.hits(joints, obstacles.own)


def places(arm, obstacles, grasp, jaw, sides, heights):
    """``(height, [joints of every side])`` at the lowest of ``heights`` where the arm is free at each, or None."""
    for height in heights:
        found = []
        for side in sides:
            moved = grasping.move_hand(arm, np.r_[grasp['at'], jaw], [*side, height])
            if moved is None or not free(arm, obstacles, np.r_[moved, jaw]):
                break
            found.append(np.r_[moved, jaw])
        else:
            return height, found
    return None


def reached(arm, scene, target, obstacles, grasp, jaw, way, least, most):
    """The level vector from the grasp, in the direction ``way``, at which the nearest fitting grasp is ``least`` to ``most`` metres away: along a long piece the next grasp comes with the hand. None within 70 mm."""
    size = (least + most) / 2
    while size <= .07:
        moved = grasping.move_hand(arm, np.r_[grasp['at'], jaw], [*(way * size), .015])
        if moved is None:
            return None
        nearest, _ = right_grasp(arm, scene, target, np.r_[moved, jaw])
        if nearest is None:
            return None
        gap = float(np.linalg.norm(beside(arm, np.r_[moved, jaw], nearest)[0]))
        if least <= gap <= most:
            return way * size
        size += max(.003, least - gap) if gap < least else -.004
        if gap > most and size < least:
            return None
    return None


def travel(arm, trial, goal, grasp):
    """Up, over and down to the joints ``goal``."""
    now = np.asarray(trial.demo.recorder.request, float).copy()
    up = max(0., grasp['site'][2] + OVER - arm.site(now)[2])
    side = arm.site(goal)[:2] - grasp['site'][:2]
    points = [now]
    if (raised := grasping.move_hand(arm, now, [0., 0., up])) is not None:
        points.append(np.r_[raised, goal[5]])
    if (above := grasping.move_hand(arm, np.r_[grasp['at'], goal[5]], [*side, OVER])) is not None:
        points.append(np.r_[above, goal[5]])
    for a, b in zip(points, [*points[1:], goal]):
        ticks = max(100, round(np.abs(b - a).max() * 1.5 / SPEED / DT))
        for k in range(1, ticks + 1):
            u = k / ticks
            trial._tick(a + (b - a) * u * u * (3 - 2 * u))


def own_moment(args, arm, job):
    """The job with the tick of the last fitting decision of an attempt, or with ``none``."""
    line, folder = job['line'], Path(job['folder'])
    recording = load_trajectory(args.data / 'trajectories' / line['trajectory'], piles=args.data / 'piles', robots=args.data / 'robot')
    with np.load(folder / 'motion' / f"{line['attempt']}.npz") as file:
        told, joints, poses, times = (file[key].astype(float) for key in ('requested_joint_targets_rad', 'tick_joint_positions_rad', 'body_poses_xyz_wxyz', 'time_s'))
        motion = {key: file[key] for key in ('body_poses_xyz_wxyz', 'time_s')}
    with np.load(folder / 'decisions' / f"{line['attempt']}.npz") as file:
        ticks = np.rint(file['time_s'] / DT).astype(int)
    target, first, rows = line['target'], line['outcome']['late_start']['tick'], line['outcome']['touches']['rows']
    shut = told[:, 5] < grasping.SHUT
    begins = np.flatnonzero(shut[first + 1:] & ~shut[first:-1])
    until = first + 1 + int(begins[0]) if len(begins) else len(told)
    lifted = lift_tick(motion, recording.pile.part_bytes[target], target)
    until = min(until, lifted or until)
    touched = lambda tick: next((bool(on) for start, on in reversed(rows) if start <= tick), False)
    for tick in [int(tick) for tick in ticks if first < tick < until][:-BACK - 1:-1]:
        now = min(len(poses) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))
        before = max(0, now - 3)  # Three camera frames, a tenth of a second.
        if shut[tick - 1] or touched(tick) or np.abs(poses[before:now + 1, target] - poses[now, target]).max() > turning.LAIN:
            continue
        scene = planner.Scene(recording.pile.part_bytes, poses[now], recording.static_boxes)
        if np.linalg.norm(scene.clouds[target] - arm.site(joints[tick])[:3], axis=1).min() > .06:
            continue
        grasp, _ = right_grasp(arm, scene, target, joints[tick])
        if grasp is None:
            continue
        level, high = beside(arm, joints[tick], grasp)
        if OWN[0] <= np.linalg.norm(level) <= OWN[1] and -.002 <= high <= HIGHEST:
            return dict(job, target=int(target), late=line['late'], motion=str(folder / 'motion' / f"{line['attempt']}.npz"), tick=tick, first=int(first), weights=line['weights'], own='state')
    # Mostly the hand touches something by then. So only the place: how far beside the nearest fitting grasp the model closed, or stood last; asked from the last decision at which nothing was touched.
    end = min(until, len(joints) - 1)
    now = min(len(poses) - 1, int(np.searchsorted(times, end * DT - 1e-6)))
    scene = planner.Scene(recording.pile.part_bytes, poses[now], recording.static_boxes)
    grasp = None if np.linalg.norm(scene.clouds[target] - arm.site(joints[end])[:3], axis=1).min() > .06 else right_grasp(arm, scene, target, joints[end])[0]
    level = np.zeros(2) if grasp is None else beside(arm, joints[end], grasp)[0]
    if not OWN[0] <= np.linalg.norm(level) <= OWN[1]:
        return dict(job, none='closed right, or too far off')
    for tick in [int(tick) for tick in ticks if first < tick < until][::-1]:
        now = min(len(poses) - 1, int(np.searchsorted(times, tick * DT - 1e-6)))
        if not touched(tick) and not shut[tick - 1] and np.abs(poses[max(0, now - 3):now + 1, target] - poses[now, target]).max() <= turning.LAIN:
            return dict(job, target=int(target), late=line['late'], motion=str(folder / 'motion' / f"{line['attempt']}.npz"), tick=tick, first=int(first), weights=line['weights'], own='place', level=level.tolist())
    return dict(job, none='no such moment')


def scene_of(args, arm, job):
    draw = np.random.default_rng(zlib.crc32(job['name'].encode()))
    trajectory, trial = turning.episode(args, arm, job)
    moment, slot = turning.Moment(trial), turning.Slot()
    recorder, target = trial.demo.recorder, trial.demo.target
    joints, poses = np.asarray(recorder.q[-1], float), np.asarray(trial.demo.world.poses(), float)
    scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
    grasp, obstacles = right_grasp(arm, scene, target, joints)
    if grasp is None:
        return [dict(result='no grasp fits')], {}
    closing = turning.closing_way(planner.rotation(arm.site(np.r_[grasp['at'], grasp['opened']])[3:]))
    jaw, unit = max(float(joints[5]), grasp['opened']), lambda angle: np.array([math.cos(angle), math.sin(angle)])
    own, chosen = job.get('own'), None
    if own:
        level, high = (np.array(job['level']), 0.) if own == 'place' else beside(arm, joints, grasp)
        size = float(np.linalg.norm(level))
        for _ in range(4):
            turn, room = draw.uniform(-.44, .44), FAR if size < NEAR[1] else NEAR
            other = -level / size
            other = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ other
            low = draw.uniform(room[0], room[1] - .004)
            if (other := reached(arm, scene, target, obstacles, grasp, jaw, other, low, room[1])) is None:
                continue
            if own == 'place':
                found = places(arm, obstacles, grasp, jaw, [np.zeros(2), level, other], HEIGHTS)
            else:
                found = places(arm, obstacles, grasp, jaw, [np.zeros(2), other], [max(high, .002), *(h for h in HEIGHTS if h > high)])
            if found is not None:
                way = 'across' if abs(level @ unit(closing)) > abs(level @ unit(closing + math.pi / 2)) else 'along'
                chosen = [('right', found[1][0], np.zeros(2)), ('own', found[1][1] if own == 'place' else None, level), ('other side', found[1][-1], other)]
                break
    else:
        for k in range(6):
            way = ('across', 'along')[(int(draw.integers(2)) if not k else k) % 2]
            angle = closing + (0. if way == 'across' else math.pi / 2) + draw.uniform(-.44, .44) + math.pi * int(draw.integers(2))
            far = reached(arm, scene, target, obstacles, grasp, jaw, -unit(angle), draw.uniform(FAR[0], FAR[1] - .006), FAR[1])
            near = None if far is None else reached(arm, scene, target, obstacles, grasp, jaw, unit(angle), draw.uniform(NEAR[0], NEAR[1] - .003), NEAR[1])
            if near is None:
                continue
            if (found := places(arm, obstacles, grasp, jaw, [np.zeros(2), far, near], HEIGHTS)) is not None:
                chosen = [(name, q, side) for name, q, side in zip(('right', 'far', 'near'), found[1], (np.zeros(2), far, near))]
                break
    if chosen is None:
        return [dict(result='no height at which the hand is free everywhere')], {}
    height, rows, began = found[0], [], time.time()
    for number, (name, goal, side) in enumerate(chosen, 1):
        if rows and (not rows[0].get('saved') or time.time() - began > 500):
            break  # Without its right place a scene is not used.
        trial = slot.begin(moment)
        if goal is not None:
            travel(arm, trial, goal, grasp)
            turning.stand(trial, 18 + int(draw.integers(0, 18)))
        start = np.asarray(trial.demo.recorder.q[-1], float)
        nearest, _ = right_grasp(arm, planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls), target, start)
        about = dict(place=name, way=way, wanted_mm=[round(float(v) * 1e3, 1) for v in side], height_mm=round(height * 1e3, 1))
        if nearest is None:
            rows.append(dict(about, result='no grasp fits'))
            continue
        level, high = beside(arm, start, nearest)
        about.update(beside_mm=round(float(np.linalg.norm(level)) * 1e3, 1), high_mm=round(high * 1e3, 1))
        if (np.linalg.norm(level) > STAYS) if name == 'right' else (np.linalg.norm(level) < GOES):
            rows.append(dict(about, result='another grasp is as near' if name != 'right' else 'does not stand right'))
            continue
        shift = [round(float(v) * 1e3, 1) for v in arm.site(start)[:2] - grasp['site'][:2]]
        mark = dict(id=job['name'], place=name, way=way, shift_mm=shift, source=job['recording'], piece=int(target), same_hand=False, own=own)
        rows.append(turning.answer(args, arm, trial, trajectory, dict(job, turned=None, side=mark), f"{job['name']}-{number}", dict(about, shift_mm=shift)))
    return rows, dict(way=way)


def check(job):
    args, job = job
    began, path, pile = time.time(), args.out / 'states' / f"{job['name']}.json", job['recording'].split('/')[0]
    if len(turning.scenes_of(args.out, pile)):
        return job['name'], ['this pile has its scene'], 0
    more = {}
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = turning.PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        job = own_moment(args, arm, job) if job['source'] == 'own' else turning.any_piece(args, arm, job)
        rows, more = ([dict(result='no moment')], {}) if job.get('none') else scene_of(args, arm, job)
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc())]
    path.write_text(json.dumps(dict({key: value for key, value in job.items() if key != 'line'}, **more, target=job.get('target', -1), rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return job['name'], [row['result'] for row in rows], round(time.time() - began)


def jobs(args):
    rng, names, hashes = np.random.default_rng(args.seed), *reserved_piles(args.data)
    names = names | guard_piles(args.data) | set(args.not_piles.read_text().split())
    if getattr(args, 'panel', False):  # Only for measuring: piles that nothing is ever taught from, and none else.
        assert 'EVALUATION-ONLY' in str(args.out.resolve()), 'a panel on guard piles needs EVALUATION-ONLY in its folder name'
        names = {path.name for path in (args.data / 'piles').glob('pile_*')} - guard_piles(args.data) | reserved_piles(args.data)[0]
    pieces = {}

    def fits(pile):
        if pile not in pieces:
            doc = json.loads((args.data / 'piles' / pile / 'pile.json').read_text())
            pieces[pile] = len(doc['plan'])
        return pile not in names and args.pieces[0] <= pieces[pile] <= args.pieces[1]
    own, recorded, taught = [], [], set(args.taught_piles.read_text().split()) if args.taught_piles else set()
    for folder in args.attempts:
        for line in failed(folder):
            if line['kind'] == 'whole' and fits(line['trajectory'].split('/')[0]) and (args.data / 'trajectories' / line['trajectory']).exists():
                own.append(dict(source='own', folder=str(folder), line=line, recording=line['trajectory'], name=f"{line['trajectory'].split('/')[0]}-side{args.seed}-{folder.parent.name}-{line['attempt']}"))
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
        if fits(path.parts[-3]) and path.parts[-3] not in taught:
            doc = json.loads(path.read_bytes())
            if doc['command']['phrase'] in ('grasp', 'place') and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc and doc['pile_sha256'] not in hashes:
                recorded.append(dict(source='recording', recording=f'{path.parts[-3]}/{path.parts[-2]}', late=None, name=f'{path.parts[-3]}-side{args.seed}-{path.parts[-2][5:17]}'))
    own, recorded = ([some[k] for k in rng.permutation(len(some))] for some in (own, recorded))
    mixed = [job for pair in zip(own, recorded) for job in pair] + own[len(recorded):] + recorded[len(own):]
    print(len(own), 'attempts,', len(recorded), 'recordings', flush=True)
    return [dict(job, what='W', hold=0) for job in mixed][:args.count]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--not-piles', type=Path, required=True)
    parser.add_argument('--taught-piles', type=Path, help='piles left out for the recordings only: they have answers from the side already')
    parser.add_argument('--pieces', type=int, nargs=2, default=(40, 170))
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=10 ** 6)
    parser.add_argument('--panel', action='store_true', help='guard piles only, for measuring; never for training')
    args = parser.parse_args()
    vars(args).update(near=True, from_mm=(4., 40.), three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=args.panel, used=None, further_pieces=0, moments=1, corrections=args.out / 'all')
    for name in ('states', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    todo = [job for job in jobs(args) if not (args.out / 'states' / f"{job['name']}.json").exists()]
    print(len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words, seconds in pool.imap_unordered(check, [(args, job) for job in todo], chunksize=1):
            print(name, seconds, 's', words, flush=True)


if __name__ == '__main__':
    main()
