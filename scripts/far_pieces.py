"""Far pieces that the planner lifts: crowded piles with the robot where as many free pieces as possible lie 28 to 35 cm away.

usage: far_pieces.py DATA OUT --piles FILE [--part 0] [--of 1] [--engine FOLDER] [--enough 300]

For each pile the robot place is chosen by how many pieces with nothing on them lie in that range. What has a grasp there, leans
and jaws a little askew included, and a free way to it is lifted in physics from rest at home, on an open table without walls. Only what
was lifted without disturbing others is listed. OUT/NAME-f0.npz holds the state (``poses`` in the robot's frame, ``pile_poses``, ``info``),
OUT/far.jsonl a line for each piece, OUT/tried-PART.jsonl a line for everything that was asked, with what came of it.
"""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
from pathlib import Path
import time
import zlib

import numpy as np

from collect_trajectories import ROBOT
from so101 import all_grasps, arm_planner as planner, command_continuation, demo_recorder, grasp_continuation as grasping
from so101.demo_recorder import Demonstration
from so101.pile_state import load_pile
from so101.play.table import FreeTrial, Snapshot

FAR, WANTED, MOST = (.28, .37), (.31, .35), (.35, .1)  # Metres from the robot's foot to the middle of a piece: all, those that count double, and the share of entries that may lie beyond the first of the last two.
NEAR = dict(FAR=(.15, .26), WANTED=(.15, .26), MOST=(.26, 0.), RADII=(.16, .18, .20, .22, .24))  # With --near: for goals that are far instead.
TURNS, RADII, ROOM = 24, (.26, .28, .30, .32, .34, .36), 1.1  # Places that are compared, and radians to either side within which pieces should lie.
MOST_PIECES, MOST_LIFTS, MOST_GRASPS = 4, 8, 2  # Of a pile: entries, pieces carried out; grasps of a piece that are tried.
OTHERS, MANY, BEFORE = 20., (5., 8), 3.  # Millimetres that another piece may move at most; that so many at most may exceed; and before the jaws close.


OUTWARD, GOALS, WAYS = math.radians(-12), (.30, .32, .34), np.radians([0., -30., 30., -57., 57.])  # Of --near: a hand must lean outward at least so far, for an upright one puts nothing down beyond some 29 cm; goal distances that are asked, nearest first, and directions.


def reaches_down(arm, hand, heading, pitch, piece, cloud, goal, seed):
    """Whether the hand gets to where ``carry_path`` with a slanted hand lets go of the piece. Asked first: most goals that are too far fail here, and the whole way takes a hundred times as long."""
    grip = planner.rotation(hand[3:])
    held, hold = grip.T @ (piece[:3] - hand[:3]), grip.T @ planner.rotation(piece[3:])
    first, angle = math.atan2(hand[1], hand[0]), math.atan2(goal[1], goal[0])
    for _ in range(4):
        by = angle - first
        final = planner.rotation([math.cos(by / 2), 0., 0., math.sin(by / 2)]) @ grip
        there = cloud @ (final @ hold).T + final @ held
        end = goal - planner.box_centre(there)[:2]
        angle = math.atan2(end[1], end[0])
    return arm.ik([*end, planner.TABLE_Z - .0005 - there[:, 2].min()], heading + by, seed, pitch) is not None


def goes_to(arm, scene, piece, fit):
    """The farthest of ``GOALS`` at which this leaning grasp can put the piece down in three of five directions, as ``Place.fit`` asks it; None if none."""
    cloud, pose, shut = planner.surface_points(scene.parts[piece]), scene.poses[piece], planner.CLOSED
    before, lifted = arm.site(np.r_[fit['grip'], shut]), arm.site(np.r_[fit['lift'], shut])
    held, seed = np.r_[pose[:3] + lifted[:3] - before[:3], pose[3:]], np.r_[fit['lift'], shut]
    best = None
    for far in GOALS:
        works = 0
        for number, way in enumerate(WAYS):
            goal = far * np.array([math.cos(way), math.sin(way)])
            works += reaches_down(arm, lifted, fit['heading'], fit['pitch'], held, cloud, goal, seed) and planner.carry_path(arm, lifted, fit['heading'], fit['pitch'], held, cloud, goal, seed, slanted=True) is not None
            if works == 3 or number == 1 and not works or works + len(WAYS) - 1 - number < 3:  # Straight ahead and aside differ little; an unreachable spot takes the arm's solver longest.
                break
        if works < 3:
            break
        best = far
    return best


def outward_grasps(arm, pile, piece, most):
    """Like ``grasps_of``, but only hands that lean outward and can put the piece down far away: ``(option, fit's answer, how far)``."""
    scene, found, obstacles, short = pile.scene, [], None, Counter()
    toward, points = np.r_[scene.centre(piece), arm.site(arm.home)[3:]], pile.beside(piece)
    for seed, options in all_grasps.candidates(arm, scene, piece, toward):
        options = sorted((option for option in options if option[5] <= OUTWARD), key=lambda option: abs(option[5]))
        for i in np.flatnonzero(all_grasps.room(arm, options, scene.clouds[piece], points)) if options else ():
            lean = round(math.degrees(options[i][5]))
            if short[lean] == 2 or any(all_grasps.like(options[i], option) for option, *_ in found):  # How far a hand gets depends on its lean above all.
                continue
            obstacles = obstacles or grasping.Obstacles(scene, piece)
            fit = grasping.fit(arm, obstacles, options[i], seed)
            if fit is None:
                continue
            far = goes_to(arm, scene, piece, fit)
            if far is None:
                short[lean] += 1
            else:
                found.append((options[i], fit, far))
                if len(found) == most:
                    return found
    return found


def best_place(arm, parts, poses, rng):
    """The scene with the most uncovered pieces in range, as ``(scene, about, placement)``, or None if the robot has no room."""
    flat = planner.Scene(parts, poses, [])
    middles = np.array([flat.centre(i)[:2] for i in range(len(poses))])
    about = int(np.linalg.norm(middles - np.median(middles, 0), axis=1).argmin())
    free = np.array([planner.covered(flat, i) == 0 for i in range(len(poses))])
    options, start = [], rng.uniform(-math.pi, math.pi)
    for turn in (start + np.arange(TURNS) * 2 * math.pi / TURNS + math.pi) % (2 * math.pi) - math.pi:
        c, s = math.cos(turn), math.sin(turn)
        around = (middles - middles[about]) @ np.array([[c, s], [-s, c]])
        for radius in RADII:
            x, y = (around + [radius, 0.]).T
            far = np.hypot(x, y)
            seen = free & (far >= FAR[0]) & (far <= MOST[0]) & (np.abs(np.arctan2(y, x)) < ROOM)
            options.append((int(seen.sum() + (seen & (far >= WANTED[0])).sum()), float(rng.random()), float(turn), radius))
    for count, _, turn, radius in sorted(options, reverse=True)[:12]:
        placement = dict(target_azimuth_rad=float(rng.uniform(-.6, .6)), target_radius_m=radius, pile_turn_rad=turn)
        placement['pile_turn_rad'] = math.remainder(turn + placement['target_azimuth_rad'], math.tau)  # The same side of the pile, seen in another direction.
        scene = planner.place_scene(parts, poses, [], about, *placement.values())
        if planner.base_is_clear(arm, scene):
            return scene, about, placement
    return None


def told(option, fit):
    return [*map(float, fit['site'])], [*map(float, grasping.quaternion(option[2]))], float(fit['pitch']), [*map(float, fit['at'][:5])], float(fit['opened']), float(fit['meets'])


def lift(arm, shot, obstacles, piece, option, fit):
    """``(what came of it, how others moved)`` of one grasp from home."""
    trial = command_continuation.start_command(shot.begin(), 'grasp', piece, None, False)
    going = grasping.Continuation(trial, arm.site(trial.demo.recorder.request))
    first = np.asarray(trial.demo.world.poses(), float)[:, :3]
    way = grasping.recorded_way(arm, obstacles, fit, trial.demo.recorder.request.copy(), going.speed, trial.limits, going.stands, going.near, going.ramps)
    if way is None:
        return 'no free way', None
    report = going.run('as recorded', plan=dict(fit, cost=option[0], pose=np.r_[option[1], grasping.quaternion(option[2])], way=way[0], first_part=way[1], bend=way[2]))
    others = lambda bodies: np.delete(np.linalg.norm(np.asarray(bodies, float)[:, :3] - first, axis=1), piece) * 1e3
    before = [row[4] for row in trial.demo.recorder.observations if row[1] in ('approach', 'descend')]
    end = others(trial.demo.world.poses())
    moved = dict(others_most_mm=round(float(end.max()), 1), others_over_5=int((end > MANY[0]).sum()), before_closing_mm=round(float(others(before[-1]).max()), 2))
    if not report['success']:
        return report['why'], moved
    calm = end.max() <= OTHERS and moved['others_over_5'] <= MANY[1] and moved['before_closing_mm'] <= BEFORE
    return 'good' if calm else 'others moved', moved


def one_pile(arm, data, out, name, tried, taken=(), label='far'):
    pile, rng, began = load_pile(data / 'piles' / name), np.random.default_rng([7, zlib.crc32(name.encode())]), time.process_time()
    found = best_place(arm, pile.part_bytes, pile.poses, rng)
    if found is None:
        return tried(pile=name, result='no place')
    scene, about, placement = found
    shot = Snapshot(FreeTrial(arm, Demonstration(arm, scene, 'grasp', 0, {}), 'grasp', 0, None, 30., jaw=arm.opened))
    scene = planner.Scene(scene.parts, np.asarray(shot.begin().demo.world.poses(), float), [])
    def order(i):
        """Uncovered ones first, then those at the wanted distance, and the farthest last."""
        far = float(np.hypot(*scene.centre(i)[:2]))
        return planner.covered(scene, i), 2 if far > MOST[0] else 0 if far >= WANTED[0] else 1, float(rng.random())
    far = [i for i in range(len(scene.poses)) if (name, i) not in taken and FAR[0] <= np.hypot(*scene.centre(i)[:2]) <= FAR[1] and abs(math.atan2(*scene.centre(i)[1::-1])) <= planner.AZIMUTH]
    far = sorted((*order(i), i) for i in far)
    looked, entries, lifts, grasps = all_grasps.Pile(scene), [], 0, {}
    for above, where, _, i in far:
        if above or len(entries) == MOST_PIECES or lifts >= MOST_LIFTS:
            break
        if where == 2 and rng.random() > 3 * MOST[1]:
            continue
        near, more = label == 'near', {}
        usual, result, obstacles = [] if near else all_grasps.grasps_of(arm, looked, i, fine=False, most=MOST_GRASPS), 'no grasp', None
        for kind in ('outward',) if near else ('usual', 'finer'):
            for option, fit, *far_goal in outward_grasps(arm, looked, i, MOST_GRASPS) if near else usual if kind == 'usual' else all_grasps.grasps_of(arm, looked, i) if not usual else []:
                obstacles, more = obstacles or grasping.Obstacles(scene, i), dict(goes_to_m=far_goal[0]) if far_goal else {}
                result, moved = lift(arm, shot, obstacles, i, option, fit)
                lifts += moved is not None
                if result == 'good':
                    break
            if result == 'good':
                break
        x, y = scene.centre(i)[:2]
        row = dict(pile=name, piece=i, distance_m=round(float(math.hypot(x, y)), 4), above=above)
        tried(**row, kind=kind if result == "good" or near else "usual" if usual else "finer", result=result)
        if result == 'good':
            grasps[i] = [told(option, fit)]
            size = np.sort(np.ptp(planner.surface_points(scene.parts[i]), axis=0) * 1e3).round(1).tolist()
            entries.append(dict(file=f'{name}-{label[0]}0.npz', pile=name, pile_sha256=pile.sha256, piece=i, distance_m=row['distance_m'], azimuth_rad=round(math.atan2(y, x), 4), above=above, size_mm=size,
                                about=about, placement=placement, grasps=grasps[i], kind=kind, lifted=moved, **more))
    tried(pile=name, result='pile done', entries=len(entries), lifts=lifts, asked=len(far), s=round(time.process_time() - began, 1))
    if entries:
        info = dict(pile_id=name, pile_sha256=pile.sha256, place=0, round=0, static_boxes=[], moved=[], about=about, placement=placement, engine_sha256=demo_recorder.engine.active[0], grasps=grasps)
        part = out / f'{name}-{label[0]}0.part'
        with part.open('wb') as file:
            np.savez_compressed(file, poses=scene.poses, pile_poses=pile.poses, info=json.dumps(info))
        part.rename(out / f'{name}-{label[0]}0.npz')
        with (out / f'{label}.jsonl').open('a') as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.write(''.join(json.dumps(entry) + '\n' for entry in entries))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=Path, required=True, help='names, one a line; none that may not be taught')
    parser.add_argument('--not-piles', type=Path, nargs='+', default=[], help='files with names of piles to leave out')
    parser.add_argument('--taken', type=Path, nargs='+', default=[], help='files with "pile piece" lines to leave out')
    parser.add_argument('--near', action='store_true', help='pieces 15 to 26 cm away instead, in near.jsonl, held so that they can be put down 30 to 34 cm away: the farthest of these is goes_to_m')
    parser.add_argument('--even', action='store_true', help='only piles whose name has an even sha256: those that tasks are made of')
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--of', type=int, default=1)
    parser.add_argument('--enough', type=int, default=300, help='entries after which no other pile is begun')
    parser.add_argument('--engine', type=Path)
    args = parser.parse_args()
    demo_recorder.engine(wheels=args.engine or args.data / 'engine')
    demo_recorder.ATTEMPT_LIMIT = 60.
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    args.out.mkdir(parents=True, exist_ok=True)
    label = 'near' if args.near else 'far'
    if args.near:
        globals().update(NEAR)
    log, entries = args.out / f'tried-{label}-{args.part}.jsonl' if args.near else args.out / f'tried-{args.part}.jsonl', args.out / f'{label}.jsonl'
    done = {row['pile'] for row in map(json.loads, log.read_text().splitlines()) if row['result'] in ('pile done', 'no place', 'error')} if log.exists() else set()

    def tried(**row):
        with log.open('a') as file:
            file.write(json.dumps(row) + '\n')
    never = set().union(*(path.read_text().split() for path in args.not_piles))
    taken = {(pile, int(piece)) for path in args.taken for pile, piece in (line.split()[:2] for line in path.read_text().splitlines() if line.strip())}
    for name in args.piles.read_text().split()[args.part::args.of]:
        if name in done or name in never:
            continue
        if args.even and int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2:
            continue
        if entries.exists() and len(entries.read_text().splitlines()) >= args.enough:
            return
        for memory in ('known', 'solved', 'dropped'):
            getattr(arm, memory).clear()
        try:
            one_pile(arm, args.data, args.out, name, tried, taken, label)
        except (demo_recorder.Failed, planner.NoPlan) as error:
            tried(pile=name, result='error', why=str(error))


if __name__ == '__main__':
    main()
