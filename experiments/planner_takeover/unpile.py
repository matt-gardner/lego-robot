"""States of crowded piles from which the upper pieces were taken and laid on the table, so that the ones below can be grasped.

usage: unpile.py DATA OUT --piles NAME [NAME ...] [--not-piles FILE [FILE ...]] [--places 2] [--rounds 3] [--seed 1]

The robot stands at one place while the pile is taken apart in rounds: every piece that nothing lies on, or that has a grasp, is laid
down singly behind the pile as seen from the robot, and the rest settles. An open table without walls; no piece leaves the world.
Written is only what is at rest: OUT/NAME-sSEED-pPLACE-rROUND.npz with

  poses        pieces x 7, xyz + wxyz, in the robot's frame
  pile_poses   the same in the pile's own frame, like ``pile.poses``
  info         JSON: pile_id, pile_sha256, place, round, seed, static_boxes (none);
               moved: pieces laid aside, for distraction and not to be ordered;
               about, placement: arguments of ``place_scene`` that make ``poses`` from ``pile_poses``;
               grasps: {piece: [hand position, hand turn wxyz, lean (rad), joints at the grasp (5), jaw angle open, jaw angle at contact]}
               for every piece of the pile with a grasp that fits. Neither the way there nor the lift was tried.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from collect_trajectories import ROBOT, reserved_piles
from guard import guard_piles
from so101 import all_grasps
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.pile_state import load_pile

APART, FROM_PILE = .03, .04  # Metres between pieces laid aside, and from them to the pile.
BEHIND = math.radians(100)  # How far to either side of straight behind the pile a piece may lie.
FARTHEST, EDGE = .50, .70  # Metres from the middle of the pile: where a piece may be laid, and where one counts as gone from the table.
SETTLE_S, STILL_S, STILL = 3., .5, .002  # A state is at rest if no piece moves farther than this in the time.
TRIES, LEAST = 4, 5  # Times that pieces are laid down anew; pieces that must stay in the pile.


def back(poses, turn, offset):
    """From the robot's frame into the pile's own."""
    return planner.place_poses(planner.place_poses(poses, 0., (-offset[0], -offset[1])), -turn, (0., 0.))


def footprint(cloud, spacing=.006):
    """What a piece covers seen from above, as points. The surface points of a large plate leave its middle empty."""
    flat = cloud[:, :2]
    low, high = flat.min(0), flat.max(0)
    grid = np.stack(np.meshgrid(*(np.arange(a, b, spacing) for a, b in zip(low, high))), -1).reshape(-1, 2)
    return np.vstack([flat, grid[Delaunay(flat).find_simplex(grid) >= 0]])


def apart(scene, pieces):
    """Whether each of ``pieces`` lies singly: ``APART`` from all others seen from above, but for a millimetre."""
    covers = [footprint(cloud) for cloud in scene.clouds]
    owner = np.repeat(np.arange(len(covers)), [len(c) for c in covers])
    everything = np.vstack(covers)
    return all(cKDTree(covers[i]).query(everything[owner != i], distance_upper_bound=APART)[0].min() > APART - .001 for i in pieces)


def spots_for(points, radii, middle, lying, rng):
    """A free spot on the table for each radius, behind the pile as seen from the robot, scattered over the nearest third of the free ones; None where there is no room. ``lying``: ``(x, y, radius)`` of pieces already there."""
    away, lying, found = math.atan2(middle[1], middle[0]), list(lying), []
    axis = np.arange(-FARTHEST, FARTHEST, .01)
    grid = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    far = np.linalg.norm(grid, axis=1)
    angle = np.abs((np.arctan2(grid[:, 1], grid[:, 0]) - away + math.pi) % (2 * math.pi) - math.pi)
    keep = (far < FARTHEST) & (angle < BEHIND)
    grid = grid[keep][np.argsort(far[keep], kind='stable')] + middle
    gap = cKDTree(points[:, :2]).query(grid)[0]
    for radius in radii:
        free = gap > radius + FROM_PILE
        for x, y, other in lying:
            free &= np.linalg.norm(grid - [x, y], axis=1) > radius + other + APART
        free = np.flatnonzero(free)
        if not len(free):
            found.append(None)
            continue
        found.append(grid[free[rng.integers(len(free) // 3 + 1)]])
        lying.append((*found[-1], radius))
    return found


def run(arm, parts, poses, seconds):
    """Poses as the world takes them, and after so many seconds with the arm standing."""
    world = demo_recorder.build_world(arm.robot, parts, poses, [])
    before = np.asarray(world.poses(), float)
    world.step(round(seconds / DT))
    return before, np.asarray(world.poses(), float)


def stir(before, after):
    return float(np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max())


def lay_aside(arm, scene, moved, new, rng):
    """``(scene at rest, pieces laid aside)`` with the ``new`` pieces beside those in ``moved``, or None. A piece for which there is no room stays in the pile."""
    parts, poses = scene.parts, np.array(scene.poses, float)
    clouds = {i: planner.surface_points(parts[i]) for i in (*moved, *new)}
    clouds = {i: cloud - planner.box_centre(cloud) for i, cloud in clouds.items()}  # Each about its own middle, so that it fits into the circle of its radius whichever way it topples.
    own_middle = {i: planner.box_centre(planner.surface_points(parts[i])) for i in clouds}
    radius = {i: float(np.linalg.norm(cloud, axis=1).max()) for i, cloud in clouds.items()}
    lying = [(*(poses[i, :3] + planner.rotation(poses[i, 3:]) @ own_middle[i])[:2], radius[i]) for i in moved]
    order = sorted(new, key=lambda i: -radius[i])
    while True:
        stay = [i for i in range(len(poses)) if i not in moved and i not in order]
        middle = np.median([scene.centre(i)[:2] for i in stay], 0)
        spots = spots_for(np.vstack([footprint(scene.clouds[i]) for i in stay]), [radius[i] for i in order], middle, lying, rng)
        if all(spot is not None for spot in spots):
            break
        order = [i for i, spot in zip(order, spots) if spot is not None]  # The others stay, and need their own room.
    if not order:
        return None
    laid = [*moved, *order]
    for _ in range(TRIES):  # The first time a piece may topple or roll; then it is put back as it came to lie.
        for i, spot in zip(order, spots):
            turn = planner.rotation(poses[i, 3:])
            poses[i, :3] = [*spot, planner.TABLE_Z + .0003 - (clouds[i] @ turn.T)[:, 2].min()] - turn @ own_middle[i]
        poses = run(arm, parts, poses, SETTLE_S)[1]
        now = planner.Scene(parts, poses, [])
        if any(np.linalg.norm(now.centre(i)[:2] - middle) > EDGE or cloud[:, 2].min() < planner.TABLE_Z - .005 for i, cloud in enumerate(now.clouds)):
            continue
        if stir(*run(arm, parts, poses, STILL_S)) <= STILL and apart(now, laid):
            return now, sorted(laid)
    return None


def unpile(arm, scene, rounds, rng, fine=True):
    """Yields ``(round, scene, pieces laid aside, grasps of the others)`` as long as there is a pile. ``fine``: as in ``graspable``."""
    moved, grasps = [], all_grasps.graspable(arm, scene, fine=fine)
    for number in range(1, rounds + 1):
        rest = [i for i in range(len(scene.poses)) if i not in moved]
        flat = planner.Scene([scene.parts[i] for i in rest], scene.poses[rest], [])
        new = sorted(set(grasps) | {i for k, i in enumerate(rest) if planner.covered(flat, k) == 0})
        if len(rest) - len(new) < LEAST:
            print('round', number, 'not made: too few pieces would stay in the pile', flush=True)
            return
        laid = lay_aside(arm, scene, moved, new, rng)
        if laid is None:
            print('round', number, 'not made: no room, not at rest or a piece rolled away', flush=True)
            return
        scene, moved = laid
        grasps = all_grasps.graspable(arm, scene, [i for i in range(len(scene.poses)) if i not in moved], fine)
        yield number, scene, moved, grasps


def told(option, fit):
    _, site, turn, *_ = option
    return [*map(float, fit['site'])], [*map(float, grasping.quaternion(turn))], float(fit['pitch']), [*map(float, fit['at'][:5])], float(fit['opened']), float(fit['meets'])


def barred(data, files):
    names = set(reserved_piles(data)[0]) | guard_piles(data) | {'pile_0305'}
    return names.union(*(path.read_text().split() for path in files))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', nargs='+', required=True)
    parser.add_argument('--not-piles', nargs='*', type=Path, default=[])
    parser.add_argument('--engine', type=Path, help='folder with the physics engine for new recordings, if it is not installed')
    parser.add_argument('--usual', action='store_true', help='look for the usual kinds of grasps only: finer leans and askew jaws take most of the time and fail more often')
    parser.add_argument('--places', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    never = barred(args.data, args.not_piles)
    wrong = [name for name in args.piles if name in never or int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0]  # Those of the last kind are for questions only.
    if wrong:
        raise SystemExit(f'not for training: {wrong}')
    demo_recorder.engine(wheels=args.engine or args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.piles:
        mark = args.out / 'done' / f'{name}-s{args.seed}'
        if mark.exists():
            continue
        pile, rng = load_pile(args.data / 'piles' / name), np.random.default_rng([args.seed, zlib.crc32(name.encode())])
        parts, own = pile.part_bytes, np.asarray(pile.poses, float)
        for place, (scene, placement) in enumerate(all_grasps.robot_places(arm, parts, own, [], rng, args.places)):
            turn = placement['pile_turn_rad']
            offset = scene.poses[0, :2] - planner.place_poses(own[:1], turn, (0., 0.))[0, :2]
            middle = np.median([scene.centre(i)[:2] for i in range(len(own))], 0)
            for number, there, moved, grasps in unpile(arm, scene, args.rounds, rng, not args.usual):
                about = min((i for i in range(len(own)) if i not in moved), key=lambda i: np.linalg.norm(there.centre(i)[:2] - middle))
                x, y = there.centre(about)[:2]
                placement = dict(target_azimuth_rad=math.atan2(y, x), target_radius_m=math.hypot(x, y), pile_turn_rad=turn)
                pile_poses = back(there.poses, turn, offset)
                again = planner.place_scene(parts, pile_poses, [], about, *placement.values())
                still = stir(*run(arm, parts, there.poses, STILL_S))
                if still > STILL or not planner.base_is_clear(arm, there) or np.abs(again.poses[:, :3] - there.poses[:, :3]).max() > 1e-6:
                    print(name, place, number, 'left out: not at rest, in the robot, or not the same when placed anew', flush=True)
                    break
                info = dict(pile_id=name, pile_sha256=pile.sha256, place=place, round=number, seed=args.seed, static_boxes=[], moved=moved, about=about, placement=placement,
                            still_mm=round(still * 1e3, 3), engine_sha256=demo_recorder.engine.active[0], grasps={i: [told(*one) for one in found] for i, found in grasps.items()})
                path = args.out / f'{name}-s{args.seed}-p{place}-r{number}.npz'
                part = path.with_suffix('.part')  # So that a reader of *.npz never meets half a file.
                with part.open('wb') as file:
                    np.savez_compressed(file, poses=there.poses, pile_poses=pile_poses, info=json.dumps(info))
                part.rename(path)
                print(path.name, 'laid aside', len(moved), 'of', len(own), '| with a grasp', len(grasps), '| moves in half a second', info['still_mm'], 'mm', flush=True)
        mark.parent.mkdir(exist_ok=True)
        mark.touch()  # Started again, it goes on with the next pile.


if __name__ == '__main__':
    main()
