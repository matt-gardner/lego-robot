"""States in which a told piece has a like piece flush beside it, 0 to 3 mm away: one from elsewhere in the same pile is laid there, and everything comes to rest.

usage: lay_beside.py DATA OUT STATES_FOLDER ... --not-piles FILE [FILE ...] [--most 2] [--processes 2] [--seed 1]     goes on where it stopped

Matt's plays on two such bricks (1 January): the hand took the neighbour twice. In the piles as they fell such pairs are rare, 31 free ones in 1,645 piles.
STATES_FOLDERs hold states at rest as unpile.py writes them; OUT gets the same kind, NAME-besideNUMBER.npz, with ``beside`` in its info: the told piece, the other, the gap and the shift along. The other counts as ``moved``, and only the told piece
has an entry in ``grasps``. Like: each of the three sizes within a quarter. Pieces laid aside already are taken first, then free ones, so that the pile keeps its shape.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import zlib

import side_scenes  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from guard import guard_piles
import new_starts
from other_targets import evaluation_piles, reserved_piles
from so101 import all_grasps
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT
from so101.pile_state import load_pile

LIKE, GAP, TILT, PARALLEL = 1.26, .003, 50., 8.  # Ratio of sizes, metres, degrees of the told piece off the level, degrees between the two.
LONG, WIDE, ALONG = .0155, .034, .6  # Metres: least length, most width of a told piece; share of its length by which the other may be shifted.
SETTLE_S, STILL_S, STILL, STAYS = 3., .5, .0005, .004  # At rest if no piece moves farther in the time; metres that the told piece may move while the other comes to lie.
SPOTS, CLEAR = 8, .0006  # Places tried for a pair, metres to all other pieces.


def boxes(scene):
    """``(axes, middle, sizes)`` of every piece."""
    found = []
    for part, pose in zip(scene.parts, scene.poses):
        cloud = planner.surface_points(part)
        low, high, turn = cloud.min(0), cloud.max(0), planner.rotation(np.asarray(pose[3:], float))
        found.append((turn, np.asarray(pose[:3], float) + turn @ ((low + high) / 2), high - low))
    return found


def axes_of(box):
    """``(long, across, up)`` of a piece as it lies, or None if it is no piece of this kind."""
    turn, _, size = box
    up = int(np.argmax(np.abs(turn[2])))
    long, across = sorted({0, 1, 2} - {up}, key=lambda k: -size[k])
    if size[long] < LONG or size[long] < 1.5 * size[across] and size[long] < .020 or size[across] > WIDE or abs(turn[2, up]) < math.cos(math.radians(TILT)):
        return None
    return long, across, up


def like(one, other):
    return bool((np.maximum(one / other, other / one) <= LIKE).all())


def beside(box, a, b):
    """How piece ``b`` lies beside ``a``: ``dict(gap_mm, along_mm)``, or None if it does not."""
    axes = axes_of(box[a])
    if axes is None:
        return None
    (turn, middle, size), (turned, there, others), (long, across, up) = box[a], box[b], axes
    match = np.abs(turn.T @ turned)
    order = match.argmax(1)
    if len(set(order)) < 3 or match.max(1).min() < math.cos(math.radians(PARALLEL)) or not like(size, others[order]):
        return None
    other, off = others[order], turn.T @ (there - middle)
    gap = abs(off[across]) - (size[across] + other[across]) / 2
    if not -.0008 < gap < GAP or (size[long] + other[long]) / 2 - abs(off[long]) < (1 - ALONG - .05) * size[long] or (size[up] + other[up]) / 2 - abs(off[up]) < .5 * min(size[up], other[up]):
        return None
    return dict(gap_mm=round(float(gap) * 1e3, 2), along_mm=round(float(off[long]) * 1e3, 1))


def laid(scene, box, a, b, rng):
    """A pose of ``b`` beside ``a`` that is free, or None."""
    turn, middle, size = box[a]
    long, across, up = axes_of(box[a])
    others = box[b][2]
    order = [None] * 3  # Axes of ``b`` in the order of its sizes as those of ``a``.
    for mine, theirs in zip(np.argsort(size), np.argsort(others)):
        order[mine] = int(theirs)
    cloud = planner.surface_points(scene.parts[b])
    low, high = cloud.min(0), cloud.max(0)
    tree = cKDTree(np.vstack([c for i, c in enumerate(scene.clouds) if i not in (a, b)]))
    for _ in range(SPOTS):
        flip = np.zeros((3, 3))
        for mine, theirs in enumerate(order):
            flip[mine, theirs] = rng.choice([-1., 1.])
        if np.linalg.det(flip) < 0:
            flip[across] *= -1
        side, gap, along = rng.choice([-1., 1.]), float(rng.uniform(.0002, GAP)), float(rng.uniform(-ALONG, ALONG)) * size[long]
        down = math.copysign(1., -turn[2, up])
        off = np.zeros(3)
        off[across], off[long], off[up] = side * (gap + (size[across] + others[order[across]]) / 2), along, down * (size[up] - others[order[up]]) / 2  # Level below.
        pose = turn @ flip
        where = middle + turn @ off - pose @ ((low + high) / 2)
        points = cloud @ pose.T + where
        if points[:, 2].min() > planner.TABLE_Z - .0002 and tree.query(points, distance_upper_bound=CLEAR)[0].min() >= CLEAR:
            return np.r_[where, grasping.quaternion(pose)]
    return None


def run(arm, parts, poses, seconds):
    world = demo_recorder.build_world(arm.robot, parts, poses, [])
    before = np.asarray(world.poses(), float)
    world.step(round(seconds / DT))
    return before, np.asarray(world.poses(), float)


def one_state(job):
    args, path = job
    began, name, rng, made, why = time.process_time(), path.stem.split('-')[0], np.random.default_rng([args.seed, zlib.crc32(path.stem.encode())]), 0, []
    try:
        arm = new_starts.begin(args.data)
        pile = load_pile(args.data / 'piles' / name)
        with np.load(path) as file:
            poses, info = file['poses'].astype(float), json.loads(str(file['info']))
        assert info['pile_id'] == name and info['pile_sha256'] == pile.sha256 and not info['static_boxes']
        scene = planner.Scene(pile.part_bytes, poses, [])
        box, aside = boxes(scene), set(info['moved'])
        told = [int(a) for a in info['grasps'] if int(a) not in aside and axes_of(box[int(a)]) is not None and planner.covered(scene, int(a)) <= 2]
        for a in map(int, rng.permutation(told)) if told else ():
            if made == args.most or time.process_time() - began > args.seconds:
                break
            others = [b for b in range(len(box)) if b != a and like(np.sort(box[a][2]), np.sort(box[b][2])) and (b in aside or not planner.covered(scene, b))]
            for b in sorted(others, key=lambda b: (b not in aside, rng.random()))[:3]:
                pose = laid(scene, box, a, b, rng)
                if pose is None:
                    why.append('no room beside it')
                    continue
                new = poses.copy()
                new[b] = pose
                new = run(arm, scene.parts, new, SETTLE_S)[1]
                before, after = run(arm, scene.parts, new, STILL_S)
                if np.linalg.norm(after[:, :3] - before[:, :3], axis=1).max() > STILL or np.linalg.norm(new[a, :3] - poses[a, :3]) > STAYS:
                    why.append('does not stay')
                    continue
                now = planner.Scene(scene.parts, new, [])
                lies = beside(boxes(now), a, b)
                if lies is None or planner.covered(now, a) > 2 or not planner.base_is_clear(arm, now):
                    why.append('does not come to lie beside it')
                    continue
                if not all_grasps.graspable(arm, now, [a], fine=False):
                    why.append('no grasp fits beside it')
                    continue
                size = box[a][2]
                told_info = dict(info, moved=sorted(aside | {b}), grasps={str(a): True}, beside=dict(lies, piece=a, other=b, size_mm=np.sort(size * 1e3).round(1)[::-1].tolist(), other_mm=np.sort(box[b][2] * 1e3).round(1)[::-1].tolist(), of=path.stem))
                out = args.out / f'{name}-beside{args.seed}x{zlib.crc32(path.stem.encode()) % 10 ** 5:05d}x{made}.npz'
                with out.with_suffix('.part').open('wb') as file:
                    np.savez_compressed(file, poses=new, info=json.dumps(told_info))
                out.with_suffix('.part').rename(out)
                made += 1
                break
    except Exception as error:
        why.append(f'{type(error).__name__}: {error}'[:200] + traceback.format_exc()[-300:])
    (args.out / 'done').mkdir(exist_ok=True)
    (args.out / 'done' / f'{path.stem}-{args.seed}').touch()
    return path.stem, made, {reason: why.count(reason) for reason in dict.fromkeys(why)}, round(time.process_time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('states', type=Path, nargs='+')
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--most', type=int, default=2, help='told pieces of a state')
    parser.add_argument('--count', type=int, default=10 ** 6, help='states looked at')
    parser.add_argument('--seconds', type=float, default=240., help="processor's seconds after which no other piece of a state is begun")
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    names = reserved_piles(args.data)[0]
    banned = names | evaluation_piles(args.data) | guard_piles(args.data) | set().union(*(path.read_text().split() for path in args.not_piles))
    digest = lambda name: int(hashlib.sha256(name.encode()).hexdigest(), 16)
    far = lambda path: path.parent.name == 'far'
    todo = []
    for folder in args.states:  # In this order; within a folder one state of every pile first.
        rows = [path for path in sorted(folder.glob('*.npz')) if (name := path.stem.split('-')[0]) not in banned and digest(name) % 5 and (not far(path) or digest(name) % 2)]  # The other half of the far list is for tasks.
        seen = {}
        todo += sorted(rows, key=lambda path: (seen.setdefault(path.stem.split('-')[0], []).append(path) or len(seen[path.stem.split('-')[0]]), digest(path.stem)))
    todo = [path for path in todo if not (args.out / 'done' / f'{path.stem}-{args.seed}').exists()][:args.count]
    print(len(todo), 'states to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for row in pool.imap_unordered(one_state, [(args, path) for path in todo]):
            print(*row, flush=True)


if __name__ == '__main__':
    main()
