"""Hands that are in the wrong piece: a finger inside a box or behind its wall, the jaws shut on that wall, or round a neighbour, on the table or lifted; the answer lets go, rises clear of the rim and grasps the told piece.

usage: wrong_piece.py DATA OUT --not-piles FILE ... [--piles N] [--each 4] [--processes 8] [--seed 1] [--first FILE]     goes on where it stopped; OUT/states/PILE-SEED.json, OUT/all/trajectories

Matt's run of 31 Dec (20261231-162426-a053): the hand straddled the wall of a storage box, shut on it and carried it about for five seconds. Here a pile is placed anew, a told piece is drawn that the planner can grasp, small ones first, and beside it another piece W:
on a wall      W has a rim with room on both sides (box, frame, arch, plate on edge); the jaws straddle it, 4 to 20 mm below its top
round a piece  W is one that the jaws can grasp
In both the jaws stand open, or have shut on it, or have shut and risen by 5 to 40 mm; that motion is made in the engine and is the recording's prefix. A third kind stands open just over the rim of W, where only the right way in beside it is asked for.
Answers as for Matt's runs (play_answers.py): the ladder for hemmed-in pieces, closing on arrival; the other pieces stay where they are, W aside. ``correction.side.place`` names the kind, ``correction.side.wrong`` W.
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
from guard import guard_piles
from hemmed_in import loosened
from hemmed_try import LADDER
import new_starts
from other_targets import evaluation_piles, in_reach, reserved_piles
from planner_takeover import Moment, at_frames, keep_correction
from play_answers import answers, apart, limits_of, right_at
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT, Demonstration
from so101.episodes import Slot
from so101.pile_state import load_pile
from so101.policy_trial import next_frame_tick
from stand_mass import Standing, planner_sha

KINDS = {'on a wall, open': .2, 'on a wall, shut': .2, 'on a wall, lifted': .2, 'round a piece, shut': .1, 'round a piece, lifted': .15, 'just over the rim': .15}
SMALL, NEAR, DEEP, LIFTS, OVER, TRIES = .040, .11, (.004, .020), (.005, .040), (.002, .015), 14  # Metres: longest side of a told piece that comes first; W's distance from it; below W's top; how far lifted; over the rim.
turning = side.turning
POOL = 6, 15.  # Hands of one family that are enough for a pile; processor's seconds after which no more are looked for.
BETWEEN = {}
BESIDE = {'round its neighbour, shut': .35, 'round its neighbour, lifted': .3, 'round both, shut': .35}  # With --states: the told piece lies flush beside a like one.


def walls(cloud, rng):
    """``(point on the rim, level normal of the wall there)`` in random order: where the highest points of a piece form a line at most 7 mm thick."""
    top = cloud[:, 2].max()
    rim = cloud[cloud[:, 2] > top - .0025]
    for k in rng.permutation(len(rim))[:30]:
        near = rim[np.linalg.norm(rim[:, :2] - rim[k, :2], axis=1) < .009][:, :2]
        if len(near) < 6:
            continue
        values, vectors = np.linalg.eigh(np.cov((near - near.mean(0)).T))
        thick = np.ptp(near @ vectors[:, 0])
        if thick < .007 and np.ptp(near @ vectors[:, 1]) > .010:
            yield np.r_[near.mean(0), top], vectors[:, 0]


def hand_on(arm, obstacles, point, normal, below, jaw, rng):
    """Joints of a hand at ``point``, ``below`` metres under it, that closes along ``normal`` and touches nothing, or None. The hand point lies near the fixed jaw, so the hand is shifted until the wall is between the jaws."""
    pan = math.atan2(point[1], point[0])
    for heading in rng.permutation([0., math.pi]) + math.atan2(normal[1], normal[0]):
        for shift in rng.permutation(np.arange(-.030, .031, .004)).round(3):
            key = round(jaw, 2), float(shift), round(below, 3) > 0
            if BETWEEN.get(key) is False:  # An upright hand: the same wherever it stands and however it is turned.
                continue
            q = arm.ik([point[0] + shift * math.cos(heading), point[1] + shift * math.sin(heading), point[2] - below], float((heading + math.pi) % (2 * math.pi) - math.pi), np.r_[pan, arm.home[1:]], 0.)
            if q is None or arm.jams(np.r_[q, jaw]):
                continue
            if key not in BETWEEN:
                BETWEEN[key] = bool(below <= 0 or between(arm, np.r_[q, jaw], point - [0., 0., below]))
                if not BETWEEN[key]:
                    continue
            if not arm.hits(np.r_[q, jaw], obstacles):
                return np.r_[q, jaw]
    return None


def between(arm, q, point):
    """Whether jaws that shut from ``q`` would meet something at ``point``."""
    site, dots = arm.site(q), point + np.array([[x, y, z] for x in (-.0015, .0015) for y in (-.0015, .0015) for z in np.arange(-.006, .007, .003)])
    meets = arm.contact(site[:3], planner.rotation(site[3:]), grasping.cKDTree(dots))
    return meets is not None and q[5] > meets


def shut_and_lift(arm, trial, lift):
    """The jaws shut where they are; then the hand rises by ``lift``. Ends at a camera frame."""
    recorder = trial.demo.recorder
    start = np.asarray(recorder.request, float).copy()
    points = [(start, np.r_[start[:5], planner.CLOSED], .7)]
    if lift:
        for part in np.linspace(0, 1, 5)[1:]:
            q = grasping.move_hand(arm, start, (0., 0., lift * part))
            if q is None:
                return False
            points.append((points[-1][1], np.r_[q, planner.CLOSED], max(.12, lift / .06 / 4)))
    for a, b, seconds in points:
        count = round(seconds / DT)
        for k in range(1, count + 1):
            u = k / count
            trial._tick(a + (b - a) * u * u * (3 - 2 * u))
    frame = round(len(recorder.requested) * DT * 30)
    while next_frame_tick(frame) < len(recorder.requested):
        frame += 1
    while len(recorder.requested) < next_frame_tick(frame):
        trial._tick(np.asarray(recorder.request, float))
    return True


def beside_hands(arm, scene, everything, beside, both, rng):
    """``[(W, joints)]`` of free hands, jaws open, round the like piece ``W`` beside the told one, or round the two together."""
    told, wrong = beside['piece'], beside['other']
    if not both:
        found, obstacles = [], grasping.Obstacles(scene, wrong)
        at, options = grasping.recorded_grasps(arm, scene, wrong, np.r_[scene.centre(wrong), arm.site(arm.home)[3:]])
        for option in options[:80]:
            grasp = grasping.fit(arm, obstacles, option, at)
            if grasp is not None and not arm.hits(q := np.r_[grasp['at'], grasp['opened']], everything) and not arm.jams(q):
                found.append((wrong, q))
                if len(found) == POOL[0]:
                    break
        return found
    clouds, found = [scene.clouds[i] for i in (told, wrong)], []
    top, across = max(cloud[:, 2].max() for cloud in clouds), clouds[1][:, :2].mean(0) - clouds[0][:, :2].mean(0)
    near = np.vstack([cloud[:, :2] for cloud in clouds])
    values, vectors = np.linalg.eigh(np.cov((clouds[0][:, :2] - clouds[0][:, :2].mean(0)).T))
    normal = vectors[:, 0] * math.copysign(1., vectors[:, 0] @ across)  # Across the long side of the told piece, toward the other.
    along = vectors[:, 1]
    reach = [np.sort(cloud[:, :2] @ along)[[0, -1]] for cloud in clouds]
    low, high = max(r[0] for r in reach), min(r[1] for r in reach)
    middle = (near @ normal).min() / 2 + (near @ normal).max() / 2
    for _ in range(12):
        place = along * rng.uniform(low + .1 * (high - low), high - .1 * (high - low)) + normal * middle
        below = float(rng.uniform(*DEEP))
        if top - below < planner.TABLE_Z + .006:
            continue
        q = hand_on(arm, everything, np.r_[place, top], normal, below, arm.opened, rng)
        if q is not None:
            found.append((wrong, q))
            if len(found) == POOL[0]:
                break
    return found


def graspable(arm, scene, target):
    """Whether some step of the ladder has a grasp for the piece."""
    seed = np.r_[arm.home[:5], 0.]
    centre = scene.centre(target)
    toward = np.r_[centre, arm.site(arm.home)[3:]]
    for level in LADDER[:5]:
        with loosened(types.SimpleNamespace(arm=arm), **limits_of(level)):
            obstacles = grasping.Obstacles(scene, target)
            at, options = grasping.recorded_grasps(arm, scene, target, toward)
            if any(grasping.fit(arm, obstacles, option, at) is not None for option in options[:80]):
                return level
    return None


def one_pile(job):
    args, name = job
    state, name = name, name.split('-')[0]
    began, rows = time.process_time(), []
    rng = np.random.default_rng([args.seed, 7, zlib.crc32(state.encode())])
    try:
        arm = new_starts.begin(args.data)
        pile = load_pile(args.data / 'piles' / name)
        known_state = None
        if args.states:
            with np.load(args.states / f'{state}.npz') as file:
                given, known_state = file['poses'].astype(float), json.loads(str(file['info']))
            assert known_state['pile_sha256'] == pile.sha256
            placement, scene = known_state['placement'], planner.Scene(pile.part_bytes, given, [])
        for _ in () if known_state else range(60):
            placement = dict(target_azimuth_rad=float(rng.uniform(-planner.AZIMUTH, planner.AZIMUTH)), target_radius_m=float(rng.uniform(*planner.REACH)), pile_turn_rad=float(rng.uniform(-math.pi, math.pi)))
            scene = planner.place_scene(pile.part_bytes, pile.poses, [(centre, half) for centre, half, *_ in pile.static_boxes] if rng.random() < .5 else [], int(rng.integers(len(pile.poses))), *placement.values())
            if planner.base_is_clear(arm, scene):
                break
        else:
            if not known_state:
                raise planner.NoPlan('the pile overlaps the robot base')
        settled = np.asarray(Demonstration(arm, scene, 'grasp', 0, {}).world.poses(), float)
        scene = planner.Scene(pile.part_bytes, settled, scene.walls)
        whole = dict(pile_id=name, pile_sha256=pile.sha256, robot_sha256=arm.robot.sha256, seed=int(name.split('_')[1]), static_boxes=scene.walls, placement=dict(placement, pieces_above=None))
        everything = grasping.cKDTree(np.vstack(scene.clouds))
        limits = np.asarray(arm.world.arm_limits(), float)
        sizes = [float(max(np.ptp(cloud, axis=0))) for cloud in scene.clouds]
        told = sorted((i for i in range(len(scene.clouds)) if in_reach(scene.centre(i)) and not planner.covered(scene, i)), key=lambda i: (sizes[i] > SMALL, rng.random()))
        known, tried, taken, pools = {}, 0, Counter(), {}
        kinds = BESIDE if known_state else KINDS
        if known_state:
            told = [int(known_state['beside']['piece'])]
            taken[told[0]] = -10 ** 6  # Every hand here is for this piece.

        def pool(family):
            """Free hands of this family anywhere in the pile, ``[(W, joints)]``, at most two a piece: found once, as most pieces have none."""
            hands, since = [], time.process_time()
            if known_state:
                return beside_hands(arm, scene, everything, known_state['beside'], both=family == 'both', rng=rng)
            for wrong in sorted((i for i in range(len(scene.clouds)) if in_reach(scene.centre(i))), key=lambda i: (family != 'round' and sizes[i] < .03, rng.random())):
                if len(hands) >= POOL[0] or time.process_time() - since > POOL[1]:
                    break
                if family == 'round':
                    obstacles = grasping.Obstacles(scene, wrong)
                    at, options = grasping.recorded_grasps(arm, scene, wrong, np.r_[scene.centre(wrong), arm.site(arm.home)[3:]])
                    grasp = next((g for option in options[:40] if (g := grasping.fit(arm, obstacles, option, at)) is not None), None)
                    if grasp is not None and not arm.hits(q := np.r_[grasp['at'], grasp['opened']], everything) and not arm.jams(q):
                        hands.append((wrong, q))
                    continue
                mine = 0
                for point, normal in walls(scene.clouds[wrong], rng):
                    below = -float(rng.uniform(*OVER)) if family == 'just' else float(rng.uniform(*DEEP))
                    if point[2] - below < planner.TABLE_Z + .008:
                        continue
                    q = hand_on(arm, everything, point, normal, below, float(rng.uniform(.12, arm.opened)), rng)
                    if q is not None:
                        hands.append((wrong, q))
                        mine += 1
                        if mine == 2:
                            break
            return hands
        for _ in range(3 * TRIES):
            if sum('saved' in row for row in rows) == args.each or tried == TRIES or time.process_time() - began > 400:
                break
            kind = str(rng.choice(list(kinds), p=list(kinds.values())))
            family = 'both' if 'both' in kind else kind.split()[0]
            if family not in pools:
                pools[family] = pool(family)
            if not pools[family]:
                continue
            wrong, q = pools[family][int(rng.integers(len(pools[family])))]
            hand = arm.site(q)[:3]
            target = None
            for i in [i for i in told if i != wrong and taken[i] < 2 and np.linalg.norm(scene.clouds[i][:, :2] - hand[:2], axis=1).min() < NEAR][:8]:
                if i not in known:
                    known[i] = graspable(arm, scene, i)
                if known[i] is not None:
                    target = i
                    break
            if target is None:
                rows.append(dict(wrong=int(wrong), place=kind, result='no told piece near'))
                continue
            found, lift = (wrong, q), float(rng.uniform(*LIFTS)) if 'lifted' in kind else 0.
            tried += 1
            taken[target] += 1
            wrong, q = found
            about = dict(piece=target, wrong=int(wrong), place=kind, lift_mm=round(lift * 1e3), size_mm=round(sizes[target] * 1e3), wrong_mm=[round(float(v) * 1e3) for v in np.ptp(scene.clouds[wrong], axis=0)])
            trial = Standing(arm, scene, target, q)
            if np.linalg.norm(np.asarray(trial.demo.world.poses(), float)[:, :3] - scene.poses[:, :3], axis=1).max() > .002:
                rows.append(dict(about, result='the pile moves'))
                continue
            if 'open' not in kind and not kind.startswith('just'):
                if not shut_and_lift(arm, trial, lift):
                    rows.append(dict(about, result='cannot lift'))
                    continue
                held = {int(body) - 1 for _, body, *_ in trial.demo.world.current_arm_contacts()}
                rise = float(trial.demo.world.poses()[wrong][2] - scene.poses[wrong][2])
                if wrong not in held or lift and rise < .4 * lift or (target not in held if 'both' in kind else target in held):
                    rows.append(dict(about, result='does not hold it'))
                    continue
            start, poses = np.asarray(trial.demo.recorder.q[-1], float), np.asarray(trial.demo.world.poses(), float)
            now, hand, tick = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls), arm.site(start), len(trial.demo.recorder.requested)
            pixels, share = turning.in_view(arm, now, target, start, poses)
            out = not kind.startswith('just')
            tries, going = answers(arm, Moment(trial), Slot(), hand, False, 3, out)
            last = tries[-1] if tries else dict(success=False, why='nothing tried')
            if not last['success']:
                rows.append(dict(about, result='planner fails: ' + str(last.get('why'))[:60]))
                continue
            fits, chosen = right_at(arm, now, target, hand, start, going.level), np.asarray(last['grasp'], float)
            off = hand[:3] - chosen[:3]
            row = dict(about, result='works', pixels=pixels, rose_mm=last.get('rose_mm'), off=dict(beside_mm=round(float(np.linalg.norm(off[:2])) * 1e3, 1), high_mm=round(float(off[2]) * 1e3, 1), roll_deg=round(math.degrees(last['grasp_joints'][4] - start[4]), 1)))
            label = f'{state}-wrong{args.seed}-{len(rows)}'
            extra = dict(state_repeats=True, policy_plan_rad=None, attempt=label, source_state='wrong piece', made='wrong piece: ' + kind, moment='other piece', same_state=dict(id=label), flow='arrived', side=dict(id=label, place=kind, way='out' if out else 'stand', off=row['off'], wrong=int(wrong), lift_mm=about['lift_mm'],
                         rose_mm=row['rose_mm'], piece=int(target), source=f'{name}/none', own=None), hemmed=dict(limits=going.level, firm=False, shift_mm=last['shift_mm'], held=None),
                         right_grasps=[[*np.round(np.r_[site, quat], 5).tolist(), round(math.degrees(way), 1)] for site, quat, way in fits],
                         **(dict(peeled=dict(round=known_state['round'], moved=known_state['moved'], place=known_state['place']), beside=known_state['beside']) if known_state else {}))
            row['saved'] = keep_correction(types.SimpleNamespace(data=args.data, corrections=args.out / 'all'), dict(name=label, recording=f'{name}/none', late=None, weights=elsewhere.MADE_BY),
                                           types.SimpleNamespace(doc=dict(whole, command=dict(phrase='grasp', target_index=target, goal_xy=None))), dict(decision=0, tick=tick, tries=tries, kind=last['kind']), going,
                                           at_frames(going.recorder.requested, tick - 1, 50), tick, target, extra)
            rows.append(row)
    except Exception as error:
        rows.append(dict(result=f'{type(error).__name__}: {error}'[:300], trace=traceback.format_exc()))
    seconds = round(time.process_time() - began, 1)
    (args.out / 'states' / f'{state}-{args.seed}.json').write_text(json.dumps(dict(pile=name, state=state, rows=rows, seconds=seconds), default=float, indent=1))
    return state, sum('saved' in row for row in rows), 'of', len(rows), dict(Counter(f"{row.get('place', '')}: {row['result'][:44]}" for row in rows)), round(seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='+', required=True)
    parser.add_argument('--piles', type=int, default=10 ** 6)
    parser.add_argument('--each', type=int, default=4)
    parser.add_argument('--processes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--states', type=Path, help='folder of scenes by lay_beside.py: the hand has shut on the like piece beside the told one, or on both')
    args = parser.parse_args()
    for name in ('states', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    names, hashes = reserved_piles(args.data)
    everything = {path.name for path in (args.data / 'piles').glob('pile_*')}
    banned = names | {name for name in everything if int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0} | evaluation_piles(args.data) | guard_piles(args.data) | set().union(*(path.read_text().split() for path in args.not_piles))
    piles = [path.parent for path in sorted((args.data / 'piles').glob('pile_*/pile.json')) if path.parent.name not in banned]
    piles = [folder.name for folder in piles if 40 <= len(json.loads((folder / 'pile.json').read_text())['plan']) <= 170 and planner_sha(folder / 'pile.json') not in hashes]
    order = np.random.default_rng([args.seed, 7])
    if args.states:
        piles = [path.stem for path in sorted(args.states.glob('*.npz')) if path.stem.split('-')[0] not in banned]
    todo = [name for name in (piles[i] for i in order.permutation(len(piles))) if not (args.out / 'states' / f'{name}-{args.seed}.json').exists()][:args.piles]
    print(len(piles), 'piles;', len(todo), 'to do', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=2) as pool:
        for row in pool.imap_unordered(one_pile, [(args, name) for name in todo], chunksize=1):
            print(*row, flush=True)


if __name__ == '__main__':
    main()
