"""Scenes on the way down: the hand is 15 to 50 mm over the grasp, jaws open, but on its way to the wrong place, so that going straight down it would come to stand on another piece. That is how most whole grasps from rest fail
(30 Dec: in 81 of 116 the hand presses on a piece, mostly a neighbour, with its order 20 mm lower); at this height there is still a free way. The planner's answer goes over to the right place, down and closes.

usage: down_scenes.py DATA OUT --not-piles FILE [--pieces 40 170] [--processes 3] [--seed 1] [--count N]     goes on where it stopped; OUT/states/NAME.json and OUT/all/trajectories; largest class (80 and more) first

One scene a pile, from a recording's own piece; up to four answers, all at the same height:
right         over the right place
down beside   8 to 25 mm beside, on the side where the hand meets another piece if it goes straight down; in half of the scenes the wrist is 15 to 40 degrees off as well, the other way than in "down turned"
down turned   over the right place, the wrist 15 to 40 degrees off either way
other piece   exactly the hand of "down beside", but told a piece near it that can be gripped too: same picture, another answer
The hand gets there from above, stands 0.2 to 0.8 s and is then asked; planner answers with the turn on the way (Sinking). Kept as in side_scenes.py: the piece in view, nothing touched; what is beside goes 6 mm sideways or more.
"""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
import traceback
import zlib

import side_scenes as side  # First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.demo_recorder import DT

turning = side.turning
HIGH, BESIDE, TURNED, LOW, ABOVE, ENOUGH_S = (.015, .050), (.008, .025), (15., 40.), (.002, .008), .022, 3.5 * float(os.environ.get('TRY_SECONDS', 200))


def travel(arm, trial, goal, over):
    """Up, over the pile and down to the joints ``goal`` from ``ABOVE`` over them."""
    now = np.asarray(trial.demo.recorder.request, float).copy()
    points, up = [now], max(0., over - arm.site(now)[2])
    if (raised := grasping.move_hand(arm, now, [0., 0., up])) is not None:
        points.append(np.r_[raised, goal[5]])
    if (above := grasping.move_hand(arm, goal, [0., 0., ABOVE])) is not None:
        points.append(np.r_[above, goal[5]])
    for a, b in zip(points, [*points[1:], goal]):
        ticks = max(100, round(np.abs(b - a).max() * 1.5 / side.SPEED / DT))
        for k in range(1, ticks + 1):
            u = k / ticks
            trial._tick(a + (b - a) * u * u * (3 - 2 * u))


def moved(arm, grasp, jaw, way, high):
    found = grasping.move_hand(arm, np.r_[grasp['at'], jaw], [*way, high])
    return None if found is None else np.r_[found, jaw]


def blocked(arm, obstacles, grasp, jaw, way):
    """Whether a hand that goes straight down at ``way`` beside the grasp meets another piece."""
    for low in LOW:
        q = moved(arm, grasp, jaw, way, low)
        if q is not None and arm.hits(q, obstacles.others):
            return True
    return False


def with_turn(arm, obstacles, q, high, limits, degrees):
    """The hand ``q`` with its wrist turned by ``degrees``, if it is free there and still meets another piece going straight down; or None."""
    turned = q.copy()
    turned[4] += math.radians(degrees)
    if not limits[4, 0] + .05 < turned[4] < limits[4, 1] - .05 or not side.free(arm, obstacles, turned):
        return None
    for low in LOW:
        down = grasping.move_hand(arm, turned, [0., 0., low - high])
        if down is not None and arm.hits(np.r_[down, turned[5]], obstacles.others):
            return turned
    return None


def hands(arm, scene, target, obstacles, grasp, jaw, draw, limits, also=None):
    """``[(name, joints, level vector)]`` and the height, or None. ``also``: another generator, from which half of the hands beside get a wrong turn too, against that of "down turned"."""
    for high in (draw.uniform(*HIGH), draw.uniform(.025, HIGH[1]), draw.uniform(.035, HIGH[1]), HIGH[1]):
        right = moved(arm, grasp, jaw, np.zeros(2), high)
        if right is None or not side.free(arm, obstacles, right):
            continue
        found = []
        for angle in draw.permutation(16) * math.pi / 8 + draw.uniform(0, math.pi / 8):
            way = np.array([math.cos(angle), math.sin(angle)]) * draw.uniform(*BESIDE)
            q = moved(arm, grasp, jaw, way, high)
            if q is None or not side.free(arm, obstacles, q) or not blocked(arm, obstacles, grasp, jaw, way):
                continue
            nearest, _ = side.right_grasp(arm, scene, target, q)
            if nearest is not None and BESIDE[0] <= np.linalg.norm(side.beside(arm, q, nearest)[0]) <= BESIDE[1] + .003:
                found.append(('down beside', q, way))
                break
        sign = draw.choice([-1., 1.], p=None if also is None else [.65, .35])  # Turned the first way, fewer hands are free or answers pass: with even odds 44 against 60 were usable.
        for some in (sign, -sign):
            q = right.copy()
            q[4] += some * math.radians(draw.uniform(*TURNED))
            if limits[4, 0] + .05 < q[4] < limits[4, 1] - .05 and side.free(arm, obstacles, q):
                found.append(('down turned', q, np.zeros(2)))
                sign = some
                break
        if also is not None and found and found[0][0] == 'down beside' and also.random() < .5:
            for some in (-sign, sign):
                q = with_turn(arm, obstacles, found[0][1], high, limits, some * also.uniform(*TURNED))
                if q is not None:
                    found[0] = ('down beside', q, found[0][2])
                    break
        if found:
            return [('right', right, np.zeros(2)), *found], high
    return None


def others_near(arm, scene, target, joints, most=4):
    """Pieces near the hand that it could be told instead, with a fitting grasp at most 40 mm beside it."""
    hand = arm.site(joints)[:3]
    gaps = {i: float(np.linalg.norm(cloud - hand, axis=1).min()) for i, cloud in enumerate(scene.clouds) if i != target}
    for i in sorted(gaps, key=gaps.get)[:most]:
        if gaps[i] < .065:
            grasp, _ = side.right_grasp(arm, scene, i, joints)
            if grasp is not None and np.linalg.norm(side.beside(arm, joints, grasp)[0]) < .04:
                yield i


def scene_of(args, arm, job):
    draw, began = np.random.default_rng(zlib.crc32(job['name'].encode())), time.time()
    trajectory, trial = turning.episode(args, arm, job)
    moment, slot, target = turning.Moment(trial), turning.Slot(), trial.demo.target
    joints, poses = np.asarray(trial.demo.recorder.q[-1], float), np.asarray(trial.demo.world.poses(), float)
    scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
    grasp, obstacles = side.right_grasp(arm, scene, target, joints)
    if grasp is None:
        return [dict(result='no grasp fits')], {}
    jaw = max(float(joints[5]), grasp['opened'])
    also = None if job.get('plain') else np.random.default_rng(zlib.crc32(f"{job['name']} turned too".encode()))
    if (chosen := hands(arm, scene, target, obstacles, grasp, jaw, draw, trial.limits, also)) is None:
        return [dict(result='no free hand at any height')], {}
    places, high = chosen
    over, stands, rows = float(grasp['site'][2] + high + ABOVE), {name: 6 + int(draw.integers(0, 18)) for name, *_ in places}, []

    def ask(trial, trajectory, job, name, goal, way, target, stands, number):
        travel(arm, trial, goal, over)
        turning.stand(trial, stands)
        start, world = np.asarray(trial.demo.recorder.q[-1], float), trial.demo.world
        now = planner.Scene(trial.demo.scene.parts, np.asarray(world.poses(), float), trial.demo.scene.walls)
        nearest, _ = side.right_grasp(arm, now, target, start)
        about = dict(place=name, piece=int(target), height_mm=round(high * 1e3, 1))
        if nearest is None:
            return dict(about, result='no grasp fits')
        level, above = side.beside(arm, start, nearest)
        gap = float(np.linalg.norm(level))
        about.update(beside_mm=round(gap * 1e3, 1), high_mm=round(above * 1e3, 1), stood=stands)
        if name == 'right' and gap > .005 or name == 'down beside' and gap < side.GOES:
            return dict(about, result='does not stand as meant')
        mark = dict(id=job['name'], place=name, way='down', shift_mm=[round(float(v) * 1e3, 1) for v in way], source=job['recording'], piece=int(target), same_hand=name == 'other piece', own=None, high_mm=about['high_mm'], **job.get('mark', {}))
        return turning.answer(args, arm, trial, trajectory, dict(job, turned=None, side=mark), f"{job['name']}-{number}", about)

    for number, (name, goal, way) in enumerate(places, 1):
        if time.time() - began > ENOUGH_S or rows and 'planner fails' in rows[0]['result'] and len(rows) > 1 and not rows[1].get('saved'):
            break
        rows.append(ask(slot.begin(moment), trajectory, job, name, goal, way, target, stands[name], number))
    beside = next(((goal, way) for name, goal, way in places if name == 'down beside'), None)
    if beside and any(row['place'] == 'down beside' and row.get('saved') for row in rows) and time.time() - began < ENOUGH_S:
        for number, other in enumerate(others_near(arm, scene, target, beside[0]), 4):  # Until one has a usable answer.
            again = dict(job, target=int(other))
            changed, trial = turning.episode(args, arm, again)
            rows.append(ask(trial, changed, again, 'other piece', *beside, int(other), stands['down beside'], number))
            if rows[-1].get('saved') or number == 6 or time.time() - began > ENOUGH_S:
                break
    return rows, {}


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
        job = turning.any_piece(args, arm, job)
        rows, more = ([dict(result='no moment')], {}) if job.get('none') else scene_of(args, arm, job)
    except Exception as error:
        rows = [dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc())]
    path.write_text(json.dumps(dict(job, **more, target=job.get('target', -1), rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
    return job['name'], [f"{row.get('place', '')}: {row['result']}" for row in rows], round(time.time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, required=True)
    parser.add_argument('--pieces', type=int, nargs=2, default=(40, 170))
    parser.add_argument('--processes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=10 ** 6)
    parser.add_argument('--panel', action='store_true', help='guard piles only, for measuring; never for training')
    args = parser.parse_args()
    vars(args).update(attempts=[], taught_piles=None, near=True, from_mm=(4., 40.), three=True, two=False, small=False, alone=False, sinking=True, hands_three=True, evaluation=args.panel, used=None, further_pieces=0, moments=1,
                      corrections=args.out / 'all')
    for name in ('states', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    size = {}
    todo = side.jobs(argparse.Namespace(**dict(vars(args), count=10 ** 6)))
    for job in todo:
        pile = job['recording'].split('/')[0]
        size.setdefault(pile, len(json.loads((args.data / 'piles' / pile / 'pile.json').read_text())['plan']))
        job['name'] = job['name'].replace('-side', '-down')
    seen = {}
    for job in todo:  # Every pile once before any gets its second try, large ones first.
        pile = job['recording'].split('/')[0]
        job['turn'] = seen[pile] = seen.get(pile, -1) + 1
    todo = sorted(todo, key=lambda job: (job.pop('turn'), size[job['recording'].split('/')[0]] < 80))[:args.count]
    todo = [job for job in todo if not (args.out / 'states' / f"{job['name']}.json").exists()]
    begun = {json.loads(path.read_text())['correction']['side']['id'] for path in (args.out / 'all/trajectories').glob('*/traj_*/trajectory.json')}
    for job in todo:
        job['plain'] = job['name'] in begun  # Broken off after its first answers, which may be from before hands beside were turned too: goes on with the same hands.
    print(len(todo), 'to do on', len(size), 'piles', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words, seconds in pool.imap_unordered(check, [(args, job) for job in todo], chunksize=1):
            print(name, seconds, 's', words, flush=True)


if __name__ == '__main__':
    main()
