"""Grasps with a leaning hand, where the picture shows why: told pieces that no hand within 10 degrees of upright can grip, but one that leans 10 to 45 degrees can. Such grasps fail more often (30 Dec: 37% against 58% successes).

usage: tilt_scenes.py DATA OUT --piles FILE [--pieces 40 170] [--each 2] [--look-s 90] [--processes 4] [--seed 1]     goes on where it stopped; OUT/looks/PILE.json, OUT/states/NAME.json, OUT/all/trajectories

look    a pile as its recordings begin: every piece in reach, those that lean 10 to 45 degrees in the arm's plane first, by all grasps of ``nearest_grasps``. Needed is a lean if no grasp under UPRIGHT fits (fingers, arm, camera),
        near or wide, on any side; then the least lean that fits decides. Up to ``--each`` pieces, 20 degrees and more first.
answers for each such piece the whole grasp "from rest", and as in down_scenes.py (a model fails before the closing, on its way to the leaning pose):
        on the way   one start, 30 to 55 or 60 to 85 per cent of the way from rest to over the piece, 1.5 s and more before the closing
        roll off     35 to 90 mm over the right place, the lean begun, the wrist 6 to 20 degrees off in the roll and turned at once; in 40 per cent of the scenes to both sides
        lean begun   or for the second one: the same hand with the roll right, leaning 40 to 70 per cent of what it must
        down beside  or instead of it 8 to 25 mm beside, in half of these scenes the wrist 15 to 40 degrees off as well
        other piece  the hand of "down beside", told another piece
        Marks: lean_deg planned, with_piece: whether the hand leans as the piece does.
Only an answer that succeeds in the simulator is kept, by the usual rules of turn_data.answer.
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

import down_scenes as down  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

import look_first_replan as looking
import side_scenes as side
import turn_data as turning
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as grasping
from so101.trajectory_data import load_trajectory

UPRIGHT, STEEP, MOST, OPEN = math.radians(10), math.radians(20), math.radians(45), .3
ABOVE = .045, .09  # Metres over the grasp. Lower down the wrist would have to lean within a second, which the training's limit for abrupt answers refuses; an upright hand is also free only farther up beside high neighbours.
FITTING, RIGHT, ANSWER = turning.fitting, side.right_grasp, turning.answer


def answer(args, arm, trial, trajectory, job, name, more):
    """From rest and on the way there the piece need not be in the wrist's picture; answers that turn before it is are left out afterwards (tilt_harvest.py)."""
    if job['side']['place'] not in ('from rest', 'on the way'):
        return ANSWER(args, arm, trial, trajectory, job, name, more)
    kept = turning.SEEN, turning.INSIDE, turning.TIE, turning.OFF_LEAST
    turning.SEEN, turning.INSIDE, turning.TIE, turning.OFF_LEAST = 0, 0., -math.inf, math.inf  # The arm swings round, and the hand with it: turns seen from above mean nothing yet.
    try:
        turning.grasp = look_first
        return ANSWER(args, arm, trial, trajectory, job, name, more)
    finally:
        turning.grasp = GRASP
        turning.SEEN, turning.INSIDE, turning.TIE, turning.OFF_LEAST = kept


turning.answer = answer
GRASP = turning.grasp


def look_first(arm, slot, moment, hand, make):
    """In the place of ``turn_data.grasp`` for hands far off: look_first_replan.py's way, that turns the wrist only once the camera has the piece. Of 85 plain answers from there 42 had turned before."""
    demo_recorder.ATTEMPT_LIMIT, tries, skip = min(turning.TRY_S, turning.LIMITED), [], []
    for _ in range(3):
        trial = slot.begin(moment)
        demo = trial.demo
        told, off = looking.told_point(f"{demo.target} {np.round(hand, 5).tolist()}", demo.scene, demo.target)
        going = looking.LookFirst(trial, told, looking.Eye(demo.arm, demo.scene, demo.target))
        report = going.run('as recorded', skip)
        report.update(kind='look twice' if len(going.story['looks']) > 1 else 'look first', look=going.story, told_off_mm=off)
        tries.append(report)
        if report['success'] or report.get('no_plan'):
            break
        skip.append(np.asarray(report['grasp'], float))
    demo_recorder.ATTEMPT_LIMIT = turning.PATIENT_S
    if not tries[-1]['success']:  # Nothing free to look from, or half hidden (5 of 6): the plain way, which is kept if it turns little before the piece is seen.
        return GRASP(arm, slot, moment, hand, make)
    return tries, going


def over(arm, scene, target, joints):
    """These joints, or if the hand is over 10 cm away those of a hand over the piece: the arm leans the hand in its own plane, so what fits must be asked from there."""
    centre = scene.centre(target)
    if np.linalg.norm(arm.site(joints)[:2] - centre[:2]) < .1:
        return np.asarray(joints, float)
    found = arm.ik([*centre[:2], max(centre[2], planner.TABLE_Z) + .03], 0., arm.home)
    return np.asarray(joints, float) if found is None else np.r_[found, joints[5]]


turning.fitting = lambda arm, scene, target, hand, joints: FITTING(arm, scene, target, hand if (near := over(arm, scene, target, joints)) is joints else arm.site(near), near)
side.right_grasp = lambda arm, scene, target, joints: RIGHT(arm, scene, target, over(arm, scene, target, joints))


def needed(arm, scene, target, joints, until):
    """The fitting grasp with the least lean, 10 to 45 degrees, if no upright one fits; else None."""
    obstacles, joints = grasping.Obstacles(scene, target), over(arm, scene, target, joints)
    options = grasping.nearest_grasps(arm, scene, target, arm.site(joints), joints)
    leaning = None
    upright = [option for option in options if abs(option[5]) < UPRIGHT]
    if any(time.time() > until or grasping.fit(arm, obstacles, option, joints) is not None for option in upright[:3]):  # Most open pieces.
        return None
    for option in sorted((option for option in options if UPRIGHT <= abs(option[5]) <= MOST + 1e-6), key=lambda option: abs(option[5])):
        if time.time() > until:
            return None
        if (leaning := grasping.fit(arm, obstacles, option, joints)) is not None:
            break
    if leaning is None:
        return None
    if any(time.time() > until or grasping.fit(arm, obstacles, option, joints) is not None for option in upright[3:]):
        return None
    return leaning


def leans(arm, scene, joints, i):
    """How far piece ``i`` leans in the arm's plane at it, radians."""
    seed = np.asarray(joints, float).copy()
    seed[0] = math.atan2(*scene.centre(i)[1::-1])
    seed[3] -= .1
    piece = planner.rotation(scene.poses[i][3:])
    k = int(np.abs(piece[2]).argmax())
    up = piece[:, k] * np.sign(piece[2, k])
    bend = arm.bend(seed)
    return math.atan2(bend @ np.cross([0., 0., 1.], up), up[2])


def look(args, arm, pile, recording):
    trajectory = load_trajectory(args.data / 'trajectories' / recording)
    joints, poses = trajectory['joint_positions_rad'][0].astype(float), trajectory['body_poses_xyz_wxyz'][0].astype(float)
    scene = planner.Scene(trajectory.pile.part_bytes, poses, trajectory.static_boxes)
    draw = np.random.default_rng(zlib.crc32(f'{pile} {args.seed}'.encode()))
    lean = [leans(arm, scene, joints, i) for i in range(len(scene.clouds))]
    points, owner = np.vstack(scene.clouds), np.repeat(np.arange(len(scene.clouds)), [len(cloud) for cloud in scene.clouds])
    flat = cKDTree(points[:, :2])

    def is_open(i):
        """Whether ``OPEN`` of the piece's surface has nothing of another piece above it; without that no hand fits."""
        cloud = scene.clouds[i][::3]
        return np.mean([not np.any((owner[near] != i) & (points[near, 2] > point[2] + .003)) for point, near in zip(cloud, flat.query_ball_point(cloud[:, :2], .004))]) >= OPEN
    order = [int(i) for i in draw.permutation(len(lean)) if turning.in_reach(scene.centre(i)) and is_open(i)]
    order.sort(key=lambda i: not UPRIGHT <= abs(lean[i]) <= MOST)
    until, found, looked = time.time() + args.look_s, [], 0
    for i in order:
        if time.time() > until or sum(row['steep'] for row in found) >= args.each:
            break
        looked += 1
        grasp = needed(arm, scene, i, joints, until)
        if grasp is not None:
            found.append(dict(target=i, lean_deg=round(math.degrees(grasp['pitch']), 1), steep=abs(grasp['pitch']) >= STEEP, with_piece=abs(grasp['pitch'] - lean[i]) < math.radians(5)))
    return dict(pile=pile, recording=recording, pieces=len(lean), looked=looked, in_reach=len(order), found=found)


def upright_hands(arm, scene, target, obstacles, grasp, jaw, draw, limits, also=None):
    """In the place of ``down_scenes.hands``: the hand hangs upright, while the grasp leans."""
    for share, high in [(share, high) for share in (draw.uniform(.4, .7), .7, .85) for high in (*draw.uniform(*ABOVE, 3), ABOVE[0], .035)]:  # A hand that still leans too little. An upright one so close would have to lean within a second, which the training's limit for abrupt answers refused in all of 5; "on the way" has those.
        def hand(way):
            q = arm.ik(np.asarray(grasp['site'], float) + [*way, high], grasp['heading'], np.r_[grasp['at'], 0.], share * grasp['pitch'])
            return None if q is None or not side.free(arm, obstacles, np.r_[q, jaw]) else np.r_[q, jaw]
        found, over = [], hand(np.zeros(2))
        if over is None:
            continue
        for angle in draw.permutation(16) * math.pi / 8 + draw.uniform(0, math.pi / 8):
            way = np.array([math.cos(angle), math.sin(angle)]) * draw.uniform(*down.BESIDE)
            if (q := hand(way)) is None:
                continue
            if draw.random() < .5:
                turned = q.copy()
                turned[4] += draw.choice([-1., 1.]) * math.radians(draw.uniform(*down.TURNED))
                q = turned if limits[4, 0] + .05 < turned[4] < limits[4, 1] - .05 and side.free(arm, obstacles, turned) else q
            nearest, _ = side.right_grasp(arm, scene, target, q)
            if nearest is not None and side.GOES <= np.linalg.norm(side.beside(arm, q, nearest)[0]) <= down.BESIDE[1] + .01:
                found.append(('down beside', q, way))
                break
        for low, most in ((.3, .55), (.6, .85)):
            way = arm.home + draw.uniform(low, most) * (over - arm.home)
            way[5] = jaw
            if side.free(arm, obstacles, way):
                found.append(('on the way', way, np.zeros(2)))
        rolled = []
        for sign in draw.permutation([-1., 1.]):
            turned = over.copy()
            turned[4] += sign * math.radians(draw.uniform(6., 20.))
            if limits[4, 0] + .05 < turned[4] < limits[4, 1] - .05 and side.free(arm, obstacles, turned):
                rolled.append(('roll off', turned, np.zeros(2)))
        far = [row for row in found if row[0] == 'on the way']
        far = [far[draw.integers(len(far))]] if far else []
        near = [row for row in found if row[0] == 'down beside'] if draw.random() < .5 else []
        near = near or [('lean begun', over, np.zeros(2))]
        return [*far, *(rolled if draw.random() < .4 else rolled[:1] + near)], high  # At most four answers are used of one piece, the whole from rest among them.
    return None


def from_rest(args, arm, job):
    trajectory, trial = turning.episode(args, arm, job)
    mark = dict(id=job['name'], place='from rest', way='rest', shift_mm=[0., 0.], source=job['recording'], piece=int(job['target']), same_hand=False, own=None, **job['mark'])
    return turning.answer(args, arm, trial, trajectory, dict(job, turned=None, side=mark), f"{job['name']}-0", dict(place='from rest', piece=int(job['target'])))


def check(job):
    args, pile, recording, steep = job
    began, said = time.time(), []
    down.hands = upright_hands
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = turning.PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm, path = planner.Arm(str(args.data / 'robot' / ROBOT)), args.out / 'looks' / f'{pile}.json'
        if not path.exists():
            path.write_text(json.dumps(look(args, arm, pile, recording)))
        seen = json.loads(path.read_text())
        said.append(f"looked at {seen['looked']} of {seen['in_reach']}: {[row['lean_deg'] for row in seen['found']]}")
        for row in [row for row in seen['found'] if row['steep']][:args.each] if steep else [row for row in seen['found'] if not row['steep']][:1]:
            name = f"{pile}-tilt{args.seed}-{row['target']}"
            path = args.out / 'states' / f'{name}.json'
            if path.exists():
                continue
            job, rows = dict(what='W', hold=0, source='recording', name=name, recording=seen['recording'], target=row['target'], late=dict(phase='approach', offset_s=0., occurrence=0),
                             mark=dict(lean_deg=row['lean_deg'], with_piece=row['with_piece'])), []
            for part in (from_rest, lambda *words: down.scene_of(*words)[0]):
                try:
                    found = part(args, arm, dict(job))
                    rows += found if isinstance(found, list) else [found]
                except Exception as error:
                    rows.append(dict(result=f'{type(error).__name__}: {error}'[:200], trace=traceback.format_exc()))
                if 'planner fails' in rows[-1]['result']:
                    break  # After a failure from rest the nearer starts nearly always fail too (in 10 of 10 scenes), often after minutes.
            path.write_text(json.dumps(dict(job, rows=rows, seconds=round(time.time() - began, 1)), default=float, indent=1))
            said.append([row['lean_deg'], *(f"{one.get('place', '')}: {one['result']}" for one in rows)])
    except Exception as error:
        said.append(f'{type(error).__name__}: {error} {traceback.format_exc()[-300:]}')
    return pile, said, round(time.time() - began)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--piles', type=Path, required=True)
    parser.add_argument('--pieces', type=int, nargs=2, default=(40, 170))
    parser.add_argument('--each', type=int, default=2)
    parser.add_argument('--look-s', type=float, default=150.)
    parser.add_argument('--processes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--count', type=int, default=10 ** 6)
    args = parser.parse_args()
    vars(args).update(three=True, two=False, small=False, alone=False, sinking=True, evaluation=False, corrections=args.out / 'all')
    for name in ('states', 'looks', 'all/trajectories'):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    demo_recorder.engine(wheels=args.data / 'engine')
    todo = []
    for pile in args.piles.read_text().split():
        size = len(json.loads((args.data / 'piles' / pile / 'pile.json').read_text())['plan'])
        if not args.pieces[0] <= size <= args.pieces[1]:
            continue
        for path in sorted((args.data / 'trajectories' / pile).glob('traj_*/trajectory.json')):
            doc = json.loads(path.read_bytes())
            if doc['command']['phrase'] in ('grasp', 'place') and doc['success'] and not doc['sft_exclusion'] and 'engine' in doc:
                todo.append((args, pile, f'{pile}/{path.parent.name}', size))
                break
    order = [todo[k] for k in np.random.default_rng(args.seed).permutation(len(todo))][:args.count]
    small, large = ([job for job in order if (job[3] < 80) == few] for few in (True, False))
    todo = [job[:3] for pair in zip(small, large) for job in pair] + [job[:3] for job in (small[len(large):] or large[len(small):])]  # Both sizes in turns, so that a run broken off has half of each.
    print(len(todo), 'piles', flush=True)
    todo = [(*job, steep) for steep in ((False, True) if os.environ.get('LESS_FIRST') == '1' else (True, False)) for job in todo]  # Leans of 20 degrees and more are rarer: first those of every pile, then one piece each with less.
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for pile, said, seconds in pool.imap_unordered(check, todo, chunksize=1):
            print(pile, seconds, 's', said, flush=True)


if __name__ == '__main__':
    main()
