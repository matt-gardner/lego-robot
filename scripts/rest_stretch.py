"""Answers for the policy's own way from rest: hands that are off in turn AND place, each with twins in which only the piece lies differently.

usage: rest_stretch.py DATA OUT --looks FROM_REST.json --attempts FOLDER ... [--processes 5] [--first N]

FROM_REST.json from from_rest.py tells how each hand stood. Of every attempt: up to three decisions with the hand 20 to 80 mm from the nearest fitting grasp, over 15 degrees and over 10 mm level
off, clearly different from each other ("near"), and one at 100 to 250 mm whose PLAN is off by as much ("far"). The arm does the same to the bit until the decision; the piece lies
as it was    the hand must turn and move
right        turned so that the hand's turn is right to 4 degrees: only the place is missing
opposite     turned so that the hand must turn as far the other way
Everything else as in turn_data.py: only answers that turn the least way, with the piece in view (not asked of "far"), that pass the unchanged checks. A scene counts if "right" and one of the others worked (publishing decides).
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import time
import traceback
import zlib

from planner_takeover import PATIENT_S, read_attempts  # First: sets thread counts before numpy.
import numpy as np
from scipy.spatial import cKDTree

from collect_trajectories import ROBOT, reserved_piles
from from_rest import Judge
from other_targets import evaluation_piles, in_reach
import place_error
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.correction_selection import SAME_HAND, near
from so101.demo_recorder import DT
from so101.policy_trial import start_tick
from so101.trajectory_data import load_trajectory
import turn_data
from turn_data import SEEN, STILL, answer, closing_way, episode, fitting, is_square, lies_free, signed

LIES = ('as it was', 'right', 'opposite')
CROWDED, TOUCHING, BLOCK = .010, .0015, 5  # Metres to the nearest other piece or wall that count as crowded, and that count as touching; most pieces that turn together.


def lies_to_try(needed, number, draw):
    """Angles in degrees for the lie, the wanted one first. In a crowd there may only be room for a neighbouring one, or for the piece the other way round, which the jaws grip alike."""
    if number == 1:
        near_by = [-needed + d for d in (draw, 0., 4., -4., 7., -7.)]
    else:
        near_by = [-share * needed + (draw if share == 2. else 0.) for share in (2., 1.7, 2.3, 1.45, 2.6)]
    return near_by + [angle + 180. for angle in near_by]


def crowded_piece(args, arm, job):
    """The job with a crowded piece as target at its moment, one from which the hand stands 20 to 80 mm (or 100 to 250) away and off in turn and place; or None."""
    trajectory = load_trajectory(args.data / 'trajectories' / job['recording'])
    with np.load(job['motion'], allow_pickle=False) as file:
        k = int(np.argmin(np.abs(np.rint(file['time_s'] / DT) - job['tick'])))
        joints, poses = file['joint_positions_rad'][k].astype(float), file['body_poses_xyz_wxyz'][k].astype(float)
        if np.abs(poses - file['body_poses_xyz_wxyz'][0]).max() > 2e-4:
            return None  # Something has been moved.
    scene, hand = planner.Scene(trajectory.pile.part_bytes, poses, trajectory.static_boxes), arm.site(joints)
    found = []
    for i, cloud in enumerate(scene.clouds):
        centre = scene.centre(i)
        if not .015 < np.linalg.norm(centre - hand[:3]) < .26 or not in_reach(centre) or cKDTree(scene.others(i)).query(cloud)[0].min() > CROWDED:
            continue
        at = Judge(trajectory, i)(poses, joints)
        if at and abs(at['turn']) > 15 and at['level'] > 10 and (band := 'near' if 20 <= at['away'] < 80 else 'far' if 100 <= at['away'] < 250 else None):
            found.append(dict(job, target=int(i), band=band, gap_mm=round(float(cKDTree(scene.others(i)).query(cloud)[0].min()) * 1e3, 2), name=f"{job['name']}-c{i}"))
    if not found:
        return None
    draw = np.random.default_rng(zlib.crc32(job['name'].encode()))
    wanted = [row for row in found if row['band'] == ('far' if draw.random() < 1 / 3 else 'near')] or found
    tight = [row for row in wanted if row['gap_mm'] < 1.5]
    wanted = tight if tight and draw.random() < .7 else wanted
    return wanted[draw.integers(len(wanted))]


def layout(trajectory, target, needed, draw):
    """``(pieces that turn with the target, {lie number: angle})`` with room for both turned lies: the piece alone if that will do, else together with those that touch it and those they would
    hit, at most ``BLOCK`` pieces in all; or the piece alone in the lies for which there is room."""
    poses = np.asarray(trajectory['body_poses_xyz_wxyz'][0], float)
    parts, walls = trajectory.pile.part_bytes, trajectory.static_boxes
    scene = planner.Scene(parts, poses, walls)
    middle, own = scene.centre(target)[:2], cKDTree(scene.clouds[target])

    def hit(block, angle):
        moved = poses
        for i in (target, *block):
            moved = turn_data.turned_poses(moved, i, middle, math.radians(angle))
        return turn_data.in_the_way(planner.Scene(parts, moved, walls), target, block)

    on_table = scene.clouds[target][:, 2].min() < planner.TABLE_Z + .001
    alone = {number: next((a for a in lies_to_try(needed, number, draw[number]) if not hit([], a)), None) for number in (1, 2)} if on_table else {}
    if on_table and None not in alone.values():
        return [], alone
    touching = [i for i, cloud in enumerate(scene.clouds) if i != target and own.query(cloud)[0].min() < TOUCHING]
    raised = [i for i, cloud in enumerate(scene.clouds) if cloud[:, 2].min() > planner.TABLE_Z + .001]

    def with_what_lies_on_it(block):
        """Pieces off the table that touch the block come along, as they may rest on it."""
        for i in raised:
            if i != target and i not in block and any(cKDTree(scene.clouds[k]).query(scene.clouds[i])[0].min() < TOUCHING for k in (target, *block)):
                return with_what_lies_on_it([*block, i])
        return block

    for a in lies_to_try(needed, 1, draw[1]):
        for b in lies_to_try(needed, 2, draw[2]):
            block = with_what_lies_on_it(list(touching))
            while len(block) < BLOCK:
                more = {*hit(block, a), *hit(block, b)}
                if not more:
                    return sorted(block), {1: a, 2: b}
                if -1 in more:
                    break
                block = with_what_lies_on_it([*block, *sorted(more)])
    return [], {number: a for number, a in alone.items() if a is not None}


def scene_of(args, arm, job):
    rows, first = [], None
    draw = np.random.default_rng(zlib.crc32(job['name'].encode())).uniform(-4, 4, 3)
    if args.crowded:  # How much there is to turn is needed first, as every lie of a scene names the same block.
        trajectory, trial = episode(args, arm, job)
        joints, scene = np.asarray(trial.demo.recorder.q[-1], float), planner.Scene(trial.demo.scene.parts, np.asarray(trial.demo.world.poses(), float), trial.demo.scene.walls)
        now, target = closing_way(planner.rotation(arm.site(joints)[3:])), trial.demo.target
        ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, arm.site(joints), joints)]
        if not ways:
            return [dict(lie=LIES[0], band=job['band'], result='no grasp fits')]
        block, angles = layout(trajectory, target, math.degrees(min(ways, key=abs)), draw)
        if not angles:
            return [dict(lie=LIES[0], band=job['band'], result='no room for any other lie')]
        job['together'] = block
    for number, lie in enumerate(LIES):
        if number and args.crowded and number not in angles:
            rows.append(dict(lie=lie, result='no room to turn'))
            continue
        angle = (angles[number] if args.crowded else -number * needed + draw[number]) if number else 0.
        trajectory, trial = episode(args, arm, job, math.radians(angle))
        if trial is None:
            rows.append(dict(lie=lie, angle=round(angle, 1), result='no room to turn'))
            continue
        target, recorder = trial.demo.target, trial.demo.recorder
        poses = np.asarray(trial.demo.world.poses(), float)
        scene = planner.Scene(trial.demo.scene.parts, poses, trial.demo.scene.walls)
        about = dict(lie=lie, angle=round(angle, 1), band=job['band'])
        if not number:
            first = np.array(recorder.q), np.array(recorder.requested), poses
            if not args.crowded and not lies_free(scene, target):
                return [dict(about, result='piece does not lie free')]
            now = closing_way(planner.rotation(arm.site(recorder.q[-1])[3:]))
            ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, arm.site(recorder.q[-1]), np.asarray(recorder.q[-1], float))]
            if not ways:
                return [dict(about, result='no grasp fits')]
            needed = math.degrees(min(ways, key=abs))
            square = is_square(scene.clouds[target])
        else:
            block = job.get('together') or []
            others = [i for i in range(len(poses)) if i != target and i not in block]
            begun = np.asarray(trajectory['body_poses_xyz_wxyz'][0], float)
            if not (np.array_equal(first[0], np.array(recorder.q)) and np.array_equal(first[1], np.array(recorder.requested))):
                rows.append(dict(about, result='the arm does not do the same'))
                continue
            if any(np.linalg.norm(poses[i, :3] - begun[i, :3]) > STILL[0] or continuation.turn_between(poses[i, 3:], begun[i, 3:]) > STILL[1] for i in (target, *block)) or np.linalg.norm(poses[others, :3] - first[2][others, :3], axis=1).max(initial=0.) > STILL[0]:
                rows.append(dict(about, result='pieces do not stay at rest'))
                continue
        turned = dict(id=job['name'], angle_deg=round(angle, 3), source=job['recording'], piece=int(target), lie=lie, band=job['band'])
        if args.crowded:
            turned['gap_mm'] = job['gap_mm']  # To the nearest other piece or wall, in the lie as it was.
            if job['together']:
                turned['together'] = [int(i) for i in job['together']]
        rows.append(answer(args, arm, trial, trajectory, dict(job, turned=turned), f"{job['name']}-{number}", dict(about, square=square, needed=round(needed, 1))))
        if not number and rows[0]['result'] in ('hand touches a piece', 'no grasp fits', 'piece not in view'):
            break  # The same for every lie, or nearly so.
    return rows


def check(job):
    args, job = job
    began, path = time.time(), args.out / 'states' / f"{job['name']}.json"
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        arm = planner.Arm(str(args.data / 'robot' / ROBOT))
        if args.crowded:
            place_error.ARM, asked = arm, job
            job = crowded_piece(args, arm, job)
            if job is None:
                path.write_text(json.dumps(dict(job=asked, rows=[dict(lie='as it was', result='no crowded piece near')], seconds=time.time() - began), default=str))
                return asked['name'], 'no crowded piece near'
        turn_data.SEEN = SEEN if job['band'] == 'near' else 0  # Far away the piece is not in the picture in ordinary recordings either; its direction and size are given.
        rows = scene_of(args, arm, job)
        path.write_text(json.dumps(dict(job=job, rows=rows, seconds=time.time() - began), default=str))
        return job['name'], ' | '.join(row['result'] for row in rows)
    except Exception as error:
        path.with_suffix('.failed').write_text(traceback.format_exc())
        return job['name'], f'{type(error).__name__}: {error}'


def jobs_of(args):
    names, hashes = reserved_piles(args.data)
    present = evaluation_piles(args.data) if args.evaluation else set()
    looks = {(row['group'], row['name']): row['looks'] for row in json.loads(args.looks.read_text()) if 'looks' in row}
    arm, jobs = None, []
    demo_recorder.engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    for folder in args.attempts:
        assert folder.name.startswith('EVALUATION-ONLY-' if args.evaluation else 'attempts-'), 'training and evaluation are mixed up'
        for row in read_attempts(folder):
            seen = looks.get((folder.name, row['name']))
            doc = json.loads((args.data / 'trajectories' / row['recording'] / 'trajectory.json').read_bytes())
            if not seen or (doc['pile_id'] not in present if args.evaluation else doc['pile_id'] in names or doc['pile_sha256'] in hashes) or doc['command']['phrase'] != 'grasp':
                continue
            with np.load(row['plans'], allow_pickle=False) as plans:
                ticks = [round(float(t) / DT) for t in plans['time_s']]
            with np.load(row['motion'], allow_pickle=False) as file:
                joints = file['tick_joint_positions_rad']
            begins = start_tick(load_trajectory(args.data / 'trajectories' / row['recording']), **{key: row['late'][key] for key in ('phase', 'offset_s', 'occurrence') if key in row['late']}) if row['late'] else 0
            off = lambda at: at and abs(at['turn']) > 15 and at['level'] > 10
            wanted = [('near', look) for look in seen if look['hand'] and 20 <= look['hand']['away'] < 80 and off(look['hand'])]
            far = [('far', look) for look in seen if look['hand'] and 100 <= look['hand']['away'] < 250 and (args.evaluation or off(look['aim']))]  # In an evaluation, choosing by one policy's plans would make every other look better.
            rng, kept = np.random.default_rng(zlib.crc32(row['name'].encode())), []
            if args.crowded:  # Up to four clearly different moments; which piece follows later.
                wanted, far = [('any', look) for look in seen if look['hand'] and look['hand']['away'] < 300], []
            for band, look in [*(far[k] for k in rng.permutation(len(far))[:1]), *(wanted[k] for k in rng.permutation(len(wanted)))]:
                hand = arm.site(joints[ticks[look['n']]])
                if sum(b == band for b, _, _ in kept) < (4 if args.crowded else 3) and not any(near(hand, other, SAME_HAND) for _, _, other in kept):
                    kept.append((band, look, hand))
            for band, look, _ in kept:
                jobs.append(dict(name=f"{doc['pile_id']}-rest-{row['name']}-{look['n']}", source=folder.name, recording=row['recording'], late=row['late'], motion=row['motion'], weights=row['weights'], tick=ticks[look['n']], first=int(begins), what='W', band=band))
    print(len(jobs), 'moments:', sum(job['band'] == 'far' for job in jobs), 'far; of', len({job['name'].rsplit('-', 1)[0] for job in jobs}), 'attempts,', len({job['name'].split('-')[0] for job in jobs}), 'piles', flush=True)
    order = np.random.default_rng(3).permutation(len(jobs))
    return [jobs[k] for k in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--looks', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--first', type=int)
    parser.add_argument('--evaluation', action='store_true', help='attempts on validation piles; each answer says "evaluation only", and far moments are taken whatever the plan')
    parser.add_argument('--crowded', action='store_true', help='the told piece is one with another within 10 mm, mostly nearly touching it, whatever the hand was sent for; where there is no room to turn it alone, it turns with the pieces that touch it')
    args = parser.parse_args()
    args.corrections = args.out / 'all'
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    jobs = [job for job in jobs_of(args)[:args.first] if not any((args.out / 'states' / (job['name'] + end)).exists() for end in ('.json', '.failed'))]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words in pool.imap_unordered(check, [(args, job) for job in jobs]):
            print(name, words, flush=True)


if __name__ == '__main__':
    main()
