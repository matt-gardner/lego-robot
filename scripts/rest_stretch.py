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

from collect_trajectories import ROBOT, reserved_piles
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


def scene_of(args, arm, job):
    rows, first = [], None
    draw = np.random.default_rng(zlib.crc32(job['name'].encode())).uniform(-4, 4, 3)
    for number, lie in enumerate(LIES):
        angle = 0. if not number else -number * needed + draw[number]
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
            if not lies_free(scene, target):
                return [dict(about, result='piece does not lie free')]
            now = closing_way(planner.rotation(arm.site(recorder.q[-1])[3:]))
            ways = [signed(now, way) for _, _, way in fitting(arm, scene, target, arm.site(recorder.q[-1]), np.asarray(recorder.q[-1], float))]
            if not ways:
                return [dict(about, result='no grasp fits')]
            needed = math.degrees(min(ways, key=abs))
            square = is_square(scene.clouds[target])
        else:
            others = [i for i in range(len(poses)) if i != target]
            begun = np.asarray(trajectory['body_poses_xyz_wxyz'][0, target], float)
            if not (np.array_equal(first[0], np.array(recorder.q)) and np.array_equal(first[1], np.array(recorder.requested))):
                rows.append(dict(about, result='the arm does not do the same'))
                continue
            if np.linalg.norm(poses[target, :3] - begun[:3]) > STILL[0] or continuation.turn_between(poses[target, 3:], begun[3:]) > STILL[1] or np.linalg.norm(poses[others, :3] - first[2][others, :3], axis=1).max(initial=0.) > STILL[0]:
                rows.append(dict(about, result='pieces do not stay at rest'))
                continue
        turned = dict(id=job['name'], angle_deg=round(angle, 3), source=job['recording'], piece=int(target), lie=lie, band=job['band'])
        rows.append(answer(args, arm, trial, trajectory, dict(job, turned=turned), f"{job['name']}-{number}", dict(about, square=square, needed=round(needed, 1))))
        if not number and rows[0]['result'] in ('hand touches a piece', 'no grasp fits', 'piece not in view'):
            break  # The same for every lie, or nearly so.
    return rows


def check(job):
    args, job = job
    turn_data.SEEN = SEEN if job['band'] == 'near' else 0  # Far away the piece is not in the picture in ordinary recordings either; its direction and size are given.
    began, path = time.time(), args.out / 'states' / f"{job['name']}.json"
    try:
        demo_recorder.SETTLE_LIMIT = demo_recorder.ATTEMPT_LIMIT = PATIENT_S
        demo_recorder.engine(wheels=args.data / 'engine')
        rows = scene_of(args, planner.Arm(str(args.data / 'robot' / ROBOT)), job)
        path.write_text(json.dumps(dict(job=job, rows=rows, seconds=time.time() - began), default=str))
        return job['name'], ' | '.join(row['result'] for row in rows)
    except Exception as error:
        path.with_suffix('.failed').write_text(traceback.format_exc())
        return job['name'], f'{type(error).__name__}: {error}'


def jobs_of(args):
    names, hashes = reserved_piles(args.data)
    looks = {(row['group'], row['name']): row['looks'] for row in json.loads(args.looks.read_text()) if 'looks' in row}
    arm, jobs = None, []
    demo_recorder.engine(wheels=args.data / 'engine')
    arm = planner.Arm(str(args.data / 'robot' / ROBOT))
    for folder in args.attempts:
        assert folder.name.startswith('attempts-'), 'only attempts on training piles'
        for row in read_attempts(folder):
            seen = looks.get((folder.name, row['name']))
            doc = json.loads((args.data / 'trajectories' / row['recording'] / 'trajectory.json').read_bytes())
            if not seen or doc['pile_id'] in names or doc['pile_sha256'] in hashes or doc['command']['phrase'] != 'grasp':
                continue
            with np.load(row['plans'], allow_pickle=False) as plans:
                ticks = [round(float(t) / DT) for t in plans['time_s']]
            with np.load(row['motion'], allow_pickle=False) as file:
                joints = file['tick_joint_positions_rad']
            begins = start_tick(load_trajectory(args.data / 'trajectories' / row['recording']), **{key: row['late'][key] for key in ('phase', 'offset_s', 'occurrence')}) if row['late'] else 0
            off = lambda at: at and abs(at['turn']) > 15 and at['level'] > 10
            wanted = [('near', look) for look in seen if look['hand'] and 20 <= look['hand']['away'] < 80 and off(look['hand'])]
            far = [('far', look) for look in seen if look['hand'] and 100 <= look['hand']['away'] < 250 and off(look['aim'])]
            rng, kept = np.random.default_rng(zlib.crc32(row['name'].encode())), []
            for band, look in [*(far[k] for k in rng.permutation(len(far))[:1]), *(wanted[k] for k in rng.permutation(len(wanted)))]:
                hand = arm.site(joints[ticks[look['n']]])
                if sum(b == band for b, _, _ in kept) < 3 and not any(near(hand, other, SAME_HAND) for _, _, other in kept):
                    kept.append((band, look, hand))
            for band, look, _ in kept:
                jobs.append(dict(name=f"{doc['pile_id']}-rest-{row['name']}-{look['n']}", recording=row['recording'], late=row['late'], motion=row['motion'], weights=row['weights'], tick=ticks[look['n']], first=int(begins), what='W', band=band))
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
    args = parser.parse_args()
    args.corrections, args.evaluation = args.out / 'all', False
    (args.out / 'states').mkdir(parents=True, exist_ok=True)
    jobs = [job for job in jobs_of(args)[:args.first] if not any((args.out / 'states' / (job['name'] + end)).exists() for end in ('.json', '.failed'))]
    with multiprocessing.get_context('spawn').Pool(args.processes, maxtasksperchild=4) as pool:
        for name, words in pool.imap_unordered(check, [(args, job) for job in jobs]):
            print(name, words, flush=True)


if __name__ == '__main__':
    main()
