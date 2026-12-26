"""Where do attempts from rest go wrong first? usage: from_rest.py DATA OUT.json --attempts FOLDER ... [--ordinary 200] [--processes 4]

At every decision until the jaws are told to shut: where the hand is, and where the plan leads (its closing, or its end after 1.67 s), each against the fitting grasp nearest to THAT pose:
``level`` and ``high`` in mm, ``turn`` in degrees (jaws grip alike after half a turn, so at most 90), ``far`` and ``left`` with their signs. Ordinary recordings go through the same: their
"plan" is what was ordered 1.67 s later, or at the closing if that comes first. A hand on its way is beside the grasp in recordings too, so only the difference to them counts.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import EVERY, read_attempts  # First: sets thread counts before numpy.
import numpy as np

import place_error
from against_recordings import closing
from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101 import grasp_continuation as continuation
from so101.demo_recorder import DT
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way


class Judge:
    def __init__(self, recording, target):
        self.recording, self.target, self.poses = recording, target, None

    def __call__(self, poses, joints):
        """``joints`` against the nearest fitting grasp, with the pieces at ``poses``."""
        arm, joints = place_error.ARM, np.asarray(joints, float)
        if self.poses is None or not np.array_equal(poses, self.poses):
            self.poses = poses
            self.scene = planner.Scene(self.recording.pile.part_bytes, np.asarray(poses, float), self.recording.static_boxes)
            self.obstacles, self.fits = continuation.Obstacles(self.scene, self.target), {}
        hand = arm.site(joints)
        for option in continuation.nearest_grasps(arm, self.scene, self.target, hand, joints):
            key = tuple(np.round(np.r_[option[1], option[4], option[5]], 5))
            if key not in self.fits:
                self.fits[key] = continuation.fit(arm, self.obstacles, option, joints)
            grasp = self.fits[key]
            if grasp is None:
                continue
            turn = (closing_way(planner.rotation(hand[3:])) - closing_way(option[2]) + math.pi / 2) % math.pi - math.pi / 2
            off = place_error.apart(hand, grasp['site'])
            return dict(off, level=math.hypot(off['along'], off['across']), away=float(np.linalg.norm(hand[:3] - grasp['site']) * 1e3), turn=math.degrees(turn), site=[float(v) for v in grasp['site']])
        return None


def attempt(row):
    recording = load_trajectory(place_error.DATA / 'trajectories' / row['recording'])
    with np.load(row['motion'], allow_pickle=False) as file, np.load(row['plans'], allow_pickle=False) as plans:
        time, joints, poses, told, starts, ways = file['time_s'], file['joint_positions_rad'], file['body_poses_xyz_wxyz'].astype(float), file['requested_joint_targets_rad'], plans['time_s'], plans['plan_rad'].astype(float)
    target, judge, looks = recording.command['target_index'], None, []
    judge = Judge(recording, target)
    first = round(float(starts[0]) / DT)
    shuts = np.flatnonzero(told[first:, 5] < continuation.SHUT)
    until = (first + int(shuts[0])) * DT if len(shuts) else math.inf
    for n, (start, plan) in enumerate(zip(starts, ways)):
        k = int(np.argmin(np.abs(time - start)))
        if start > until or poses[k, target, 2] - poses[0, target, 2] > .005:
            break
        row_ = continuation.shut(plan)
        looks.append(dict(n=n, s=float(start - starts[0]), hand=judge(poses[k], joints[k]), aim=judge(poses[k], plan[-1 if row_ is None else row_]), closes=row_ is not None))
    return dict(group=row['group'], name=row['name'], pile=next(part for part in row['recording'].split('/') if part.startswith('pile_')), kind=row['start_kind'], success=bool(row['success']), furthest=row['furthest'], closed_s=None if until == math.inf else until - float(starts[0]), looks=looks)


def ordinary(row):
    recording = load_trajectory(Path(row['folder']))
    phases, ticks, joints, told, poses = recording['tick_phase'], recording.observation_ticks, recording['joint_positions_rad'], recording['requested_joint_targets_rad'], recording['body_poses_xyz_wxyz'].astype(float)
    close, begins, looks = closing(phases), int(np.flatnonzero(phases == 'approach')[0]), []
    judge = Judge(recording, recording.command['target_index'])
    frames = [k for k in range(len(ticks)) if begins <= ticks[k] <= close][::EVERY]
    for n, k in enumerate(frames):
        end = min(close, int(ticks[k]) + round(50 / 30 / DT))
        looks.append(dict(n=n, s=float((ticks[k] - ticks[frames[0]]) * DT), hand=judge(poses[k], joints[k]), aim=judge(poses[k], told[end - 1]), closes=end == close))
    return dict(group='ordinary recordings', name=Path(row['folder']).name, pile=recording.doc['pile_id'], kind='recording', success=True, looks=looks)


def one(job):
    try:
        return (attempt if 'motion' in job else ordinary)(job)
    except Exception:
        return dict(group=job['group'], error=traceback.format_exc()[-500:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--ordinary', type=int, default=200)
    parser.add_argument('--most', type=int, default=10 ** 9)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    held, paths = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data)), []
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')) if args.ordinary else []:
        if path.parent.parent.name not in held and (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70]:
            paths.append(str(path.parent))
    jobs = [dict(row, group=folder.name) for folder in args.attempts for row in read_attempts(folder) if 'whole' in row['start_kind'] or 'from rest' in row['start_kind']]
    jobs += [dict(group='ordinary recordings', folder=paths[k]) for k in np.random.default_rng(6).permutation(len(paths))[:args.ordinary]]
    jobs = jobs[:args.most]
    print(len(jobs), 'jobs', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,), maxtasksperchild=40) as pool:
        rows = [row for row in pool.imap_unordered(one, jobs)]
    args.out.write_text(json.dumps(rows))
    print(len(rows), 'rows;', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))


if __name__ == '__main__':
    main()
