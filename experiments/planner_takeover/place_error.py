"""How far, and in which direction, a hand is from the nearest fitting grasp: a policy's attempts, and as a check of the ruler recordings and corrections when they close.

usage: place_error.py DATA OUT.json --attempts FOLDER ... [--sets FOLDER ...] [--ordinary 300] [--of-set 150] [--processes 8]

``along`` is the way the jaws close, ``across`` level at right angles to it, ``high`` how much the hand is above the grasp; ``far`` how much farther from the robot's base than the grasp and ``left`` how much
farther counterclockwise, all in mm. The same for where the last order would put the hand (``told``). Attempts are looked at every half second until the piece has risen 5 mm.
"""
import argparse
import json
import math
import multiprocessing
from pathlib import Path
import traceback

from planner_takeover import read_attempts  # First: sets thread counts before numpy.
import numpy as np

from against_recordings import closing
from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

NEAR, STILL = .040, (.005, math.radians(5))  # Metres; metres and radians a second under which a hand stands.


def begin(data):
    global DATA, ARM
    DATA = data
    demo_recorder.engine(wheels=data.parent / 'results/physics-audit/wheels/rc4')
    ARM = planner.Arm(str(data / 'robot' / ROBOT))


def apart(hand, site):
    """``hand`` minus ``site`` in mm along the ways named above."""
    off, turn = (hand[:3] - site) * 1e3, planner.rotation(hand[3:])
    way = turn[:2, 0] / np.linalg.norm(turn[:2, 0])
    out = site[:2] / np.linalg.norm(site[:2])
    return dict(along=float(off[:2] @ way), across=float(off[:2] @ [-way[1], way[0]]), high=float(off[2]), far=float(off[:2] @ out), left=float(off[:2] @ [-out[1], out[0]]))


def look(parts, walls, poses, target, joints, order):
    joints = np.asarray(joints, float)
    scene, hand = planner.Scene(parts, np.asarray(poses, float), walls), ARM.site(joints)
    if np.linalg.norm(scene.clouds[target] - hand[:3], axis=1).min() > NEAR + .02:
        return None
    obstacles = continuation.Obstacles(scene, target)
    for option in continuation.nearest_grasps(ARM, scene, target, hand, joints):
        if option[0] > .12:
            return None
        grasp = continuation.fit(ARM, obstacles, option, joints)
        if grasp is None:
            continue
        if np.linalg.norm(grasp['site'] - hand[:3]) > NEAR:
            return None
        turn = (closing_way(planner.rotation(hand[3:])) - closing_way(option[2]) + math.pi / 2) % math.pi - math.pi / 2
        told = ARM.site(np.asarray(order, float))
        return dict(apart(hand, grasp['site']), cost=float(option[0] * 1e3), turn=math.degrees(turn), told=apart(told, grasp['site']), jaw=math.degrees(joints[5]), jaw_told=math.degrees(order[5]), meets=math.degrees(grasp['meets']),
                    narrow=bool(joints[5] < grasp['meets'] + planner.OPENINGS[1] - 1e-6), top=float((hand[2] - scene.clouds[target][:, 2].max()) * 1e3))
    return None


def attempt(row):
    recording = load_trajectory(DATA / 'trajectories' / row['recording'])
    with np.load(row['motion'], allow_pickle=False) as file, np.load(row['plans'], allow_pickle=False) as plans:
        time, joints, poses, orders = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'].astype(float), file['requested_joint_targets_rad'].astype(float)
        starts = plans['time_s']
    target, looks, first = recording.command['target_index'] if recording.command['phrase'] else None, [], int(np.argmin(np.abs(time - starts[0])))
    sites = np.array([ARM.site(q) for q in joints])
    order = lambda k: orders[min(len(orders) - 1, max(0, round(float(time[k]) / .002) - 1))]
    shut = next((k for k in range(first, len(time)) if order(k)[5] < continuation.SHUT and (k == first or order(k - 1)[5] >= continuation.SHUT)), None)
    # Seconds that the hand stands, near the piece, with jaws not ordered shut.
    speed = np.r_[0., np.linalg.norm(np.diff(sites[:, :3], axis=0), axis=1)] * 30
    turning = np.r_[0., [continuation.turn_between(a[3:], b[3:]) for a, b in zip(sites, sites[1:])]] * 30
    smooth = lambda v: np.convolve(v, np.ones(7) / 7, 'same')
    still = (smooth(speed) < STILL[0]) & (smooth(turning) < STILL[1])
    beside = np.linalg.norm(sites[:, :3] - poses[:, target, :3], axis=1) < .06
    runs, run = [], 0
    for k in range(first, len(time)):
        run = run + 1 if still[k] and beside[k] else 0
        if run:
            runs.append((run, k, bool(order(k)[5] < continuation.SHUT)))
    longest = max(runs, default=(0, 0, False))
    open_longest = max((r for r in runs if not r[2]), default=(0, 0, False))
    for number, start in enumerate(starts):
        k = int(np.argmin(np.abs(time - start)))
        if poses[k, target, 2] - poses[first, target, 2] > .005:
            break
        found = look(recording.pile.part_bytes, recording.static_boxes, poses[k], target, joints[k], order(k))
        if found:
            looks.append(dict(found, s=round(float(time[k] - time[first]), 2), decision=number, speed=float(speed[max(first, k - 3):k + 1].mean() * 1e3), after_shut=bool(shut is not None and k >= shut)))
    at_shut = None if shut is None else look(recording.pile.part_bytes, recording.static_boxes, poses[shut], target, joints[shut], order(shut))
    return dict(group=row['group'], name=row['name'], pile=row['recording'].split('/')[0], start=json.dumps([row['recording'], row['start_kind'], row['late']], sort_keys=True), kind=row['start_kind'], success=bool(row['success']), furthest=row['furthest'], looks=looks,
                shut_s=None if shut is None else float(time[shut] - time[first]), at_shut=at_shut, still_s=longest[0] / 30, still_shut=longest[2], still_open_s=open_longest[0] / 30, whole_s=float(time[-1] - time[first]))


def ruler(row):
    """A recording or correction in the camera frame at which its jaws begin to close."""
    doc = json.loads((Path(row['folder']) / 'trajectory.json').read_text())
    recording = load_trajectory(Path(row['folder']), piles=DATA / 'piles', robots=DATA / 'robot')
    begins = (doc.get('correction') or {}).get('decision_tick', 0)
    phases, ticks = recording['tick_phase'], recording.observation_ticks
    shuts = closing(phases[begins:])
    if shuts is None:
        return None
    k = int(np.searchsorted(ticks, begins + shuts, side='right')) - 1
    found = look(recording.pile.part_bytes, recording.static_boxes, recording['body_poses_xyz_wxyz'][k], doc['command']['target_index'], recording['joint_positions_rad'][k], recording['requested_joint_targets_rad'][ticks[k] - 1])
    row = dict(group=row['group'], name=Path(row['folder']).name, pile=doc['pile_id'], kind=(doc.get('correction') or {}).get('kind', 'recording'), at_shut=found)
    planned = ((doc.get('correction') or {}).get('tries') or [{}])[-1].get('grasp')
    if planned:
        row['from_plan'] = apart(ARM.site(recording['joint_positions_rad'][k].astype(float)), np.array(planned[:3]))
    return row


def one(job):
    try:
        return (attempt if 'motion' in job else ruler)(job)
    except Exception:
        return dict(group=job['group'], error=traceback.format_exc()[-400:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--sets', type=Path, nargs='*', default=[])
    parser.add_argument('--ordinary', type=int, default=300)
    parser.add_argument('--of-set', type=int, default=150)
    parser.add_argument('--processes', type=int, default=8)
    args = parser.parse_args()
    rng, jobs = np.random.default_rng(5), []
    for folder in args.attempts:
        jobs += [dict(row, group=folder.name) for row in read_attempts(folder)]
    held, paths = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data)), []
    for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')) if args.ordinary else []:
        if path.parent.parent.name not in held and (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70]:
            paths.append(str(path.parent))
    jobs += [dict(group='ordinary recordings', folder=paths[k]) for k in rng.permutation(len(paths))[:args.ordinary]]
    for folder in args.sets:
        paths = sorted(str(path.parent) for path in folder.glob('trajectories/*/*/trajectory.json'))
        jobs += [dict(group=folder.name, folder=paths[k]) for k in rng.permutation(len(paths))[:args.of_set]]
    print(len(jobs), 'jobs', flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,)) as pool:
        rows = [row for row in pool.imap_unordered(one, jobs, chunksize=2) if row]
    args.out.write_text(json.dumps(rows))
    print(len(rows), 'rows;', sum('error' in row for row in rows), 'errors', next((row['error'] for row in rows if 'error' in row), ''))


if __name__ == '__main__':
    main()
