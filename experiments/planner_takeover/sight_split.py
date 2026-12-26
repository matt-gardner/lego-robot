"""The plan's error split along and across the camera's line of sight. usage: sight_split.py DATA ROWS.json OUT.json --attempts FOLDER ... [--ordinary FOLDERS_FROM_ROWS] [--processes 5]

ROWS from from_rest.py. For every decision there: the line from the wrist camera to the middle of the told piece, seen from above; the plan's end minus the nearest fitting grasp, level, is split into
``along`` (above 0: beyond the piece, as if it were farther away) and ``across`` (above 0: left of the line). Also the camera's distance to the piece, the slope of the line, and the size of the piece.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

from planner_takeover import EVERY, read_attempts  # First: sets thread counts before numpy.
import numpy as np

import place_error
from against_recordings import closing
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory


def study(job):
    arm, row = place_error.ARM, job['row']
    recording = load_trajectory(place_error.DATA / 'trajectories' / job['recording'])
    target = recording.command['target_index']
    if job.get('motion'):
        with np.load(job['motion'], allow_pickle=False) as file, np.load(job['plans'], allow_pickle=False) as plans:
            time, joints, poses, starts = file['time_s'], file['joint_positions_rad'].astype(float), file['body_poses_xyz_wxyz'].astype(float), plans['time_s']
        frames = {n: int(np.argmin(np.abs(time - start))) for n, start in enumerate(starts)}
    else:
        joints, poses, ticks, phases = recording['joint_positions_rad'].astype(float), recording['body_poses_xyz_wxyz'].astype(float), recording.observation_ticks, recording['tick_phase']
        begins = int(np.flatnonzero(phases == 'approach')[0])
        frames = dict(enumerate([k for k in range(len(ticks)) if begins <= ticks[k] <= closing(phases)][::EVERY]))
    out = []
    for look in row['looks']:
        if not look['hand'] or not look['aim']:
            continue
        k = frames[look['n']]
        scene = planner.Scene(recording.pile.part_bytes, poses[k], recording.static_boxes)
        cloud, middle = scene.clouds[target], scene.centre(target)
        camera = arm.site(joints[k], 'wrist_cam')[:3]
        way = middle - camera
        level = way[:2] / np.linalg.norm(way[:2])
        site = np.array(look['aim']['site'])
        out_, left = site[:2] / np.linalg.norm(site[:2]), None
        off = look['aim']['far'] * out_ + look['aim']['left'] * np.array([-out_[1], out_[0]])
        travel = site[:2] - arm.site(joints[k])[:2]
        size = np.sort(np.ptp((cloud[:, :2] - middle[:2]) @ np.linalg.eigh(np.cov((cloud[:, :2] - cloud[:, :2].mean(0)).T))[1], axis=0)) * 1e3
        out.append(dict(n=look['n'], away=look['hand']['away'], along=float(off @ level), across=float(off @ [-level[1], level[0]]), high=look['aim']['high'], turn=look['aim']['turn'], camera_mm=float(np.linalg.norm(way) * 1e3),
                        slope=float(np.degrees(np.arctan2(-way[2], np.linalg.norm(way[:2])))), travel_mm=float(np.linalg.norm(travel) * 1e3), between=float(np.degrees(np.arccos(np.clip(travel @ level / max(np.linalg.norm(travel), 1e-9), -1, 1)))),
                        long_mm=float(size[1]), wide_mm=float(size[0]), tall_mm=float(np.ptp(cloud[:, 2]) * 1e3)))
    return dict(group=row['group'], name=row['name'], pile=row['pile'], kind=row['kind'], success=row['success'], looks=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('rows', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--attempts', type=Path, nargs='*', default=[])
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    rows = [row for row in json.loads(args.rows.read_text()) if 'looks' in row]
    known = {(folder.name, row['name']): row for folder in args.attempts for row in read_attempts(folder)}
    jobs = [dict(known[row['group'], row['name']], row=row) for row in rows if (row['group'], row['name']) in known]
    jobs += [dict(row=row, recording=f"{row['pile']}/{row['name']}") for row in rows if row['kind'] == 'recording']
    print(len(jobs), 'of', len(rows), flush=True)
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        args.out.write_text(json.dumps(pool.map(study, jobs, chunksize=4)))


if __name__ == '__main__':
    main()
