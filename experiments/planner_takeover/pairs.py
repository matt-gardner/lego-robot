"""How near two policies' hands come to the told piece from the same start. usage: pairs.py FIRST SECOND OUT.json

The distance is from the point between the fingertips to the nearest corner of the told piece's surface, at each camera
frame from the handover on, from the attempts' stored motion.
"""
import json
from pathlib import Path
import sys

import numpy as np

from planner_takeover import advance  # noqa: F401  First: sets thread counts before numpy.
from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.pose_picture import Shapes
from so101.trajectory_data import load_trajectory
from waiting_at_piece import recording_folder

DATA = Path('/mnt/dockyard/lego-robot-data/data')
SETS = Path('/mnt/data/lego-planner-takeover/corrections')


class Args:
    data, sets = DATA, SETS


def turned(q, points):
    w, v = q[0], q[1:]
    return points + 2 * np.cross(v, np.cross(v, points) + w * points)


def nearest(arm, shapes, folder, row):
    recording = load_trajectory(recording_folder(Args, row['trajectory']), piles=DATA / 'piles', robots=DATA / 'robot')
    corners = np.unique(np.round(shapes.part(recording.parts[row['target']]).reshape(-1, 3), 4), axis=0)
    with np.load(folder / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        joints, bodies, phases = file['joint_positions_rad'], file['body_poses_xyz_wxyz'][:, row['target']], file['phase']
        times = file['time_s']
    first = int(np.searchsorted(times, row['outcome']['late_start']['time_s'])) if row['outcome'].get('late_start') else 0
    apart, middles, flat = [], [], []
    for q, body in zip(joints[first:], bodies[first:]):
        site = np.asarray(arm.site(q))[:3]
        middles.append(float(np.linalg.norm(body[:3] - site) * 1e3))
        flat.append(float(np.linalg.norm(body[:2] - site[:2]) * 1e3))
        apart.append(float(np.linalg.norm(turned(body[3:], corners) + body[:3] - site, axis=1).min() * 1e3))
    return dict(first=first, frames=len(joints), nearest_mm=round(min(apart), 1), middle_mm=round(min(middles), 1), flat_mm=round(min(flat), 1), flat_end_mm=round(flat[-1], 1), start_mm=round(apart[0], 1), end_mm=round(apart[-1], 1), phases=sorted(set(map(str, phases))))


def main():
    first, second, out = map(Path, sys.argv[1:4])
    demo_recorder.engine(wheels=DATA / 'engine')
    arm, shapes, pairs = planner.Arm(str(DATA / 'robot' / ROBOT)), Shapes(), {}
    for name, folder in (('k', first), ('new', second)):
        for line in (folder / 'attempts.jsonl').read_text().splitlines():
            row = json.loads(line)
            key = f"{row['start']} {row['number']} {row['repeat']}"
            pairs.setdefault(key, dict(kind=row['kind'], pile=row['pile'], target=row['target'], trajectory=row['trajectory']))[name] = dict(
                attempt=row['attempt'], success=row['success'], furthest=row['outcome']['furthest'], **nearest(arm, shapes, folder, row))
    out.write_text(json.dumps(pairs, indent=1))
    for kind in sorted({pair['kind'] for pair in pairs.values()}):
        some = [pair for pair in pairs.values() if pair['kind'] == kind]
        print(kind, len(some), 'pairs; nearest, middle: k', np.median([p['k']['nearest_mm'] for p in some]), 'new', np.median([p['new']['nearest_mm'] for p in some]))
        for near, far in ((10, 30), (15, 40), (20, 50)):
            print(f'  within {near} against over {far} mm: only new', sum(p['new']['nearest_mm'] < near and p['k']['nearest_mm'] > far for p in some), 'only k', sum(p['k']['nearest_mm'] < near and p['new']['nearest_mm'] > far for p in some))


if __name__ == '__main__':
    main()
