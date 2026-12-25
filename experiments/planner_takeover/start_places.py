"""Where hands stand relative to the piece: at the decision of each correction, and on ordinary recordings from the stop on.

usage: start_places.py DATA SHARED OUT. Height is the grasp site's above the piece's highest point, sideways from its middle.
"""
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

import compare_motion
from other_targets import reserved_piles
from so101 import arm_planner as planner
from so101.trajectory_data import load_pile

DATA = Path(sys.argv[1])


def place(job):
    folder, kind = job
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        q, phase, time_s, bodies = (file[key] for key in ('tick_joint_positions_rad', 'tick_phase', 'time_s', 'body_poses_xyz_wxyz'))
    pile, target = load_pile(DATA / 'piles' / doc['pile_id'] / 'pile.json'), doc['command']['target_index']
    correction = doc.get('correction')
    first = correction['decision_tick'] if correction else int(np.flatnonzero(phase == 'descend')[0]) if (phase == 'descend').any() else None
    if first is None:
        return None
    poses = bodies[max(0, int(np.searchsorted(time_s, first * .002, 'right')) - 1)]
    cloud = planner.surface_points(pile.part_bytes[target]) @ planner.rotation(poses[target][3:]).T + poses[target][:3]
    middle, top = (cloud.min(0) + cloud.max(0)) / 2, cloud[:, 2].max()
    closing = np.flatnonzero(phase == 'close')
    closing = closing[closing >= first]
    arm = compare_motion.ROBOT
    hand, at = arm.site(q[first]), arm.site(q[closing[0]])
    turned = planner.rotation(hand[3:]).T @ planner.rotation(at[3:])
    rows = dict(kind=kind, folder=str(folder), pile=doc['pile_id'], over_top=float((hand[2] - top) * 1e3), sideways=float(np.linalg.norm(hand[:2] - middle[:2]) * 1e3),
                over_grasp=float((hand[2] - at[2]) * 1e3), aside_grasp=float(np.linalg.norm(hand[:2] - at[:2]) * 1e3), turned=float(np.degrees(np.arccos(np.clip((np.trace(turned) - 1) / 2, -1, 1)))))
    if correction:
        rows.update(way=correction['kind'], moment=correction['moment'], decision=correction['decision'], attempt=correction['attempt'], target=target)
    return rows


if __name__ == '__main__':
    shared, out = map(Path, sys.argv[2:4])
    jobs = [(f, kind) for name, kind in (('grasp-attempts-20261225', 'attempts'), ('grasp-same-state-20261225', 'groups')) for f in sorted((shared / name / 'trajectories').glob('*/traj_*'))]
    names, _ = reserved_piles(DATA)
    for pile in sorted({f.parent.name for f, _ in jobs} - set(names)):
        for f in sorted((DATA / 'trajectories' / pile).glob('traj_*')):
            doc = json.loads((f / 'trajectory.json').read_text())
            if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc.get('sft_exclusion') and doc['source'] == 'scripts/collect_trajectories.py':
                jobs.append((f, 'ordinary'))
    with get_context('spawn').Pool(6, compare_motion.begin, (str(DATA / 'robot' / compare_motion.ROBOT_FILE),)) as pool:
        rows = [row for row in pool.imap_unordered(place, jobs, chunksize=8) if row]
    out.write_text(json.dumps(rows))
    print(len(jobs), len(rows))
