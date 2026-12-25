"""Do corrective grasps move like ordinary recorded ones? usage: compare_motion.py DATA SHARED OUT

For every correction of round one, and every ordinary training grasp in the same piles: hand speed, height and tilt at given
distances from where the hand is when closing begins, the slowest moment on the way, the pause, the closing and the lift.
Corrections count from their decision on, and at a distance only if they began at least 1 cm farther away.
"""
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

from collect_trajectories import ROBOT as ROBOT_FILE
from other_targets import reserved_piles
from so101 import arm_planner as planner
from so101 import demo_recorder

FAR = (100, 80, 60, 50, 40, 30, 20, 10, 5)  # Millimetres.
STEP = 5  # Ticks of 2 ms.
ROBOT = None


def begin(path):
    global ROBOT
    demo_recorder.engine(wheels=Path(path).parents[1] / 'engine')
    ROBOT = planner.Arm(path)


def measure(job):
    folder, kind = job
    doc = json.loads((folder / 'trajectory.json').read_text())
    with np.load(folder / 'motion.npz') as file:
        q, phase, frame_phase, bodies, order = (file[key] for key in ('tick_joint_positions_rad', 'tick_phase', 'phase', 'body_poses_xyz_wxyz', 'requested_joint_targets_rad'))
    closing, lifting = np.flatnonzero(phase == 'close'), np.flatnonzero(phase == 'lift')
    if not len(closing) or not len(lifting):
        return None
    moving = np.flatnonzero((phase != 'settle'))
    correction = doc.get('correction')
    first = correction['decision_tick'] if correction else int(moving[0])
    close = int(closing[closing >= first][0]) if (closing >= first).any() else None
    if close is None:
        return None
    lift = int(lifting[lifting > close][0])
    ticks = np.arange(first, len(q), STEP)
    sites = np.array([ROBOT.site(q[t]) for t in ticks])
    at = ROBOT.site(q[close])
    away = np.linalg.norm(sites[:, :3] - at[:3], axis=1) * 1e3
    speed = np.r_[np.linalg.norm(np.diff(sites[:, :3], axis=0), axis=1), 0.] / (STEP * .002) * 1e3
    speed = np.convolve(speed, np.ones(5) / 5, 'same')
    down = np.array([planner.rotation(site[3:]) for site in sites])  # Tilt: how far the hand's axes stand from where they are at closing, and from level.
    end = planner.rotation(at[3:])
    turn = np.degrees(np.arccos(np.clip((np.einsum('nij,ij->n', down, end) - 1) / 2, -1, 1)))
    before = ticks <= close
    row = dict(kind=kind, pile=doc['pile_id'], pieces=int(bodies.shape[1]), way=correction['kind'] if correction else 'ordinary', moment=correction['moment'] if correction else 'ordinary',
               date=folder.stat().st_mtime, start_mm=float(away[0]), tilt_at_close=float(np.degrees(np.arccos(np.clip(abs(end[2, 0]), 0, 1)))),
               axes=[float(np.degrees(np.arcsin(np.clip(end[2, k], -1, 1)))) for k in range(3)])
    for mm in FAR:
        inside = np.flatnonzero(before & (away <= mm))
        if away[0] < mm + 10 or not len(inside):
            continue
        i = inside[0]
        row[f'speed_{mm}'], row[f'height_{mm}'], row[f'turn_{mm}'], row[f'left_{mm}'] = float(speed[i]), float((sites[i, 2] - at[2]) * 1e3), float(turn[i]), float((close - ticks[i]) * .002)
        row[f'jaw_{mm}'] = float(np.degrees(q[ticks[i], 5]))
    if away[0] >= 90:
        between = before & (away <= 80) & (away >= 15) & (np.arange(len(ticks)) >= 5)
        if between.any():
            row['slowest_on_the_way'] = float(speed[between].min())
    slow = np.flatnonzero(before & (speed > 5))
    row['pause_s'] = float((close - ticks[slow[-1]]) * .002) if len(slow) else None
    target = doc['command']['target_index']
    frame = int(np.flatnonzero(frame_phase == 'close')[-1]) if (frame_phase == 'close').any() else -1
    piece = bodies[:, target, :3]
    start = piece[0]
    row['above_centre_mm'] = float((at[2] - piece[np.flatnonzero(frame_phase == 'close')[0], 2]) * 1e3)
    pose = bodies[np.flatnonzero(frame_phase == 'close')[0], target]
    row['target'], row['on_piece_mm'] = int(target), (planner.rotation(pose[3:]).T @ (at[:3] - pose[:3]) * 1e3).tolist()  # Where the hand grips, in the piece's own axes.
    row['hand_on_piece'] = (planner.rotation(pose[3:]).T @ end).tolist()
    row['aside_mm'] = float(np.linalg.norm(at[:2] - pose[:2]) * 1e3)
    row['jaw_open_deg'] = float(np.degrees(q[close, 5]))
    jaw = np.degrees(q[close:lift, 5])
    shut = jaw[-1]
    row['jaw_shut_deg'] = float(shut)
    row['jaw_moves_deg'] = float(jaw[0] - shut)
    row['jaw_done_s'] = float(np.flatnonzero(jaw <= shut + 1.)[0] * .002)
    row['jaw_fastest_deg_s'] = float(np.max((jaw[:-25] - jaw[25:]) / .05))
    row['close_to_lift_s'] = (lift - close) * .002
    row['lift_s'] = float((phase[lift:] == 'lift').sum() * .002)
    lifted = (sites[:, 2] - at[2]) * 1e3
    after = ticks >= lift
    row['lift_mm'] = float(lifted[after].max())
    row['first_lift_mm'] = float(lifted[np.searchsorted(ticks, min(lift + 900, len(q) - 1)) - 1])
    row['lift_fastest_mm_s'] = float(speed[after].max())
    row['trail_mm'] = float(np.linalg.norm(ROBOT.site(order[max(first, close - 350)])[:3] - ROBOT.site(q[max(first, close - 350)])[:3]) * 1e3)
    return row


if __name__ == '__main__':
    data, shared, out = map(Path, sys.argv[1:4])
    jobs, piles = [], set()
    for name, kind in (('grasp-attempts-20261225', 'attempts'), ('grasp-same-state-20261225', 'groups')):
        for folder in sorted((shared / name / 'trajectories').glob('*/traj_*')):
            jobs.append((folder, kind))
            piles.add(folder.parent.name)
    names, hashes = reserved_piles(data)
    for pile in sorted(piles - set(names)):
        for folder in sorted((data / 'trajectories' / pile).glob('traj_*')):
            doc = json.loads((folder / 'trajectory.json').read_text())
            if doc['command']['phrase'] == 'grasp' and doc['success'] and not doc.get('sft_exclusion') and doc['source'] == 'scripts/collect_trajectories.py':
                jobs.append((folder, 'ordinary'))
    print(len(jobs), 'recordings in', len(piles), 'piles', flush=True)
    robot = data / 'robot' / ROBOT_FILE
    with get_context('spawn').Pool(4, begin, (str(robot),)) as pool:
        rows = [row for row in pool.imap_unordered(measure, jobs, chunksize=8) if row]
    out.write_text(json.dumps(rows))
    print(len(rows), 'measured')
