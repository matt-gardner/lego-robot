"""Whether the outward drift while lowering is what the policy orders, and what the place corrections teach there.

usage: places_drift_cause.py DATA COURSE.json [SET ...]
"""
import json
from pathlib import Path
import sys

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.trajectory_data import load_trajectory

DATA, ROOT = Path(sys.argv[1]), Path('/mnt/data/lego-planner-takeover')
demo_recorder.engine(wheels=DATA / 'engine')
arm = planner.Arm(str(DATA / 'robot' / ROBOT))
site = lambda q: arm.site(np.asarray(q, float))[:3]
rows = [row for row in json.loads(Path(sys.argv[2]).read_text()) if row['phase'] == 'place' and row['error_last_held'] < 20]
lag, steps, first_out = [], [], []
for row in rows:
    with np.load(ROOT / row['folder'] / 'motion' / f"{row['attempt']}.npz", allow_pickle=False) as file:
        told, real, times = file['requested_joint_targets_rad'], file['tick_joint_positions_rad'], file['time_s']
    attempt = next(a for a in map(json.loads, (ROOT / row['folder'] / 'attempts.jsonl').read_text().splitlines()) if a['attempt'] == row['attempt'])
    start = attempt['outcome']['late_start']['tick']
    end = min(len(told) - 1, start + round(row['held_s'] / demo_recorder.DT) - 1)
    out = site(real[start])[:2] / np.linalg.norm(site(real[start])[:2])
    move = lambda q: np.array([(site(q) - site(real[start]))[:2] @ out, (site(q) - site(real[start]))[2]]) * 1e3
    lag.append(np.r_[move(told[end]), move(real[end])])
    path = np.array([move(real[t]) for t in range(start, end + 1, 50)])
    steps.append(np.interp([-10, -20, -30, -40], path[::-1, 1], path[::-1, 0]) if path[-1, 1] < -30 else [np.nan] * 4)
lag, steps = np.array(lag), np.array(steps)
print(f'{len(rows)} attempts, hand from the handover to the last moment with the piece, middle: ordered outward {np.median(lag[:, 0]):.1f} mm, down {np.median(lag[:, 1]):.1f}; really outward {np.median(lag[:, 2]):.1f}, down {np.median(lag[:, 3]):.1f}')
print('  outward when 10, 20, 30, 40 mm lower, middle:', np.nanmedian(steps, axis=0).round(1).tolist())
for name in sys.argv[3:]:
    found = []
    for path in sorted((ROOT / 'corrections' / name / 'trajectories').glob('*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        if doc['command']['phrase'] != 'place':
            continue
        with np.load(path.with_name('motion.npz'), allow_pickle=False) as file:
            joints, phases, times = file['joint_positions_rad'], file['phase'], file['time_s']
            bodies = file['body_poses_xyz_wxyz'][:, doc['command']['target_index']]
        start = int(np.searchsorted(times, doc['correction']['decision_tick'] * demo_recorder.DT - 1e-6))
        letting = np.flatnonzero(phases[start:] == 'release')
        if not len(letting) or not letting[0]:
            continue
        end, goal = start + int(letting[0]) - 1, np.asarray(doc['command']['goal_xy'])
        lower = np.flatnonzero((phases == 'place') & (np.arange(len(phases)) >= start) & (np.arange(len(phases)) <= end))
        if not len(lower):
            continue
        a = lower[0]
        out = goal / np.linalg.norm(goal)
        drop = (site(joints[end]) - site(joints[a])) * 1e3
        found.append((drop[:2] @ out, drop[2], start == a))
    found = np.array(found) if found else np.zeros((0, 3))
    deep = found[found[:, 1] < -15] if len(found) else found
    print(f'{name}: {len(found)} with a way down to the goal, {len(deep)} of over 15 mm' + (f'; hand outward on that way, 10/50/90%: {np.percentile(deep[:, 0], [10, 50, 90]).round(1).tolist()} mm; beginning during the lowering {int(deep[:, 2].sum())}' if len(deep) else ''))
