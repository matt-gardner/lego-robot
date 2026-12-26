"""Can the height still to go be read from the numbers the policy gets? usage: height_readable.py DATA ROWS.npz [--recordings 1500] [--processes 3]

From ordinary grasp recordings of training piles, four frames each with the hand 5 to 60 mm from where it closes. Wanted: how much lower the hand is when it closes (mm).
Given are the six joints and ``live_amodal.sight`` of the told piece (direction to its middle, apparent size), as in training; no picture. Kernel ridge regression, fitted on other
piles than those it is judged on (five parts; width and strength chosen inside the fitting piles). Three sets of numbers:
joints       the six joints only
the policy's joints and sight
worked out   these plus what geometry makes of them: height of hand and camera, and the direction to the piece in the robot's frame. Nothing here that the numbers do not hold.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

from planner_takeover import EVERY  # noqa: F401  First: sets thread counts before numpy.
import numpy as np
from scipy.spatial.transform import Rotation

import place_error
from against_recordings import closing
from collect_trajectories import ROBOT, reserved_piles
from other_targets import evaluation_piles
from so101 import arm_planner as planner
from so101.control_model.live_amodal import sight
from so101.pose_picture import PROFILES
from so101.trajectory_data import load_trajectory


def begin(data):
    global RIG
    place_error.begin(data)
    with np.load(PROFILES / 'dense_arm_visual_v1.npz', allow_pickle=False) as rig:
        RIG = json.loads(rig['meta'].item())['camera']


def study(folder):
    arm, recording = place_error.ARM, load_trajectory(Path(folder))
    ticks, joints = recording.observation_ticks, recording['joint_positions_rad'].astype(float)
    close = int(np.searchsorted(ticks, closing(recording['tick_phase'])))
    target, hands = recording.command['target_index'], np.array([arm.site(q) for q in joints[:close + 1]])
    away = np.linalg.norm(hands[:, :3] - hands[close, :3], axis=1) * 1e3
    fits = np.flatnonzero((away > 5) & (away < 60) & (np.arange(len(away)) > close - 90))
    rows = []
    for k in fits[np.unique(np.linspace(0, len(fits) - 1, 4).round().astype(int))] if len(fits) else []:
        poses = recording['body_poses_xyz_wxyz'][k].astype(float)
        cloud, turn = planner.Scene(recording.pile.part_bytes, poses, recording.static_boxes).clouds[target], Rotation.from_quat(np.roll(poses[target, 3:], -1)).as_matrix()
        own = (cloud - poses[target, :3]) @ turn
        middle = turn @ ((own.min(0) + own.max(0)) / 2) + poses[target, :3]
        link = recording['arm_poses_xyz_wxyz'][k, RIG['link']].astype(float)
        frame = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
        origin, basis = link[:3] + frame @ RIG['pos'], frame @ np.asarray(RIG['rot'])
        seen = np.array(sight(cloud, middle, origin, basis))
        way = (middle - origin) / np.linalg.norm(middle - origin)
        rows.append(np.r_[joints[k], seen, hands[k, 2], origin[2], way, (hands[k, 2] - hands[close, 2]) * 1e3, away[k], (hands[close, 2] - planner.TABLE_Z) * 1e3, np.ptp(cloud[:, 2]) * 1e3, int(recording.doc['pile_id'].split('_')[1])])
    return rows


def kernel(a, b, width):
    return np.exp(-np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0) / (2 * width ** 2 * a.shape[1]))


def fit(x, y, fresh, width, strength):
    middle = y.mean()
    return kernel(fresh, x, width) @ np.linalg.solve(kernel(x, x, width) + strength * np.eye(len(x)), y - middle) + middle


def predict(x, y, piles):
    """Prediction for every row from a fit on other piles."""
    names = np.random.default_rng(0).permutation(np.unique(piles))
    part, out = {name: i % 5 for i, name in enumerate(names)}, np.zeros(len(y))
    part = np.array([part[p] for p in piles])
    for judged in range(5):
        inside, trial = part != judged, part == (judged + 1) % 5
        scale = x[inside].std(0) + 1e-9
        z = (x - x[inside].mean(0)) / scale
        best = min(((np.abs(fit(z[inside & ~trial], y[inside & ~trial], z[trial], w, s) - y[trial]).mean(), w, s) for w in (.5, 1., 2., 4.) for s in (.001, .01, .1)))
        out[~inside] = fit(z[inside], y[inside], z[~inside], *best[1:])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--recordings', type=int, default=1500)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    if not args.out.exists():
        held, paths = set(reserved_piles(args.data)[0]) | set(evaluation_piles(args.data)), []
        for path in sorted((args.data / 'trajectories').glob('pile_*/traj_*/trajectory.json')):
            if path.parent.parent.name not in held and (doc := json.loads(path.read_bytes()))['command']['phrase'] == 'grasp' and doc['success'] and not doc['sft_exclusion'] and doc['robot_sha256'] == ROBOT[6:70]:
                paths.append(str(path.parent))
        picked = [paths[k] for k in np.random.default_rng(7).permutation(len(paths))[:args.recordings]]
        with multiprocessing.get_context('spawn').Pool(args.processes, begin, (args.data,)) as pool:
            np.savez(args.out, rows=np.array([row for rows in pool.imap_unordered(study, picked, chunksize=4) for row in rows]))
    rows = np.load(args.out)['rows']
    joints, seen, made, drop, away, place, tall, piles = rows[:, :6], rows[:, 6:15], rows[:, 15:20], rows[:, 20], rows[:, 21], rows[:, 22], rows[:, 23], rows[:, 24]
    print(len(rows), 'frames,', len(np.unique(piles)), 'piles; drop needed, mm, 5/50/95%:', np.percentile(drop, [5, 50, 95]).round(1), '; closing height above the table', np.percentile(place, [5, 25, 50, 75, 95]).round(1))
    groups = {'all': np.ones(len(rows), bool), 'closing under 15 mm above the table': place < 15, 'higher': place >= 15, 'piece under 5 mm': tall < 5, '5-20 mm away': away < 20, '40-60 mm away': away >= 40}
    for name, x in (('joints', joints), ("the policy's", np.c_[joints, seen]), ('worked out', np.c_[joints, seen, made])):
        off = predict(x, drop, piles) - drop  # Above zero: goes too low.
        print(f'\n{name}: error of the predicted drop, mm (middle size | over 4 mm too high | mean, above 0 too low)')
        for group, some in groups.items():
            print(f'  {group:<38} {some.sum():>5}  {np.median(np.abs(off[some])):.1f} | {np.mean(off[some] < -4):.0%} | {off[some].mean():+.1f}')


if __name__ == '__main__':
    main()
