"""Is a plan's end off along the camera's line of sight (distance misjudged) or across it? From plans alone, nothing is played.

usage: sight_score.py DATA SET --plans NAME=PLANS.npz [NAME=PLANS.npz ...] [--processes 5]     or: sight_score.py DATA SET --check

SET: evaluation set of grasps, by default meant for EVALUATION-ONLY-grasp-same-state-remade-final-20261225 (594 answers, 46 validation piles, hands 0 to 400 mm away). PLANS.npz: ``ids``, the folder
names of the answers in SET, and ``plan_rad`` (answers, steps, 6) or (answers, draws, steps, 6), absolute joint targets from that answer's decision frame on, 30 a second. The first NAME is the base.
The plan's end is its first order to shut the jaws, or its last row. It is held against the fitting grasp nearest to it. Level error, seen from above:
along    in the direction from the wrist camera to the middle of the piece; above 0 beyond it
across   at right angles; above 0 left
Hands over 250 mm away are left out: no plan reaches the piece from there. So are states from which the planner's own answer is still over 10 mm beside its grasp after the length of a plan:
there an end short of the piece says only that the way is long.

Rule, fixed on 26 December 2026, before any plan of the depth run existed. Main number: mean size of ``along`` with the hand 100 to 250 mm away, paired with the base, piles drawn anew 4000 times.
BETTER if the range of the change lies below 0, WORSE if above, else UNDECIDED. ``across`` is the control: if it shrinks as much, the model aims better altogether, which is no evidence for depth.
"""
import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

from planner_takeover import at_frames  # First: sets thread counts before numpy.
import numpy as np

import place_error
from from_rest import Judge
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory

BANDS = ((100, 250), (60, 100), (20, 60), (0, 20))
ARRIVED = 10.  # Millimetres level.


def study(job):
    folder, plans = job
    arm = place_error.ARM
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    if recording.command['phrase'] != 'grasp':
        return None
    tick, target = recording.doc['correction']['decision_tick'], recording.command['target_index']
    joints = recording['tick_joint_positions_rad'][tick].astype(float)
    poses = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1].astype(float)
    judge = Judge(recording, target)
    hand = judge(poses, joints)
    if hand is None:
        return None
    camera, middle = arm.site(joints, 'wrist_cam')[:3], judge.scene.centre(target)
    level = (middle - camera)[:2] / np.linalg.norm((middle - camera)[:2])
    rows = {}
    for name, draws in {'planner': [at_frames(recording['requested_joint_targets_rad'], tick, 50)], **plans}.items():
        found = []
        for plan in draws:
            shut = continuation.shut(np.asarray(plan, float))
            aim = judge(poses, plan[-1 if shut is None else shut])
            if aim:
                out = np.array(aim['site'][:2]) / np.linalg.norm(aim['site'][:2])
                off = aim['far'] * out + aim['left'] * np.array([-out[1], out[0]])
                found.append((off @ level, off @ [-level[1], level[0]], abs(aim['turn'])))
        if found:
            a = np.array(found)
            rows[name] = dict(along=float(np.abs(a[:, 0]).mean()), across=float(np.abs(a[:, 1]).mean()), signed_along=float(a[:, 0].mean()), signed_across=float(a[:, 1].mean()), turn=float(a[:, 2].mean()))
    arrives = 'planner' in rows and np.hypot(rows['planner']['along'], rows['planner']['across']) < ARRIVED
    if plans:
        rows.pop('planner', None)
    return dict(id=folder.name, pile=recording.doc['pile_id'], away=hand['away'], rows=rows, arrives=bool(arrives))


def over_piles(pairs):
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    sums, sizes = np.array([sum(v) for v in piles.values()]), np.array([len(v) for v in piles.values()])
    drawn = np.random.default_rng(0).integers(len(sums), size=(4000, len(sums)))
    return sums.sum() / sizes.sum(), *np.percentile(sums[drawn].sum(1) / sizes[drawn].sum(1), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('set', type=Path)
    parser.add_argument('--plans', nargs='+', default=[])
    parser.add_argument('--check', action='store_true', help="the planner's own answers in place of plans: a check of the ruler")
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    if bool(args.plans) == args.check:
        parser.error('either --plans or --check')
    given = {}
    for words in args.plans:
        name, path = words.split('=', 1)
        with np.load(path, allow_pickle=False) as file:
            plan = np.asarray(file['plan_rad'], float)
            given[name] = dict(zip(map(str, file['ids']), plan if plan.ndim == 4 else plan[:, None]))
    folders = [path.parent for path in sorted(args.set.glob('trajectories/*/*/trajectory.json'))]
    if given:
        whole = [folder for folder in folders if all(folder.name in plans for plans in given.values())]
        print(len(folders) - len(whole), 'answers without a plan from everyone, left out')
        folders = whole
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool:
        found = [row for row in pool.map(study, [(folder, {name: plans[folder.name] for name, plans in given.items()}) for folder in folders], chunksize=4) if row]
    names = list(given) or ['planner']
    found = [row for row in found if len(row['rows']) == len(names)]
    print(sum(not row['arrives'] for row in found), 'of', len(found), 'states left out: the planner itself is not there at the end of a plan')
    found = [row for row in found if row['arrives']]
    for low, high in BANDS:
        some = [row for row in found if low <= row['away'] < high]
        if not some:
            continue
        print(f"\nhand {low}-{high} mm away: {len(some)} states, {len({row['pile'] for row in some})} piles; mm, degrees [95% over piles]")
        for name in names:
            words = [f"{key} {{:.1f}} [{{:.1f}}, {{:.1f}}]".format(*over_piles([(row['pile'], row['rows'][name][key]) for row in some])) for key in ('along', 'across', 'signed_along', 'signed_across', 'turn')]
            print(f'  {name:<12}', ' | '.join(words))
            if name != names[0]:
                step = {key: over_piles([(row['pile'], row['rows'][name][key] - row['rows'][names[0]][key]) for row in some]) for key in ('along', 'across', 'turn')}
                print(f'    against {names[0]}:', ' | '.join(f'{key} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for key, v in step.items()), end='')
                print(f"   ALONG IS {'BETTER' if step['along'][2] < 0 else 'WORSE' if step['along'][1] > 0 else 'UNDECIDED'}" if (low, high) == BANDS[0] else '')


if __name__ == '__main__':
    main()
