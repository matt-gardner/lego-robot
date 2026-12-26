"""Do a policy's plans for two push goals of one state part as the planner's do? From the plans alone, nothing is played.

usage: push_parting_score.py SET PLANS.npz [PLANS.npz ...]     or: push_parting_score.py SET --check

SET is an evaluation set of continue_commands.py --around: groups of answers with the same state and piece but opposite goals.
PLANS.npz: ``ids``, the trajectory ids of the answers in SET (their folders' names), and ``plan_rad`` (answers, steps, 6): the
absolute joint targets in radians that the policy plans at that answer's decision frame, for that answer's goal, 30 a second, the
first one for 1/30 s after the decision: as ``plan_rad`` in the files of played attempts. Every sample drawn with the same noise for all
answers of a state, or several samples averaged, keeps chance out; say which.

For each pair of goals at least 110 degrees apart and each time t: d is the way from the planner's hand for goal B to its hand for goal A at
t, p the same for the policy. The score is p along d in units of d, over all pairs: sum(p.d) / sum(d.d). The planner itself has 1, a
policy that ignores the goal 0, one that takes the sides the wrong way round less than 0. ``across`` is the part of p that leads
elsewhere, in the same units. The range is from drawing the piles anew 2000 times (90 of 100). Fixed on 26 December 2026, before anything was
trained on opposite goals; whether a push arrives and works is for played attempts (push_side_score.py).
"""
import argparse
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path

import numpy as np

STEP_TICKS, TIMES, APART = 1 / 30 / .002, (.5, 1., 1.667), math.radians(110)


def groups_of(folder, arm):
    """``{state: [(id, angle of the goal seen from the piece, planner's joint targets for 50 steps)]}`` and the pile of each state."""
    found, piles = defaultdict(list), {}
    for path in sorted(folder.glob('trajectories/*/*/trajectory.json')):
        doc = json.loads(path.read_text())
        entry, asked = doc['correction'], doc['command']
        if entry['differs'] != 'opposite goal':
            continue
        with np.load(path.parent / 'motion.npz', allow_pickle=False) as file:
            told, times, bodies = file['requested_joint_targets_rad'], file['time_s'], file['body_poses_xyz_wxyz'][:, asked['target_index'], :2].astype(float)
        tick = entry['decision_tick']
        piece = bodies[int(np.searchsorted(np.rint(times / .002), tick))]
        ticks = np.minimum(np.rint(tick + STEP_TICKS * np.arange(1, 51)).astype(int) - 1, len(told) - 1)
        state = doc['pile_id'], entry['same_state']['id'], asked['target_index']
        found[state].append((path.parent.name, math.atan2(*(np.asarray(asked['goal_xy']) - piece)[::-1]), told[ticks]))
        piles[state] = doc['pile_id']
    return found, piles


def score(groups, piles, plans, arm):
    hands = lambda plan: np.array([arm.site(np.asarray(q, float))[:3] for q in plan])
    planner_hands = {name: hands(plan) for rows in groups.values() for name, _, plan in rows}
    policy_hands = {name: hands(plan) for name, plan in plans.items() if name in planner_hands}
    missing = [name for name in planner_hands if name not in policy_hands]
    pairs = []  # Pile, then for each time: p along d, d squared, across squared.
    for state, rows in groups.items():
        for (one, a, _), (two, b, _) in itertools.combinations(rows, 2):
            if abs((a - b + math.pi) % (2 * math.pi) - math.pi) < APART - 1e-6 or one in missing or two in missing:
                continue
            row = []
            for t in TIMES:
                k = min(round(t * 30), len(policy_hands[one]), 50) - 1
                d, p = planner_hands[one][k] - planner_hands[two][k], policy_hands[one][k] - policy_hands[two][k]
                along = p @ d
                row.append((along, d @ d, max(0., p @ p - along ** 2 / max(d @ d, 1e-12))))
            pairs.append((piles[state], row))
    return pairs, missing


def report(name, pairs, missing, seed=0):
    values, piles = np.array([row for _, row in pairs]), np.array([pile for pile, _ in pairs])
    names, rng = np.unique(piles), np.random.default_rng(seed)
    sums = np.array([values[piles == pile].sum(0) for pile in names])
    out = dict(plans=name, pairs=len(pairs), piles=len(names), without_a_plan=len(missing))
    for i, t in enumerate(TIMES):
        drawn = sums[rng.integers(len(names), size=(2000, len(names)))].sum(1)[:, i]
        out[f'{t:.1f} s'] = dict(score=round(float(sums[:, i, 0].sum() / sums[:, i, 1].sum()), 3), range=np.percentile(drawn[:, 0] / drawn[:, 1], [5, 95]).round(3).tolist(), across=round(float(math.sqrt(sums[:, i, 2].sum() / sums[:, i, 1].sum())), 3),
                                 planner_apart_mm=round(float(np.median(np.sqrt(values[:, i, 1])) * 1e3), 1), pairs_parting_the_right_way=round(float(np.mean(values[:, i, 0] > .1 * values[:, i, 1])), 2))
    print(json.dumps(out, indent=1))
    return out


def main():
    from collect_trajectories import ROBOT
    from so101 import arm_planner as planner
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('set', type=Path)
    parser.add_argument('plans', type=Path, nargs='*')
    parser.add_argument('--robots', type=Path, default=Path('/mnt/data/lego-planner-takeover/data/robot'))
    parser.add_argument('--check', action='store_true', help='score the planner itself, a plan that is the same for all goals, and the planner with its goals exchanged')
    args = parser.parse_args()
    arm = planner.Arm(str(args.robots / ROBOT))
    groups, piles = groups_of(args.set, arm)
    if args.check:
        own = {name: plan for rows in groups.values() for name, _, plan in rows}
        alike = {name: rows[0][2] for rows in groups.values() for name, _, _ in rows}
        turned = {rows[i][0]: rows[(i + 1) % 2][2] for rows in groups.values() if len(rows) == 2 for i in range(2)}
        for name, plans in (('the planner', own), ('the same whatever the goal', alike), ('goals exchanged', turned)):
            report(name, *score(groups, piles, plans, arm))
    for path in args.plans:
        with np.load(path, allow_pickle=False) as file:
            plans = dict(zip(map(str, file['ids']), file['plan_rad']))
        report(path.name, *score(groups, piles, plans, arm))


if __name__ == '__main__':
    main()
