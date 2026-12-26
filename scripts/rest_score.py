"""Does a plan turn the way the piece lies, and does it lead to the right place? For the scenes of the policy's own way from rest, from plans alone.

usage: rest_score.py DATA SET --plans NAME=PLANS.npz [NAME=PLANS.npz ...] [--processes 5]     or: rest_score.py DATA SET --check

SET: EVALUATION-ONLY-grasp-from-rest-20261226. In each scene the arm is the same to the bit and only the piece lies differently: as it was, so that the hand's turn is right already, or the opposite way.
PLANS.npz: ``ids``, the folder names of the answers in SET, and ``plan_rad`` (answers, steps, 6) or (answers, draws, steps, 6), absolute joint targets from that answer's decision frame on, 30 a second.
The first NAME is the base. A plan ends with its first order to shut the jaws, or its last row. Near (hand 20 to 80 mm from the grasp) and far (100 to 250 mm) are never put together.

follows  slope of the plan's turn on the turn the planner made, within scenes: 1 turns as the piece asks, 0 does the same whatever the piece does
stays    share of plans that turn under 10 degrees where the hand's turn is right already
turn     degrees between the plan's end and the nearest fitting grasp (jaws grip alike after half a turn, so at most 90)
place    level millimetres between the plan's end and the nearest fitting grasp; and how much too high, for near

Rules, fixed on 26 December 2026 before any plan on this set existed. Everything paired with the base, piles drawn anew 4000 times, 95 of 100. For near and for far:
TURN   PROGRESS if ``follows`` rises with its range above 0 and ``stays`` does not fall by more than 5 points on average; WORSE if ``follows`` falls with its range below 0, or ``stays`` falls by more than
       5 points with its range below 0; else UNDECIDED. A value of ``follows`` under 0.1 is called "hardly follows" even if it is progress.
PLACE  BETTER if ``place`` falls with its range below 0, WORSE if it rises with its range above 0; else UNDECIDED.
A run with the training set of this kind counts as helped by it if near has TURN PROGRESS or PLACE BETTER, and nothing near is WORSE.
States from which the planner itself is not within 10 mm and 10 degrees after the length of a plan are left out of turn and place, not of follows and stays.
Moments were taken from attempts of 670 and of 012363; results are also shown by source, as a model may look worse where its own attempts went wrong.
"""
import argparse
from collections import defaultdict
import json
import math
import multiprocessing
from pathlib import Path

from planner_takeover import at_frames  # First: sets thread counts before numpy.
import numpy as np

import place_error
from from_rest import Judge
from so101 import arm_planner as planner
from so101 import grasp_continuation as continuation
from so101.trajectory_data import load_trajectory
from turned_near_piece import closing_way

STAYS, ARRIVED = 10., (10., 10.)  # Degrees; millimetres level and degrees.


def turn_of(rows):
    """Degrees by which the closing way turns along ``rows`` of joints, added up."""
    ways = [closing_way(planner.rotation(place_error.ARM.site(np.asarray(q, float))[3:])) for q in rows]
    return math.degrees(sum((b - a + math.pi / 2) % math.pi - math.pi / 2 for a, b in zip(ways, ways[1:])))


def study(job):
    folder, plans = job
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry = recording.doc['correction']
    tick, phases, measured = entry['decision_tick'], recording['tick_phase'], recording['tick_joint_positions_rad']
    joints = measured[tick].astype(float)
    close = tick + int(np.flatnonzero(phases[tick:] == 'close')[0])
    poses = recording['body_poses_xyz_wxyz'][int(np.searchsorted(recording.observation_ticks, tick, side='right')) - 1].astype(float)
    judge, rows = Judge(recording, recording.command['target_index']), {}
    needed = turn_of([*measured[tick:close:17], measured[close]])
    for name, draws in {'planner': [at_frames(recording['requested_joint_targets_rad'], tick, 50)], **plans}.items():
        found = []
        for plan in draws:
            plan = np.asarray(plan, float)
            shut = continuation.shut(plan)
            rows_ = plan if shut is None else plan[:shut + 1]
            aim = judge(poses, rows_[-1])
            found.append((turn_of([joints, *rows_]), *((abs(aim['turn']), aim['level'], aim['high']) if aim else (math.nan,) * 3)))
        a = np.array(found)
        with np.errstate(all='ignore'):
            rows[name] = dict(turns=float(a[:, 0].mean()), stays=float((np.abs(a[:, 0]) < STAYS).mean()), turn=float(np.nanmean(a[:, 1])), place=float(np.nanmean(a[:, 2])), high=float(np.nanmean(a[:, 3])))
    arrives = rows['planner']['place'] < ARRIVED[0] and rows['planner']['turn'] < ARRIVED[1]
    if plans:
        rows.pop('planner')
    turned = entry['turned']
    return dict(id=folder.name, pile=recording.doc['pile_id'], scene=turned['id'], lie=turned['lie'], band=turned['band'], source='670' if 'step670' in turned['id'] else '012363', needed=needed, arrives=bool(arrives), rows=rows)


def slope_parts(rows, name):
    """For each pile: sum of planner's turn times plan's turn, and of the planner's squared, both from the middle of their scene."""
    scenes, parts = defaultdict(list), defaultdict(lambda: np.zeros(2))
    for row in rows:
        scenes[row['pile'], row['scene']].append(row)
    for (pile, _), some in scenes.items():
        need, does = (np.array([value(row) for row in some]) for value in (lambda row: row['needed'], lambda row: row['rows'][name]['turns']))
        parts[pile] += [((need - need.mean()) * (does - does.mean())).sum(), ((need - need.mean()) ** 2).sum()]
    return parts


def mean_parts(pairs):
    parts = defaultdict(lambda: np.zeros(2))
    for pile, value in pairs:
        if np.isfinite(value):
            parts[pile] += [value, 1.]
    return parts


def ratio(parts, base=None):
    """Sum over sum with its range; with ``base`` the difference of the two, piles drawn together."""
    piles = sorted(parts)
    a, b = np.array([parts[p] for p in piles]), None if base is None else np.array([base[p] for p in piles])
    drawn = np.random.default_rng(0).integers(len(piles), size=(4000, len(piles)))
    of = lambda v: v[..., 0] / v[..., 1]
    whole, some = of(a.sum(0)), of(a[drawn].sum(1))
    if b is not None:
        whole, some = whole - of(b.sum(0)), some - of(b[drawn].sum(1))
    return float(whole), *map(float, np.percentile(some, [2.5, 97.5]))


def measures(rows, name):
    fine = [row for row in rows if row['arrives']]
    return dict(follows=slope_parts(rows, name), stays=mean_parts([(row['pile'], 100 * row['rows'][name]['stays']) for row in rows if row['lie'] == 'right']),
                turn=mean_parts([(row['pile'], row['rows'][name]['turn']) for row in fine]), place=mean_parts([(row['pile'], row['rows'][name]['place']) for row in fine]),
                high=mean_parts([(row['pile'], row['rows'][name]['high']) for row in fine]))


def verdicts(step):
    follows, stays, place = step['follows'], step['stays'], step['place']
    if follows[2] < 0 or stays[0] < -5 and stays[2] < 0:
        turn = 'WORSE'
    else:
        turn = 'PROGRESS' if follows[1] > 0 and stays[0] >= -5 else 'UNDECIDED'
    return turn, 'BETTER' if place[2] < 0 else 'WORSE' if place[1] > 0 else 'UNDECIDED'


def report(rows, names, title, judged=True):
    print(f"\n{title}: {len({row['scene'] for row in rows})} scenes, {len(rows)} answers, {len({row['pile'] for row in rows})} piles; turn and place from {sum(row['arrives'] for row in rows)} answers")
    kept = {name: measures(rows, name) for name in names}
    words = lambda values, sign='': ' | '.join(f'{key} {value[0]:{sign}.{digits}f} [{value[1]:{sign}.{digits}f}, {value[2]:{sign}.{digits}f}]' for key, value in values.items() for digits in (2 if key == 'follows' else 1,))
    for name in names:
        own = {key: ratio(parts) for key, parts in kept[name].items()}
        print(f'  {name:<10}', words(own), '  hardly follows' if own['follows'][0] < .1 else '')
        if name != names[0]:
            step = {key: ratio(parts, kept[names[0]][key]) for key, parts in kept[name].items()}
            print(f'    against {names[0]}:', words(step, '+'), '=> TURN {}, PLACE {}'.format(*verdicts(step)) if judged else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('set', type=Path)
    parser.add_argument('--plans', nargs='+', default=[])
    parser.add_argument('--check', action='store_true', help="the planner's own answers in place of plans: a check of the ruler")
    parser.add_argument('--processes', type=int, default=5)
    parser.add_argument('--rows', type=Path, help='also write what was measured of each answer')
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
        rows = pool.map(study, [(folder, {name: plans[folder.name] for name, plans in given.items()}) for folder in folders], chunksize=4)
    if args.rows:
        args.rows.write_text(json.dumps(rows))
    names = list(given) or ['planner']
    for band in ('near', 'far'):
        some = [row for row in rows if row['band'] == band]
        report(some, names, band.upper())
        for source in ('670', '012363'):
            part = [row for row in some if row['source'] == source]
            if len({row['pile'] for row in part}) > 4:
                report(part, names, f"  {band}, moments from attempts of {source} (shown, not judged)", judged=False)


if __name__ == '__main__':
    main()
