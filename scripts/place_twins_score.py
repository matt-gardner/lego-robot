"""Does a policy open the jaws when the piece is lost, or lies at its goal, and keep them shut while it holds a piece that is not there yet? From its plans alone.

usage: place_twins_score.py SET [SET ...] --plans PLANS.npz [PLANS.npz ...]     or: place_twins_score.py SET [SET ...] --check

SETs are evaluation sets of continue_commands.py, made with --empty and with --now release --beside-goal. PLANS.npz as for push_parting_score.py: ``ids``, the
folder names of the answers in SET, and ``plan_rad`` (answers, steps, 6), the absolute joint targets that the policy plans at that answer's decision frame, 30 a second.

A plan opens within t if its jaw target rises more than ``OPENS`` above the last order before the decision at any step up to t. Asked are four things: opens after a miss, opens
after a loss on the way, stays shut while it holds the piece, and, for a piece that rests, opens at its goal and stays shut when the goal is elsewhere. A pair counts as told apart if both of
its plans are right: whoever always opens, or never, has 0 there. Ranges come from drawing the piles anew 2000 times (90 of 100). Fixed on 26 December 2026, before anything was
trained on such pairs. Whether the piece is then grasped and placed is for played attempts.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

STEP_TICKS, TIMES, OPENS = 1 / 30 / .002, (.5, 1.), .05  # Radians. Later than a second the planner has reached a goal that is 1 cm away, and opens there.
REOPENS, KEEPS = np.radians(6.), np.radians(3.)  # The thresholds of the grasp score.
RIGHT = dict(missed=True, dropped=True, holds=False, at=True, beside=False)


def pairs_of(folders):
    """``[(pile, {kind: (id, last jaw order, planner's jaw targets for 50 steps)})]`` of all complete pairs."""
    found, piles = defaultdict(dict), {}
    for folder in folders:
        for path in sorted(folder.glob('trajectories/*/*/trajectory.json')):
            doc = json.loads(path.read_text())
            entry = doc['correction']
            if 'twin' in entry:
                key, kind = entry['twin'], entry['made']
            elif str(entry.get('made')).startswith('at the goal'):
                key, kind = entry['same_state']['id'], 'at' if entry['differs'] == 'own' else 'beside'
            else:
                continue
            with np.load(path.parent / 'motion.npz', allow_pickle=False) as file:
                told = file['requested_joint_targets_rad'][:, 5]
            tick = entry['decision_tick']
            ticks = np.minimum(np.rint(tick + STEP_TICKS * np.arange(1, 51)).astype(int) - 1, len(told) - 1)
            found[key][kind] = path.parent.name, float(told[tick - 1]), told[ticks]
            piles[key] = doc['pile_id']
    return [(piles[key], pair) for key, pair in sorted(found.items()) if len(pair) == 2]


def opens(before, jaws, seconds):
    return bool((np.asarray(jaws, float)[:round(seconds * 30)] > before + OPENS).any())


def share(rows, rng):
    """``rows`` of (pile, right or not): share and range over piles."""
    names = sorted({pile for pile, _ in rows})
    sums = np.array([[sum(good for pile, good in rows if pile == name), sum(pile == name for pile, _ in rows)] for name in names], float)
    drawn = sums[rng.integers(len(names), size=(2000, len(names)))].sum(1)
    return dict(share=round(float(sums[:, 0].sum() / sums[:, 1].sum()), 2), of=len(rows), range=np.percentile(drawn[:, 0] / drawn[:, 1], [5, 95]).round(2).tolist())


def two_sided(whole, plans):
    """As for grasps (21f1f7ff's sets), so that the commands compare: opens by ``REOPENS`` within half a second where it should, plus keeps within ``KEEPS`` where it should, minus 1.

    0 for whoever always opens or never does; the planner need not have 1, as it opens slowly on a long way back to the piece: read a policy's number against
    the planner's (--check). The window of 1.5 s tells a policy that opens late from one that never does.
    """
    out = {}
    for name, one, other, seconds in (('lost or held', ('missed', 'dropped'), 'holds', .5), ('lost or held, within 1.5 s', ('missed', 'dropped'), 'holds', 1.5), ('at or beside the goal', ('at',), 'beside', .5)):  # Beside the goal the planner may have arrived after 1.5 s.
        rises = {side: [float(np.max(np.asarray(plans[pair[kind][0]], float)[:round(seconds * 30)]) - pair[kind][1]) for _, pair in whole for kind in pair if kind in kinds] for side, kinds in (('opens', one), ('keeps', (other,)))}
        if rises['opens']:
            opens_share, keeps_share = np.mean(np.array(rises['opens']) >= REOPENS), np.mean(np.array(rises['keeps']) < KEEPS)
            out[name] = dict(score=round(float(opens_share + keeps_share - 1), 2), opens=round(float(opens_share), 2), keeps=round(float(keeps_share), 2), pairs=len(rises['opens']))
    return out


def score(pairs, plans, seed=0):
    out, rng = {}, np.random.default_rng(seed)
    whole = [(pile, pair) for pile, pair in pairs if all(row[0] in plans for row in pair.values())]
    for t in TIMES:
        found = defaultdict(list)
        for pile, pair in whole:
            good = {kind: opens(before, plans[name], t) == RIGHT[kind] for kind, (name, before, _) in pair.items()}
            for kind, value in good.items():
                found[('opens ' if RIGHT[kind] else 'stays shut ') + dict(missed='after a miss', dropped='after a loss on the way', holds='while it holds the piece', at='at the goal', beside='beside the goal')[kind]].append((pile, value))
            found['pairs told apart: ' + ('at or beside the goal' if 'at' in pair else 'lost or held')].append((pile, all(good.values())))
        out[f'{t:.1f} s'] = {name: share(rows, rng) for name, rows in sorted(found.items())}
    return dict(pairs=len(whole), without_a_plan=len(pairs) - len(whole), as_for_grasps=two_sided(whole, plans), **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sets', type=Path, nargs='+')
    parser.add_argument('--plans', type=Path, nargs='+', default=[])
    parser.add_argument('--check', action='store_true', help='score the planner itself, jaws that never open, and jaws that always do')
    args = parser.parse_args()
    pairs = pairs_of(args.sets)
    if args.check:
        rows = [row for _, pair in pairs for row in pair.values()]
        for name, plans in (('the planner', {ident: jaws for ident, _, jaws in rows}), ('never opens', {ident: np.full(50, before) for ident, before, _ in rows}), ('always opens', {ident: np.full(50, before + .3) for ident, before, _ in rows})):
            print(name, json.dumps(score(pairs, plans), indent=1))
    for path in args.plans:
        with np.load(path, allow_pickle=False) as file:
            plans = {str(ident): plan[:, 5] for ident, plan in zip(file['ids'], file['plan_rad'])}
        print(path.name, json.dumps(score(pairs, plans), indent=1))


if __name__ == '__main__':
    main()
