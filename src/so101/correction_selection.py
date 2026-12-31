"""Which of a run's corrections to train on.

``describe`` turns one attempt's result of ``scripts/planner_takeover.py`` into one dict a decision, ``choose`` picks
from them and says why the others were left out. The rules:

- What the planner did must be what a picture can tell: not where the first grasp tried failed and a clearly different one
  was used, and not where nearly the same picture mostly gets a clearly different answer.
- Hands that rise more than ``MOST_RISE`` to get away are left out, unless nothing was in the way of a straight one.
- From one attempt a few of each ``moment``, each with the hand standing clearly elsewhere.
"""
import math

import numpy as np

FRAMES = 55  # Camera frames needed from the decision on: 50 targets and the frames around them.
SAME_GRASP, SAME_HAND = (.010, 20.), (.008, 10.)  # Metres and degrees.
STILL, SAME_RISE, MOST_RISE = .002, .008, .020  # Metres: the piece has not moved; two answers rise alike; the most a hand may rise.
AGREE_SHARE = 2 / 3  # Of the answers to nearly the same picture that must be nearly the same for one of them to count.
LOW, BESIDE = .030, .015  # Metres above the grasp, and level distance from it.
MOMENTS = {'hovering': 5, 'late': 4, 'close and lift': 1, 'early': 1}  # The most from one attempt. The loader draws from each by a fixed share.
DIFFERS = 'nearly the same hand, clearly different answer'
# Degrees, for the five arm joints: the usual change of a target since the last one applied before a decision, by its row in
# a plan. Training divides by it, so an answer many times as large would outweigh all others.
SPREAD_ROWS = 0, 1, 4, 9, 14, 29, 49
SPREADS = np.array([(.25, 1.66, 1.41, .29, .25), (.54, 1.65, 1.51, 1.12, .76), (2.1, 1.8, 2.1, 3.8, 2.9), (4.8, 2.5, 3.4, 8.4, 6.5), (7.5, 3.5, 4.8, 13., 10.), (15., 6.6, 9., 26., 21.), (24., 9.9, 13.7, 40., 32.)])
MOST_SPREADS = 8.  # As many as training takes (corrections.LARGEST); windows beyond are left out there one by one.
FARTHEST_ORDER = 1.5 * np.array([9., 7., 6., 9., 28.])  # Degrees that the target may be ahead of the joints; recordings stay within two thirds of it.


def spreads(targets, before):
    """The largest change of a target, in usual ones. ``targets`` are a plan's rows and ``before`` the target last applied, in radians."""
    rows = np.asarray(targets, float)[:50, :5]
    usual = np.stack([np.interp(np.arange(len(rows)), SPREAD_ROWS, joint) for joint in SPREADS.T], 1)
    return float((np.abs(np.degrees(rows - np.asarray(before, float)[:5])) / usual).max())


def degrees_between(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(2 * math.acos(min(1., abs(float(a @ b)) / np.linalg.norm(a) / np.linalg.norm(b))))


def near(a, b, limits):
    """Whether two poses (place, then wxyz) are within metres and degrees of each other."""
    return np.linalg.norm(np.subtract(a[:3], b[:3])) <= limits[0] and degrees_between(a[3:], b[3:]) <= limits[1]


def moment(row, over, beside):
    if row['kind'] == 'carry on':
        return 'close and lift'
    if row['decision'] < 2:
        return 'early'
    return 'hovering' if over < LOW and beside >= BESIDE else 'late'


def describe(result, kept):
    """One dict for each decision that could be saved. ``result`` is the json and ``kept`` the npz of an attempt."""
    found = []
    for row in result['decisions']:
        if not row['success']:
            continue
        k, tries = row['decision'], row['tries']
        sites, phases = kept[f'site_{k}'], kept[f'phase_{k}']
        closes = 0 if row['kind'] == 'carry on' else int(np.argmax(phases == 'close')) if (phases == 'close').any() else len(sites)
        way = sites[:max(1, closes)]
        hand, grasp = np.r_[sites[0], kept[f'arm_poses_{k}'][0][4, 3:]], tries[-1].get('grasp')
        ended = np.asarray(grasp[:3] if grasp else hand[:3])
        away = ended - hand[:3]
        first = next((other['grasp'] for other in tries if 'grasp' in other), grasp)
        found.append(dict(
            name=row['name'], decision=k, kind=row['kind'], stage=row['stage'], moved=row['moved_mm'] / 1e3, hand=hand, grasp=grasp, saved=row.get('saved'),
            moment=moment(row, -away[2], float(np.hypot(*away[:2]))), over=float(-away[2]), beside=float(np.hypot(*away[:2])), rise=float(way[:, 2].max() - way[0, 2]),
            reach=float(np.hypot(*ended[:2])), side=float(np.degrees(np.arctan2(away[1], away[0]) - np.arctan2(hand[1], hand[0])) % 360),
            spreads=spreads(kept[f'planner_{k}'], kept[f'applied_before_{k}']),
            order_ahead=float((np.abs(np.degrees(kept[f'applied_before_{k}'] - kept[f'joints_{k}'][0])[:5]) / FARTHEST_ORDER).max()),
            frames=len(sites), first_choice=grasp is None or near(first, grasp, SAME_GRASP), apart=row.get('mm_end')))
    return found


def alike(a, b):
    """Whether two decisions of one attempt show nearly the same."""
    return abs(a['moved'] - b['moved']) <= STILL and near(a['hand'], b['hand'], SAME_HAND)


def agree(a, b):
    """Whether two answers to nearly the same picture are nearly the same."""
    if (a['grasp'] is None) != (b['grasp'] is None):
        return False
    return a['grasp'] is None or near(a['grasp'], b['grasp'], SAME_GRASP) and abs(a['rise'] - b['rise']) <= SAME_RISE


def choose(rows, moments=MOMENTS):
    """``(chosen, {why: number left out})`` from one attempt's ``describe``."""
    left, fit = {}, []
    for row in rows:
        why = None
        if row['frames'] < FRAMES:
            why = 'too short'
        elif row['order_ahead'] > 1:
            why = 'the order was too far ahead of the hand'
        elif row['spreads'] > MOST_SPREADS:
            why = 'the answer changes too abruptly'
        elif not row['first_choice']:
            why = 'the nearest grasp failed, a clearly different one was used'
        elif row['kind'] not in ('straight', 'as recorded') and row['rise'] > MOST_RISE:
            why = 'rises too far'
        elif (others := [agree(row, other) for other in rows if other is not row and alike(row, other)]) and 1 + sum(others) < AGREE_SHARE * (1 + len(others)):
            why = DIFFERS
        if why:
            left[why] = left.get(why, 0) + 1
        else:
            fit.append(row)
    chosen = []
    for name, most in moments.items():
        taken = []
        for row in (row for row in fit if row['moment'] == name):
            if len(taken) < most and not any(near(row['hand'], other['hand'], SAME_HAND) for other in chosen + taken):
                taken.append(row)
        chosen += taken
    left['enough like it'] = len(fit) - len(chosen)
    return sorted(chosen, key=lambda row: row['decision']), left


def worth_asking(hands, target, most):
    """Up to ``most`` decision numbers to ask the planner about, judged only by where the hand stood at each (place, then wxyz).

    Every one stands clearly elsewhere. Low and beside the piece at ``target`` comes first, from the third decision on.
    """
    def order(k):
        away = np.asarray(hands[k][:3]) - target
        beside = float(np.hypot(*away[:2]))
        return k < 2, not (away[2] < LOW + .01 and beside >= BESIDE), k
    taken = []
    for k in sorted(range(len(hands)), key=order):
        if len(taken) < most and not any(near(hands[k], hands[other], SAME_HAND) for other in taken):
            taken.append(k)
    return sorted(taken)
