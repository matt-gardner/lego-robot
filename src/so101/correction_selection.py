"""Which of a run's corrections to train on.

``describe`` turns one attempt's result of ``scripts/planner_takeover.py`` into one dict a decision, ``choose`` picks
from them and says why the others were left out. The rules:

- What the planner did must be what a picture can tell: not where the first grasp tried failed and a clearly different one
  was used, and not where the hand stands nearly the same twice but gets clearly different answers.
- Hands that rise more than ``MOST_RISE`` to get away are left out, unless nothing was in the way of a straight one.
- From one attempt a few of each group, each with the hand standing clearly elsewhere.
"""
import math

import numpy as np

FRAMES = 53  # Camera frames needed from the decision on: 50 targets and the frames around them.
SAME_GRASP, SAME_HAND = (.010, 20.), (.008, 10.)  # Metres and degrees.
STILL, SAME_RISE, MOST_RISE = .002, .008, .020  # Metres: the piece has not moved; two answers rise alike; the most a hand may rise.
LOW, BESIDE = .025, (.015, .060)  # Metres above the grasp, and level distance from it.
GROUPS = {'low and beside': 5, 'touching or after a miss': 3, 'hovering, other': 3, 'close and lift': 1, 'early': 1}  # The most from one attempt.
DIFFERS = 'nearly the same hand, clearly different answer'


def degrees_between(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(2 * math.acos(min(1., abs(float(a @ b)) / np.linalg.norm(a) / np.linalg.norm(b))))


def near(a, b, limits):
    """Whether two poses (place, then wxyz) are within metres and degrees of each other."""
    return np.linalg.norm(np.subtract(a[:3], b[:3])) <= limits[0] and degrees_between(a[3:], b[3:]) <= limits[1]


def group(row, over, beside):
    if row['kind'] == 'carry on':
        return 'close and lift'
    if row['stage'] != 'before contact':
        return 'touching or after a miss'
    if row['decision'] < 2:
        return 'early'
    return 'low and beside' if over < LOW and BESIDE[0] <= beside <= BESIDE[1] else 'hovering, other'


def describe(result, kept):
    """One dict for each decision that could be saved. ``result`` is the json and ``kept`` the npz of an attempt."""
    found = []
    for row in result['decisions']:
        if not row['success']:
            continue
        k, tries = row['decision'], row['tries']
        sites, phases = kept[f'site_{k}'], kept[f'phase_{k}']
        closes = int(np.argmax(phases == 'close')) if (phases == 'close').any() else len(sites)
        way = sites[:max(1, closes)]
        hand, grasp = np.r_[sites[0], kept[f'arm_poses_{k}'][0][4, 3:]], tries[-1].get('grasp')
        ended = np.asarray(grasp[:3] if grasp else hand[:3])
        away = ended - hand[:3]
        first = next((other['grasp'] for other in tries if 'grasp' in other), grasp)
        found.append(dict(
            name=row['name'], decision=k, kind=row['kind'], stage=row['stage'], moved=row['moved_mm'] / 1e3, hand=hand, grasp=grasp, saved=row.get('saved'),
            group=group(row, -away[2], float(np.hypot(*away[:2]))), over=float(-away[2]), beside=float(np.hypot(*away[:2])), rise=float(way[:, 2].max() - way[0, 2]),
            reach=float(np.hypot(*ended[:2])), side=float(np.degrees(np.arctan2(away[1], away[0]) - np.arctan2(hand[1], hand[0])) % 360),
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


def choose(rows, groups=GROUPS):
    """``(chosen, {why: number left out})`` from one attempt's ``describe``."""
    left, fit = {}, []
    for row in rows:
        why = None
        if row['frames'] < FRAMES:
            why = 'too short'
        elif not row['first_choice']:
            why = 'the nearest grasp failed, a clearly different one was used'
        elif row['kind'] != 'straight' and row['rise'] > MOST_RISE:
            why = 'rises too far'
        elif any(alike(row, other) and not agree(row, other) for other in rows if other is not row):
            why = DIFFERS
        if why:
            left[why] = left.get(why, 0) + 1
        else:
            fit.append(row)
    chosen = []
    for name, most in groups.items():
        taken = []
        for row in (row for row in fit if row['group'] == name):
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
        return k < 2, not (away[2] < LOW + .01 and BESIDE[0] <= beside <= BESIDE[1]), k
    taken = []
    for k in sorted(range(len(hands)), key=order):
        if len(taken) < most and not any(near(hands[k], hands[other], SAME_HAND) for other in taken):
            taken.append(k)
    return sorted(taken)
