"""Are the wrong turns of a model chance or conviction? The same states planned with several noises. usage: near_right_noise.py WHY.json PLANS.npz MODEL [WHY's fields: near_right_still.py's rows with need_from_order_deg and way]

PLANS: run, attempt, decision (n), applied (n, 6), ``plan MODEL`` (n, noises, 50, 6). Roll: end of the plan against the order in force. Per state its middle over the noises and its spread. Fixed before the first file was seen:
chance        the spread within a state is larger than the spread of the states' middles about what is needed explains, and the middles are small (within 5 degrees of 0): it does not know and draws
conviction    the middle of a state lies over 5 degrees the wrong way with at least 7 of 8 noises on that side: it reads the lie wrongly
knows         slope of the middles on the need at least 0.5
Standing: hand under 2 mm of way in the last 0.5 s; moving: 10 mm or more.
"""
import json
from pathlib import Path
import sys

import numpy as np


def half_turn(degrees):
    return (degrees + 90) % 180 - 90


def slope(need, roll):
    return float(need @ roll / (need @ need))


def summary(name, need, rolls, attempts, rng):
    middle, count = np.median(rolls, axis=1), rolls.shape[1]
    groups = [np.flatnonzero(attempts == key) for key in sorted(set(attempts.tolist()))]
    drawn = [np.concatenate([groups[k] for k in rng.choice(len(groups), len(groups))]) for _ in range(2000)]
    low, high = np.percentile([slope(need[some], middle[some]) for some in drawn], [5, 95])
    within = rolls.std(axis=1, ddof=1)
    against = (np.sign(rolls) == -np.sign(need)[:, None]).sum(axis=1)
    wrong = (middle * need < 0) & (np.abs(middle) > 5) & (against >= np.ceil(count * 7 / 8))
    left = np.abs(half_turn(need[:, None] - rolls))
    print(f'{name:18} {len(need):>3} states {len(groups):>2} attempts | slope of the middles {slope(need, middle):5.2f} ({low:.2f} to {high:.2f}) | spread within a state {np.median(within):4.1f} (25/75%: {np.percentile(within, 25):.1f}/{np.percentile(within, 75):.1f}), of the middles {middle.std():4.1f}'
          f' | middles within 5 of 0: {np.mean(np.abs(middle) <= 5):.0%} | convinced the wrong way {wrong.sum()} | left: need {np.abs(need).mean():.1f}, one plan {left.mean():.1f}, the middle {np.abs(half_turn(need - middle)).mean():.1f} | plans over 10 the wrong way {np.mean((np.abs(rolls) > 10) & (rolls * need[:, None] < 0)):.0%}')
    return wrong


def main():
    rows = {(row['run'], row['attempt'], row['decision']): row for row in json.loads(Path(sys.argv[1]).read_text())}
    with np.load(sys.argv[2]) as file:
        keys = list(zip(file['run'].tolist(), file['attempt'].tolist(), [int(k) for k in file['decision']]))
        plans, applied = file[f'plan {sys.argv[3]}'], file['applied']
    known = [n for n, key in enumerate(keys) if key in rows]
    some = [rows[keys[n]] for n in known]
    need, way, attempts = np.array([row['need_from_order_deg'] for row in some]), np.array([row['way'] for row in some]), np.array([row['attempt'] for row in some])
    rolls = np.degrees(plans[known][:, :, -1, 4] - applied[known][:, None, 4])
    rng = np.random.default_rng(0)
    print(f'{sys.argv[3]}: {len(known)} of {len(keys)} states, {rolls.shape[1]} noises')
    wrong = summary('all', need, rolls, attempts, rng)
    for name, which in {'standing': way < 2, 'between': (way >= 2) & (way < 10), 'moving': way >= 10, 'need up to 5': np.abs(need) <= 5, 'need over 5': np.abs(need) > 5}.items():
        summary(name, need[which], rolls[which], attempts[which], rng)
    for n in np.flatnonzero(wrong | np.array(['0-410097' in key for key in attempts])):
        print('  ', attempts[n], some[n]['pile'], some[n]['decision'], 'convinced' if wrong[n] else '', 'need', round(need[n]), 'plans', np.sort(rolls[n]).round().astype(int).tolist())


if __name__ == '__main__':
    main()
