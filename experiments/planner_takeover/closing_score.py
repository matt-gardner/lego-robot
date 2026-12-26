"""Closing by arrival or by rhythm: three numbers for each set of weights, late attempts and those from rest apart. usage: closing_score.py ROWS.json [ROWS.json ...]

ROWS come from place_error.py. The first folder is what the others are paired with (same start, same seed).
good       share of ALL attempts whose hand is within 4 mm level, 4 mm high and 10 degrees of a fitting grasp when the jaws are first told to shut; never told counts as not good
never      share that never tells the jaws to shut
waits      seconds from the first look within 15 mm to that moment, middle; and its rank correlation with how far off the hand is then: 0 is closing by rhythm
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from planner_takeover import read_attempts

HOME = Path('/mnt/data/lego-planner-takeover')
rows = [row for name in sys.argv[1:] for row in json.loads(Path(name).read_text()) if 'looks' in row and 'EVALUATION' in row['group']]
seeds = {}
for group in {row['group'] for row in rows}:
    order = {attempt['name']: k for k, attempt in enumerate(read_attempts(HOME / group))}
    lines = [json.loads(line) for line in (HOME / group / 'attempts.jsonl').read_text().splitlines()]
    known = {line['attempt']: (line['number'], line['repeat'], line['seed']) for line in lines}
    for name in order:
        seeds[group, name] = next(value for key, value in known.items() if name.endswith(key))


def good(row):
    at = row['at_shut']
    return bool(at and np.hypot(at['along'], at['across']) < 4 and abs(at['high']) < 4 and abs(at['turn']) < 10)


def over_piles(pairs):
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(float(value))
    sums, sizes = np.array([sum(v) for v in piles.values()]), np.array([len(v) for v in piles.values()])
    drawn = np.random.default_rng(1).integers(len(sums), size=(4000, len(sums)))
    low, high = np.percentile(sums[drawn].sum(1) / sizes[drawn].sum(1), [2.5, 97.5])
    return f'{sums.sum() / sizes.sum():+.1%} [{low:+.1%}, {high:+.1%}]'


def ranks(values):
    return np.argsort(np.argsort(values))


table = defaultdict(dict)
for row in rows:
    table[row['group'], 'from rest' if 'whole' in row['kind'] else 'late'][row['start'], seeds[row['group'], row['name']]] = row
first = rows[0]['group']
for part in ('late', 'from rest'):
    for group in dict.fromkeys(row['group'] for row in rows):
        some = table[group, part]
        never = [row for row in some.values() if row['shut_s'] is None]
        waits = []
        for row in some.values():
            arrives = next((at['s'] for at in row['looks'] if np.linalg.norm([at['along'], at['across'], at['high']]) < 15), None)
            if arrives is not None and row['shut_s'] is not None and row['at_shut']:
                waits.append((row['shut_s'] - arrives, np.linalg.norm([row['at_shut'][key] for key in ('along', 'across', 'high')])))
        waits = np.array(waits)
        print(f"{part}, {group.removeprefix('EVALUATION-ONLY-old-test-grasps-')}: good {sum(map(good, some.values()))} of {len(some)} {over_piles([(row['pile'], good(row)) for row in some.values()])}; never {len(never)}; waits {np.percentile(waits[:, 0], [25, 50, 75]).round(1).tolist()} s, rank correlation {np.corrcoef(ranks(waits[:, 0]), ranks(waits[:, 1]))[0, 1]:+.2f} ({len(waits)}); succeed {sum(row['success'] for row in some.values())}")
        if group != first:
            shared = some.keys() & table[first, part].keys()
            step = [(some[key]['pile'], int(good(some[key])) - int(good(table[first, part][key]))) for key in shared]
            print(f'      good, against {first[32:]}, {len(shared)} pairs: gained {sum(s > 0 for _, s in step)}, lost {sum(s < 0 for _, s in step)}, {over_piles(step)}')
