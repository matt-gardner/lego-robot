"""New weights against 670 and against others, pair by pair: first closing (place, height, turn, time after arriving), second closings, never closing. usage: weights_pairs.py NEW OTHER ... (names after EVALUATION-ONLY-old-test-grasps-)"""
import json
from pathlib import Path
import sys

import numpy as np

from planner_takeover import read_attempts
from same_starts import sign

HOME = Path('/mnt/data/lego-planner-takeover')
START = 'EVALUATION-ONLY-old-test-grasps-'
rows = {}
for name in ('place-error', 'place-error-more-b', 'place-error-mean8', 'place-error-g'):
    for row in json.loads((HOME / 'work' / f'{name}.json').read_text()):
        if 'looks' in row and row['group'].startswith(START):
            rows[row['group'].removeprefix(START), row['name']] = row


def closings(attempt):
    """How often the jaws are told to shut anew."""
    from so101 import grasp_continuation as continuation
    told = np.asarray(attempt['requested'])[:, 5] if 'requested' in attempt else None
    return None if told is None else int((np.diff(np.r_[0, (told < continuation.SHUT).astype(int)]) == 1).sum())


def load(group):
    lines = [json.loads(line) for line in (HOME / (START + group) / 'attempts.jsonl').read_text().splitlines()]
    found = {}
    for attempt in read_attempts(HOME / (START + group)):
        line = next(line for line in lines if attempt['name'].endswith(line['attempt']))
        found[line['number'], line['repeat'], line['seed']] = dict(rows[group, attempt['name']], attempt=attempt)
    return found


def main():
    sets = {name: load(name) for name in sys.argv[1:]}
    new = sets[sys.argv[1]]
    print('keys of an attempt:', sorted(next(iter(new.values()))['attempt']))
    for part, test in (('late', lambda row: 'whole' not in row['kind']), ('from rest', lambda row: 'whole' in row['kind'])):
        print('==', part)
        for name, table in sets.items():
            some = [row for row in table.values() if test(row)]
            at = [row['at_shut'] for row in some if row['at_shut']]
            level, high, turn = (np.array([value(a) for a in at]) for value in (lambda a: np.hypot(a['along'], a['across']), lambda a: a['high'], lambda a: abs(a['turn'])))
            q = lambda v: np.percentile(v, [25, 50, 75]).round(1).tolist()
            print(f"  {name:<28} n {len(some)}, first closing: level {q(level)} mm, high {q(high)} mm (over +3: {(high > 3).sum()}, under -3: {(high < -3).sum()}), turn {q(turn)} deg; never {sum(row['shut_s'] is None for row in some)}")
        for name in sys.argv[2:]:
            for what, value in (('level', lambda a: np.hypot(a['along'], a['across'])), ('height off', lambda a: abs(a['high'])), ('turn', lambda a: abs(a['turn']))):
                step = np.array([value(new[key]['at_shut']) - value(sets[name][key]['at_shut']) for key in new.keys() & sets[name].keys() if test(new[key]) and new[key]['at_shut'] and sets[name][key]['at_shut']])
                up, down = int((step > 1).sum()), int((step < -1).sum())
                print(f"     against {name}: {what} at first closing, {len(step)} pairs: better {down}, worse {up}, p {sign(up, down):.3f}, middle change {np.median(step):+.1f}")


if __name__ == '__main__':
    main()
