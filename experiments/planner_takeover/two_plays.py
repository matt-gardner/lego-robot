"""Two players on the same starts: where does the one lose what the other wins? usage: two_plays.py FIRST_ERROR.jsonl NEW OLD [--starts both|all]

FIRST_ERROR: rows of first_error.py run WITHOUT --quick for both plays (their hand against the nearest fitting grasp at every decision up to the first closing). Paired by start and repeat. Fixed on 28 December before any row of NEW was seen:
turned away    at one decision within 10 degrees of the nearest fitting grasp and 60 mm of it, at the next over 20
came right     the other way round: over 20, then within 10
stood right    at some decision within 5 mm beside, 5 mm high and 15 degrees; ``and closed`` at that decision or the one after; ``never`` if the jaws are not shut before the end
first closing  beside, high, turn (middles and quarters); right place: 5 mm beside, 5 mm high; right turn: 30 degrees (the limits found with the winner)
The letters are first_error.py's. ``mainly``: for starts OLD wins and NEW loses.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from first_error import verdict

quarters = lambda values: '/'.join(f'{v:.1f}' for v in np.percentile(values, [25, 50, 75])) if len(values) else '-'


def facts(row):
    looks = [look for look in row['looks'] if look.get('judged', True)]
    hands = [(look['k'], look['hand']) for look in looks if look['hand']]
    near = lambda at: at['away'] <= 60
    away = right = chances = wrongs = 0
    for (k, a), (n, b) in zip(hands[:-1], hands[1:]):
        if n != k + 1 or not near(a):
            continue
        chances += abs(a['turn']) <= 10
        wrongs += abs(a['turn']) > 20
        away += abs(a['turn']) <= 10 and abs(b['turn']) > 20
        right += abs(a['turn']) > 20 and abs(b['turn']) <= 10
    stood = next((k for k, at in hands if at['level'] <= 5 and abs(at['high']) <= 5 and abs(at['turn']) <= 15), None)
    return dict(away=away, chances=chances, right=right, wrongs=wrongs, stood=stood is not None, closed_there=stood is not None and row['closings'] > 0 and looks[-1]['k'] - stood <= 1, never=not row['closings'],
                nearest=min((at['away'] for _, at in hands), default=None), letter=' '.join(verdict(row)))


def show(name, rows):
    some = [(row, facts(row)) for row in rows]
    n, closes = len(some), [row for row, _ in some if row['close']]
    total = lambda key: sum(fact[key] for _, fact in some)
    print(f"{name}: {n} attempts, {sum(row['success'] for row, _ in some)} succeed; never close {total('never')} ({total('never') / max(1, n):.0%}); first closing after {quarters([row['first_close'] for row, _ in some if row['closings']])} s")
    print(f"   turned away {total('away')} of {total('chances')} decisions well turned ({total('away') / max(1, total('chances')):.0%}); came right {total('right')} of {total('wrongs')} badly turned ({total('right') / max(1, total('wrongs')):.0%})")
    print(f"   stood right once {total('stood')} ({total('stood') / max(1, n):.0%}), closed there {total('closed_there')}; nearest it ever came (mm) {quarters([fact['nearest'] for _, fact in some if fact['nearest'] is not None])}")
    place = [at['level'] <= 5 and abs(at['high']) <= 5 for at in (row['close'] for row in closes)]
    turn = [abs(row['close']['turn']) <= 30 for row in closes]
    print(f"   first closing ({len(closes)} near a grasp): beside {quarters([row['close']['level'] for row in closes])}, high {quarters([row['close']['high'] for row in closes])}, turn {quarters([abs(row['close']['turn']) for row in closes])}; right place {np.mean(place) if place else 0:.0%}, right turn {np.mean(turn) if turn else 0:.0%}, both {np.mean([a and b for a, b in zip(place, turn)]) if place else 0:.0%}; pushed over 3 mm {np.mean([row['pushed'] > 3 for row, _ in some]):.0%}")
    first = [next((look for look in row['looks'] if look['pixels'] >= 150 and look['aim']), None) for row, _ in some]
    first = [look for look in first if look]
    print(f"   plan when first seen leads: beside {quarters([look['aim']['level'] for look in first])}, turn {quarters([abs(look['aim']['turn']) for look in first])} off")
    print('   first error:', Counter(fact['letter'] for row, fact in some if not row['success']).most_common(9))


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    print(len(rows), 'rows, errors', sum('error' in row for row in rows))
    runs = {name: {(row['start'], row['repeat']): row for row in rows if 'error' not in row and row['run'] == name} for name in sys.argv[2:4]}
    new, old = (runs[name] for name in sys.argv[2:4])
    both = sorted(set(new) & set(old), key=str)
    wins = Counter((bool(old[key]['success']), bool(new[key]['success'])) for key in both)
    print(f"{len(both)} starts played by both: both win {wins[True, True]}, only {sys.argv[3]} {wins[True, False]}, only {sys.argv[2]} {wins[False, True]}, neither {wins[False, False]}\n")
    for name, some in ((sys.argv[2], new), (sys.argv[3], old)):
        show(name, [some[key] for key in both] if both else list(some.values()))
    lost = [key for key in both if old[key]['success'] and not new[key]['success']]
    if lost:
        print(f'\nmainly: the {len(lost)} starts {sys.argv[3]} wins and {sys.argv[2]} loses')
        show(sys.argv[2], [new[key] for key in lost])
        show(sys.argv[3], [old[key] for key in lost])


if __name__ == '__main__':
    main()
