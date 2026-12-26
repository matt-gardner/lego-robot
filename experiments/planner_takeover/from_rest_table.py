"""Tables from from_rest.py. usage: from_rest_table.py ROWS.json"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

rows = [row for row in json.loads(Path(sys.argv[1]).read_text()) if 'error' not in row]
BANDS = ((250, 999), (150, 250), (100, 150), (60, 100), (45, 60), (20, 45), (0, 20))


def name(row):
    return 'recordings' if row['kind'] == 'recording' else ('670, training piles' if row['group'].startswith('attempts-') else row['group'].replace('EVALUATION-ONLY-old-test-grasps-', '') + ', the 106')


def middle(pairs):
    """Middle value and its 95% range when whole piles are drawn again."""
    piles = defaultdict(list)
    for pile, value in pairs:
        piles[pile].append(value)
    piles, rng = list(piles.values()), np.random.default_rng(0)
    drawn = [np.median(np.concatenate([piles[k] for k in rng.integers(len(piles), size=len(piles))])) for _ in range(1000)]
    return f'{np.median([v for _, v in pairs]):5.1f} [{np.percentile(drawn, 2.5):4.1f},{np.percentile(drawn, 97.5):5.1f}]'


groups = defaultdict(list)
for row in rows:
    groups[name(row)].append(row)
    if row['kind'] != 'recording':
        groups[name(row) + (', succeeded' if row['success'] else ', failed')].append(row)

for group, some in groups.items():
    print(f"\n===== {group}: {len(some)} attempts, {len({row['pile'] for row in some})} piles")
    print('plan by distance of the hand (first decision in each band)\n  hand is mm away   n  | plan ends: level mm            turn deg             high mm | level > 10  turn > 15  both | hand now: level, turn')
    for low, high in BANDS:
        got = []
        for row in some:
            look = next((l for l in row['looks'] if l['hand'] and l['aim'] and low <= l['hand']['away'] < high), None)
            if look:
                got.append((row['pile'], look))
        if len(got) < 6:
            continue
        level, turn = np.array([l['aim']['level'] for _, l in got]), np.abs([l['aim']['turn'] for _, l in got])
        print(f"  {low:>3}-{high:<3}          {len(got):>4}  | {middle([(p, l['aim']['level']) for p, l in got])}  {middle([(p, abs(l['aim']['turn'])) for p, l in got])}  {np.median([l['aim']['high'] for _, l in got]):6.1f} | {np.mean(level > 10):4.0%}  {np.mean(turn > 15):4.0%}  {np.mean((level > 10) & (turn > 15)):4.0%} | {np.median([l['hand']['level'] for _, l in got]):5.1f}  {np.median([abs(l['hand']['turn']) for _, l in got]):4.1f}")
    print('plan by number of the decision (0.5 s each)')
    for n in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15):
        got = [row['looks'][n] for row in some if len(row['looks']) > n and row['looks'][n]['aim'] and row['looks'][n]['hand']]
        if len(got) > 5:
            print(f"  {n:>2}: {len(got):>4}  hand away {np.median([l['hand']['away'] for l in got]):5.0f} | plan ends level {np.median([l['aim']['level'] for l in got]):5.1f} turn {np.median([abs(l['aim']['turn']) for l in got]):5.1f} high {np.median([l['aim']['high'] for l in got]):5.1f} | closes in it {np.mean([l['closes'] for l in got]):.0%}")
    # Within one attempt: does what is wrong at first stay wrong?
    pairs = []
    for row in some:
        early = next((l for l in row['looks'] if l['hand'] and l['aim'] and l['n'] >= 1 and l['hand']['away'] < 250), None)
        late = [l for l in row['looks'] if l['hand']]
        if early and late:
            pairs.append((abs(early['aim']['turn']), abs(late[-1]['hand']['turn']), early['aim']['level'], late[-1]['hand']['level'], np.hypot(early['aim']['far'] - late[-1]['hand']['far'], early['aim']['left'] - late[-1]['hand']['left'])))
    if len(pairs) > 10:
        a = np.array(pairs)
        rank = lambda x, y: np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
        print(f"plan when first within 250 mm against the hand at the last look ({len(a)}): turn {np.median(a[:, 0]):.0f} -> {np.median(a[:, 1]):.0f} deg, rank correlation {rank(a[:, 0], a[:, 1]):.2f}; of {np.sum(a[:, 0] > 15)} over 15 deg then, {np.sum((a[:, 0] > 15) & (a[:, 1] > 15))} are at the end, of {np.sum(a[:, 0] <= 15)} right then {np.sum((a[:, 0] <= 15) & (a[:, 1] > 15))}; level {np.median(a[:, 2]):.1f} -> {np.median(a[:, 3]):.1f} mm, rank correlation {rank(a[:, 2], a[:, 3]):.2f}")
    # First moment low beside the piece, and what came of it.
    near = [next((l for l in row['looks'] if l['hand'] and l['hand']['away'] < 80), None) for row in some]
    near = [l for l in near if l]
    print(f"hand within 80 mm in {len(near)} of {len(some)}; first look there: level {np.median([l['hand']['level'] for l in near]):.1f} mm, turn {np.median([abs(l['hand']['turn']) for l in near]):.0f} deg, far {np.mean([l['hand']['far'] for l in near]):+.1f}, left {np.mean([l['hand']['left'] for l in near]):+.1f}")
    span = [l for row in some for l in row['looks'] if l['hand'] and 20 <= l['hand']['away'] < 80]
    both = [l for l in span if abs(l['hand']['turn']) > 15 and l['hand']['level'] > 10]
    print(f"decisions with the hand 20-80 mm away: {len(span)}, {len(span) / len(some):.1f} an attempt; off in both turn (> 15) and level (> 10): {len(both)} in {sum(any(l in both for l in row['looks']) for row in some)} attempts; turn only {sum(abs(l['hand']['turn']) > 15 and l['hand']['level'] <= 10 for l in span)}; level only {sum(abs(l['hand']['turn']) <= 15 and l['hand']['level'] > 10 for l in span)}")
