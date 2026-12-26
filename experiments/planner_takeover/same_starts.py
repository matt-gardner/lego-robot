"""Two weights on the same starts with the same seeds: what one gains and loses. usage: same_starts.py BEFORE AFTER

Folders with ``attempts.jsonl``. ``p`` is the two-sided sign test over the starts that differ. Attempts from one pile are not
independent, so the same test over piles stands beside it.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys


def sign(up, down):
    n = up + down
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def attempts(folder):
    rows = [json.loads(line) for line in (Path(folder) / 'attempts.jsonl').read_text().splitlines()]
    found = {json.dumps([row['command'], row['trajectory'], row['kind'], [(row.get('late') or {}).get(key) for key in ('phase', 'offset_s', 'occurrence')], row['number'], row['repeat'], row['seed']]): row for row in rows}
    if len(found) != len(rows):
        raise SystemExit(f'{folder}: {len(rows) - len(found)} attempts from the same start with the same seed')
    return found


if __name__ == '__main__':
    before, after = map(attempts, sys.argv[1:3])
    shared = before.keys() & after.keys()
    change, piles = Counter(), defaultdict(int)
    for key in shared:
        step = after[key]['success'] - before[key]['success']
        change[step] += 1
        piles[after[key]['pile']] += step
    better, worse = sum(net > 0 for net in piles.values()), sum(net < 0 for net in piles.values())
    print(f'{len(before)} and {len(after)} attempts, {len(shared)} from the same starts; succeed there {sum(before[key]["success"] for key in shared)} -> {sum(after[key]["success"] for key in shared)}')
    print(f'gained {change[1]}, lost {change[-1]}, net {change[1] - change[-1]:+d}, p {sign(change[1], change[-1]):.4f}; {len(piles)} piles: better {better}, worse {worse}, p {sign(better, worse):.3f}')
    if len(shared) < max(len(before), len(after)):
        print('NOT the same starts in both')
