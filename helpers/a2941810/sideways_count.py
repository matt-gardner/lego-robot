"""How many taught windows move the hand SIDEWAYS while it is low, before the jaws close? By size of the pile. CPU.
usage: sideways_count.py FILE.pkl ...    Rows: hand at most LOW mm above its lowest point of the plan, not closing in the first 10 rows; way sideways until the closing (or the plan's end)."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import quick

P, measure, sizes = Path(os.environ['LEGO_PLANNER']), quick.Quick(), {}


def pieces(pile):
    if pile not in sizes:
        file = P / 'data/piles' / pile / 'pile.json'
        doc = json.loads(file.read_text()) if file.exists() else {}
        sizes[pile] = len(doc.get('plan') or [])
    return sizes[pile]


table, piles, high = defaultdict(Counter), defaultdict(set), []
for name in sys.argv[1:]:
    for r in pickle.loads(Path(name).read_bytes()):
        if r['need'] is None:
            continue
        q = np.asarray(r['wanted'], float)  # Radians already.
        hand = np.array([measure.robot.hand(x)[:3] for x in q[::5]]) * 1000
        n, jaws = pieces(r['pile']), np.asarray(r['wanted'])[:, 5]
        size = '80+' if n >= 80 else '40-79' if n >= 40 else '<40' if n else '?'
        off, above = float(np.linalg.norm(hand[-1, :2] - hand[0, :2])), float(hand[0, 2] - hand[:, 2].min())
        kind = 'turned scenes' if name.startswith('turns-') else 'single'
        low = above <= 15
        table[kind, size][('low' if low else 'high') + (' <5' if off < 5 else ' 5-35' if off <= 35 else ' >35')] += 1
        if low and 5 <= off <= 35:
            piles[kind, size].add(r['pile'])
        high.append(hand[0, 2])
print('hand height mm, 5/50/95%', np.percentile(high, (5, 50, 95)).round(1))
for key in sorted(table):
    print(key, dict(sorted(table[key].items())), '| piles with low 5-35:', len(piles[key]))
