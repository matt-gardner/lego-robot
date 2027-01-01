"""R6's list: the new whole starts of round_starts.py and the 50 places in hand that never played, evenly mixed. usage: list6.py NEW.json"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
new = json.loads(Path(sys.argv[1]).read_text())
hand = [r for r in json.loads((P / 'dagger-5/STARTS.json').read_text()) if r['test_kind'] == 'in hand']
played = {json.loads(line)['start'] for d in ('dagger-4', 'dagger-5') for line in open(P / d / 'attempts/attempts.jsonl')}
assert len(hand) == 50 and not {r['name'] for r in hand} & played
rows, kind = new + hand, lambda r: (r['command'], r['test_kind'], r['pieces'] >= 40 if r['test_kind'] == 'whole' else None)
count, seen, order = Counter(map(kind, rows)), Counter(), []
for i, r in enumerate(rows):
    order.append(((seen[kind(r)] + .5) / count[kind(r)], i))
    seen[kind(r)] += 1
rows = [rows[i] for _, i in sorted(order)]
barred = set(json.loads(Path('barred-piles.json').read_text())['barred'])  # The guard piles are among them.
assert not {r['trajectory'].split('/')[0] for r in rows} & barred and len({r['name'] for r in rows}) == len(rows) and len({(r['name'], r['number'], r['seed']) for r in rows}) == len(rows)
(P / 'dagger-6/STARTS.json').write_text(json.dumps(rows))
tell = lambda some: dict(Counter(f"{r['command']}, {r['test_kind']}" for r in some))
print(len(rows), tell(rows), '| the first 170:', tell(rows[:170]), '| piles', len({r['trajectory'].split('/')[0] for r in rows}))
