"""R4's play list: the 260 starts with the 50 in-hand ones of 05e6eddd spread evenly over the first 200, as ~190 are played in a round. The 260 alone stay in STARTS-260.json."""
import json, os
from pathlib import Path

D = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
old = D / 'dagger-4/STARTS-260.json'
if not old.exists():
    old.write_text((D / 'dagger-4/STARTS.json').read_text())
rows, hand = json.loads(old.read_text()), json.loads((D / 'in-hand-starts-4/STARTS.json').read_text())
assert len(rows) == 260 and len({r['name'] for r in rows + hand}) == len(rows) + len(hand)
mixed = []
for i, row in enumerate(hand):
    mixed += [row, *rows[3 * i:3 * i + 3]]
mixed += rows[3 * len(hand):]
assert len(mixed) == len(rows) + len(hand)
part = D / 'dagger-4/STARTS.tmp'
part.write_text(json.dumps(mixed)); part.replace(D / 'dagger-4/STARTS.json')
from collections import Counter
print(len(mixed), Counter((r['command'], r['test_kind']) for r in mixed[:190]))
