"""Left / right / stay before and after a drop list, for each set. usage: audit_balance.py AUDIT_DIR DROP.txt

Turn of the hand by the end of the plan (1.67 s), as the policy is asked for it: under 10 degrees is stay. Only hands upright at both ends. "tips" if a share moves by over 3 points, or left and right, equal before
within 5 points, part by more than that.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from audit_table import UPRIGHT, family, wrap

work, drop = Path(sys.argv[1]), set(Path(sys.argv[2]).read_text().split())
kept = {Path(job['folder']).name for job in json.loads((work / 'corrections-final.json').read_text())}
rows = [row for line in (work / 'corrections.jsonl').read_text().splitlines() for row in [json.loads(line)] if 'error' not in row and row['folder_name'] in kept]
groups = defaultdict(list)
for row in rows:
    if row['tilt'] < UPRIGHT and row['tilt_end'] < UPRIGHT:
        turned = wrap(row['facing_end'] - row['facing'])
        way = 'stay' if abs(turned) < 10 else 'left' if turned > 0 else 'right'
        for name in ('ALL CORRECTIONS', 'family: ' + family(row['set']), row['set']):
            groups[name].append((way, row['folder_name'] in drop))
print(f"{'':<52}     n  left/right/stay before     n  after      largest change")
for name, some in sorted(groups.items(), key=lambda item: (item[0] != 'ALL CORRECTIONS', not item[0].startswith('family'), item[0])):
    after = [way for way, gone in some if not gone]
    if len(some) < 20:
        continue
    a, b = Counter(way for way, _ in some), Counter(after)
    p, q = ([100 * c[way] / n for way in ('left', 'right', 'stay')] for c, n in ((a, len(some)), (b, len(after))))
    change = max(abs(x - y) for x, y in zip(p, q))
    tips = change > 3 or abs(p[0] - p[1]) <= 5 < abs(q[0] - q[1])
    print(f"{name:<52} {len(some):>5}  {p[0]:4.1f} {p[1]:4.1f} {p[2]:4.1f}      {len(after):>5}  {q[0]:4.1f} {q[1]:4.1f} {q[2]:4.1f}   {change:3.1f} {'TIPS' if tips else ''}")
