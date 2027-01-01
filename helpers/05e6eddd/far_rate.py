"""far_rate.py WORK   How many far places the planner solved, by distance of the far end from the robot, and why not the others. Read only."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

work, found = Path('/mnt/data/lego-planner-takeover/other-commands') / sys.argv[1], defaultdict(list)
for path in (work / 'states').glob('*.json'):
    for row in json.loads(path.read_text())['rows']:
        if 'far' in row:
            mm = row[f"{row['far']}_mm"]
            band = next((f'{a}-{b}' for a, b in ((0, 280), (280, 300), (300, 330), (330, 350), (350, 400)) if a <= mm < b))
            found[row['far'], band].append(row['result'])
for key, results in sorted(found.items()):
    why = Counter(r.replace('not answered: ', '').replace('no plan: ', '') for r in results if r != 'saved')
    print(*key, 'mm:', results.count('saved'), 'of', len(results), '|', ', '.join(f'{k} {n}' for k, n in why.most_common(6)))
