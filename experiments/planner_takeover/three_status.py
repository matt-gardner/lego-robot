"""What turn_data.py --three has so far. usage: three_status.py STATES_DIR [--rows]"""
import json
import sys
from collections import Counter
from pathlib import Path

counts, seconds, scenes, saved, piles, kinds = Counter(), [], 0, 0, set(), Counter()
for path in sorted(Path(sys.argv[1]).glob('*.json')):
    job = json.loads(path.read_text())
    done = [row for row in job['rows'] if row.get('saved')]
    if job['seconds'] > 3:
        seconds.append(job['seconds'])
    saved += len(done)
    if len(done) >= 2:
        scenes += 1
        piles.add(job['recording'].split('/')[0])
        kinds[done[0].get('scene')] += 1
    counts.update(row['result'][:70] for row in job['rows'])
    if '--rows' in sys.argv and job['seconds'] > 8:
        print([(row.get('wanted') and round(row['wanted']), row.get('least_deg'), row.get('roll'), row.get('scene'), row.get('turns_deg'), row.get('closes_after_s'), row['result'][:40]) for row in job['rows']])
    for row in job['rows']:
        if 'trace' in row and '--rows' in sys.argv:
            print(row['trace'][-300:])
print(f"scenes with a stay and a turn {scenes} from {len(piles)} piles {dict(kinds)}, recordings {saved}; moments tried {len(seconds)} at {sum(seconds) / max(1, len(seconds)):.0f} s on average\n{counts.most_common(14)}")
