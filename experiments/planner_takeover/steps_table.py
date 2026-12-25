"""Read planner_in_steps.py's results. usage: steps_table.py OUT [NAME ...]"""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

results = [json.loads(path.read_text()) for path in sorted(Path(sys.argv[1]).glob('*.json'))]
for result in results:
    if result['name'] in sys.argv[2:]:
        print(result['name'], result['kind'], result['one_go'], result['in_steps'])
        for row in result['steps']:
            print('  ', ' '.join(f'{key}={value:.1f}' if isinstance(value, float) else f'{key}={value}' for key, value in row.items()))
groups = defaultdict(list)
for result in results:
    groups[result['stage']].append(result)
idle = lambda row: row.get('works') and row['moved_mm'] < 2 and row['turned_deg'] < 2 and abs(row['jaw_moved_deg']) < 2 and not row['pressed']
for stage, rows in groups.items():
    both = [row for row in rows if row['one_go']['success'] and row['in_steps']['success']]
    extra = [row['in_steps']['seconds'] - row['one_go']['seconds'] for row in both]
    print(f"{stage}: {len(rows)} cases, one go {sum(r['one_go']['success'] for r in rows)}, in steps {sum(r['in_steps']['success'] for r in rows)}, "
          f"seconds {np.median([r['one_go']['seconds'] for r in both]):.1f} -> {np.median([r['in_steps']['seconds'] for r in both]):.1f}, extra median {np.median(extra):.1f} most {max(extra):.1f}; "
          f"idle steps {sum(idle(s) for r in rows for s in r['steps'])} of {sum(len(r['steps']) for r in rows)}; back from closing or lifting: "
          f"{sum(any(a.get('order_closed') and b['kind'] != 'carry on' for a, b in zip(r['steps'], r['steps'][1:])) for r in rows)}")
