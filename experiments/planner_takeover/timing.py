"""Where the time of correct_attempts.py goes. usage: timing.py OUT [OUT ...]"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

for out in map(Path, sys.argv[1:]):
    spent, ways, tried = [], defaultdict(list), 0
    for path in sorted((out / 'decisions').glob('*.json')):
        rows = json.loads(path.read_text())['decisions']
        spent.append(sum(row['seconds'] for row in rows))
        tried += len(rows)
        for row in rows:
            ways['saved, first way' if row['success'] and len(row['tries']) == 1 else 'saved, 2-4 ways' if row['success'] and len(row['tries']) < 5 else 'saved, 5 or more' if row['success'] else 'not saved'].append(row['seconds'])
    report = json.loads((out / 'report.json').read_text()) if (out / 'report.json').exists() else {}
    run = report.get('this_run', {})
    print(f"{out}: {len(spent)} attempts, {tried} decisions, {run.get('minutes')} minutes with {run.get('processes')} processes, {report.get('chosen', {}).get('corrections')} chosen")
    if run:
        print(f"  processes busy {sum(spent) / 60 / run['minutes'] / run['processes']:.0%} of the time")
    print(f"  seconds per attempt: middle {np.median(spent):.0f}, one in ten over {np.percentile(spent, 90):.0f}, longest {max(spent):.0f}")
    for way, seconds in sorted(ways.items()):
        print(f'  {way}: {len(seconds)} decisions, {np.mean(seconds):.1f} s each, {sum(seconds) / sum(spent):.0%} of the time')
