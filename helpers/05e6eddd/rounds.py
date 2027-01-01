"""rounds.py FIRST   Places of each loop round from FIRST on, the three groups apart; and the newest lines of the run logs, undrawn far answers and Matt's queue. Read only."""
import json
import sys
from collections import Counter
from pathlib import Path

B, A = Path('/mnt/data/lego-planner-takeover'), Path('/tmp/audit/ret')
won, tried, names = Counter(), Counter(), set()
for r in map(json.loads, (B / 'loop/plays/attempts.jsonl').read_text().splitlines()):
    if r.get('round', 0) >= int(sys.argv[1]) and r['command'] == 'place':
        key = r['round'], r.get('far') or 'ordinary'
        tried[key] += 1
        won[key] += bool(r['success'])
        names.add((r.get('weights') or {}).get('name'))
print({key: f'{won[key]}/{n}' for key, n in sorted(tried.items())}, names)
for log in ('loop-worker', 'tasks-11'):
    if (A / f'{log}.log').exists():
        print(log, *(A / f'{log}.log').read_text().splitlines()[-1:])
for work in ('far-list-try', 'near-list-1'):
    print(work, 'undrawn', len(list((B / 'other-commands' / work).glob('trajectories/*/traj_*'))) - len(Path(f'/tmp/sheets-{work}-audit/shown.txt').read_text().split()))
queue = B / 'work/matt-queue'
print('Matt open:', [p.name for p in queue.glob('2*.json') if p.name.count('.') == 1 and not p.with_suffix('.place.json').exists()], '| STOP', (B / 'loop/STOP').exists())
