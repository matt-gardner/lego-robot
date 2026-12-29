"""At most four corrections a task, and one "stands ready" a try. usage: rest_cap.py RESULTS [--most 4]

RESULTS is one of rl-list.sh, not yet CLOSED. Rewrites its use.txt, frames.json, kinds.json and sha256.txt; what goes stands in over-the-limit.txt. Of a task (pile and piece) the kinds take turns, different tries before a second one of the same;
"under way" ones that turn farthest first (frames.json).
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('results', type=Path)
parser.add_argument('--most', type=int, default=4)
args = parser.parse_args()
use, turns = set((args.results / 'use.txt').read_text().split()), json.loads((args.results / 'frames.json').read_text())
tasks, out = defaultdict(lambda: defaultdict(list)), []
for row in map(json.loads, (args.results / 'rows.jsonl').read_text().splitlines()):
    if row['id'] in use:
        attempt = '-'.join(row['id'].split('attempts-')[1].split('-')[:4])
        tasks[row['pile'], row['target']]['ready' if 'stands ready' in row['made'] else 'way'].append((attempt, abs(turns.get(row['id'], {}).get('turn', 0.)), row['id']))
for kinds in tasks.values():
    ready, seen = [], set()
    for attempt, _, name in sorted(kinds['ready']):
        if attempt in seen:
            out.append(name)
        else:
            ready.append(name)
            seen.add(attempt)
    way = [name for _, _, name in sorted(kinds['way'], key=lambda row: -row[1])]
    kept = [name for pair in zip(ready + [None] * len(way), way + [None] * len(ready)) for name in pair if name]
    out += kept[args.most:]
keep, sums = sorted(use - set(out)), {row['id']: row['sha256'] for row in map(json.loads, (args.results / 'rows.jsonl').read_text().splitlines())}
(args.results / 'over-the-limit.txt').write_text(''.join(f'{name}\n' for name in out))
(args.results / 'use.txt').write_text(''.join(f'{name}\n' for name in keep))
for name in ('frames.json', 'kinds.json'):
    whole = json.loads((args.results / name).read_text())
    (args.results / name).write_text(json.dumps({key: value for key, value in whole.items() if key in keep}, indent=0))
digest = hashlib.sha256(''.join(f'{name} {sums[name]}\n' for name in keep).encode()).hexdigest()
(args.results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
print(len(use), 'usable,', len(out), 'over the limit, left', len(keep), 'on', len(tasks), 'tasks; sha256', digest)
