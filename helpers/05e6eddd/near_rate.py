"""near_rate.py   Near list lines of work/far/near.jsonl tried in near-list-1: solved share, lines with and without goes_to_m apart, and why the others failed."""
import json
from collections import Counter
from pathlib import Path

B = Path('/mnt/data/lego-planner-takeover')
lines = {(r['pile'], r['piece']): r for r in map(json.loads, (B / 'work/far/near.jsonl').read_text().splitlines())}
tried, why = {}, {True: Counter(), False: Counter()}
for f in (B / 'other-commands/near-list-1/states').glob('*.json'):
    doc = json.loads(f.read_text())
    for r in doc['rows']:
        line = lines.get((doc['job'], r.get('piece')))
        if line is None:
            continue
        key, new = (doc['job'], r['piece']), 'goes_to_m' in line
        tried[key] = (new, line.get('goes_to_m'), tried.get(key, (0, 0, False))[2] or 'saved' in r)
        if 'saved' not in r:
            why[new][r['result'][:70]] += 1
for new in (False, True):
    got = [v for v in tried.values() if v[0] == new]
    print('with goes_to_m' if new else 'without', sum(v[2] for v in got), 'solved of', len(got), dict(why[new]))
for to in sorted({v[1] for v in tried.values() if v[0]}):
    got = [v for v in tried.values() if v[1] == to and v[0]]
    print('  reaches', to, sum(v[2] for v in got), 'of', len(got))
