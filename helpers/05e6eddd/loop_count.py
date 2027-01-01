"""loop_count.py ROUND   (r0002) Counts of one round from loop/plays and loop-held-work/log.jsonl: results, my moments, seconds of planner, audit, waiting, and age of each answer."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
B = Path('/mnt/data/lego-planner-takeover')
read = lambda p: [r for r in map(json.loads, p.read_text().splitlines()) if r['attempt'].startswith(sys.argv[1])]
plays, rows = read(B / 'loop/plays/attempts.jsonl'), read(B / 'other-commands/loop-held-work/log.jsonl')
print(len(plays), 'plays', dict(Counter((r['command'], bool(r['success'])) for r in plays)))
print(len(rows), 'failed ones of mine:', dict(Counter(r['note'] or 'moments' for r in rows)), [r['error'] for r in rows if r.get('error')])
moments = [(r['attempt'], a) for r in rows for a in r['answers']]
good = [a for _, a in moments if a['saved'] and not a['why']]
q = lambda name, x: print(name, len(x), 'median/90/worst', np.percentile(x, [50, 90, 100]).round(0) if x else '')
print(len(moments), 'moments', len(good), 'taught')
q('planner job s, taught', [a['planner_s'] for a in good]); q('planner job s, not taught', [a['planner_s'] for _, a in moments if a not in good])
q('waited s', [a['waited_s'] for _, a in moments]); q('answer s after its play', [a['since_play_s'] for a in good])
for n, a in moments: print(n, a['kind'], 'TAUGHT' if a in good else a['why'], a['planner_s'], a['waited_s'], a['since_play_s'])
