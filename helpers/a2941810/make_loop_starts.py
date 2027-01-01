"""Start list of a round of own plays for the mining loop (B, Dec 31): training tasks never played, one a pile, from rest and (grasps) from poses as on Matt's page.
Left out: ask-only piles, guard, probe, validation, held and upcoming piles, piles that judged weights; tasks played in any round so far or already in another loop-* list.
usage: make_loop_starts.py NAME GRASPS-REST GRASPS-ANY PLACES PUSHES SEED"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot

W, P, ROOT = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
name, (rest, anywhere, places, pushes, seed) = sys.argv[1], map(int, sys.argv[2:7])
read = lambda f: json.loads(Path(f).read_text())
report = Snapshot(ROOT / 'data/sft-audited-20261226').view.report
barred = {report['segments'][k]['trajectory'].split('/')[0] for k in report['validation_segments']} | set(report['validation_piles'])
barred |= set(read(P / 'results/turn-data/guard-piles-short-60.json')['piles']) | set(read(P / 'results/unused-piles/probe.json'))
barred |= {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)}
barred |= set(read(W / 'barred-piles.json')['barred'])
for pattern in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*'):
    barred |= {f.name for f in P.glob(pattern + '/trajectories/pile_*')} | {f.name for f in P.glob(pattern + '/data/trajectories/pile_*')}
for f in P.glob('other-commands/*EVALUATION-ONLY*/TEST.json'):
    barred |= {row['trajectory'].split('/')[0] for row in read(f)}
ask_only = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
played = set()
for f in P.glob('other-commands/*/attempts/attempts.jsonl'):
    if f.exists():
        played |= {(a['trajectory'], a['command']) for a in map(json.loads, open(f)) if 'trajectory' in a}
for f in P.glob('other-commands/loop-*/STARTS.json'):
    if f.parent.name == 'loop-3':  # Ended early for the standard test; what it did not play is free again.
        continue
    played |= {(a['trajectory'], a['command']) for a in read(f)}

draw, used, chosen = random.Random(seed), Counter(), []
pool = read(P / 'other-commands/practice-5/STARTS.json') + read(W / 'rl-starts-mixed.json')
first = len(read(P / 'other-commands/practice-5/STARTS.json'))
order = list(range(first)) + draw.sample(range(first, len(pool)), len(pool) - first)  # practice-5's tasks first, they are all untaught.
poses = [row['pose'] for row in read(P / 'other-commands/ways-d/STARTS.json')]
want, seen = {'grasp': rest + anywhere, 'place': places, 'push': pushes}, set()
for i in order:
    row = pool[i]
    pile, task = row['trajectory'].split('/')[0], (row['trajectory'], row['command'])
    if want.get(row['command'], 0) <= 0 or row['use'] != 'training' or row['pieces'] < int(os.environ.get('LEAST_PIECES', 0)) or pile in barred or ask_only(pile) or task in played or task in seen or used[pile] >= 1:
        continue
    seen.add(task)
    used[pile] += 1
    want[row['command']] -= 1
    chosen.append(dict(row, kind='whole', test_kind='whole', late=dict(phase='approach', offset_s=.034, occurrence=0), number=0, base=row['trajectory'], limit_s=30.))
by = {c: [r for r in chosen if r['command'] == c] for c in want}
grasps = draw.sample(by['grasp'], len(by['grasp']))
for k, row in enumerate(grasps[rest:]):
    row['pose'] = poses[k % len(poses)]
rows = grasps + by['place'] + by['push']
draw.shuffle(rows)
for k, row in enumerate(rows):
    row.update(name=f"{name}-{k:03}_{'any' if 'pose' in row else 'rest'}", seed=530000 + 1000 * seed + k)
folder = P / 'other-commands' / name
folder.mkdir(exist_ok=True)
(folder / 'STARTS.json').write_text(json.dumps(rows))
print(name, len(rows), Counter((r['command'], 'any' if 'pose' in r else 'rest') for r in rows), 'piles', len(used), '| barred piles', len(barred), '| still wanted', want, '| sources', Counter(r['source'] for r in rows))
