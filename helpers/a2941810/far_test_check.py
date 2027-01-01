"""Checks 05e6eddd's far test list against MY records and takes it over: other-commands/far-test-1, far-test.json, loop-skip.txt. usage: far_test_check.py [write]"""
from collections import Counter
import json, os, sys
from pathlib import Path
import numpy as np
from play_groups import group_of
W, P, R = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
lines = lambda f: [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
pile = lambda r: r['trajectory'].split('/')[0]
S = json.loads((P / 'work/far-test/STARTS.json').read_text())
plays = lines(P / 'loop/plays/attempts.jsonl')
fresh = json.loads((R / 'outputs/loop-1/fresh.json').read_text())
ans = {r['trajectory']: r for f in ('answered', 'answered-held') for r in lines(P / f'loop/{f}.jsonl')}
drawn_piece, drawn_pile = Counter(), Counter()
for i, a in fresh['about'].items():
    n = fresh['drawn'].get(i, 0)
    drawn_pile[pile(a)] += n
    drawn_piece[pile(a), ans.get(a['trajectory'], {}).get('target')] += n
older, old_piece = Counter(), Counter()
for name in (f"corrections/{os.environ['CORRECTIONS']}", 'sft-audited-20261226'):
    root = R / 'data' / name
    report = sorted(root.glob('**/revisions/*/*.json'), key=lambda f: f.stat().st_mtime)[-1]
    for r in json.loads(report.read_text())['recordings'].values():
        if pile(r) in {pile(s) for s in S}:
            older[pile(r)] += 1
            f = next((b / r['trajectory'] / 'trajectory.json' for b in (root / 'trajectories', R / 'data/trajectories', report.parents[3] / 'trajectories') if (b / r['trajectory'] / 'trajectory.json').exists()), None)
            if f:
                old_piece[pile(r), json.loads(f.read_text())['command'].get('target_index')] += 1
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
std = {pile(r) for f in (P / 'other-commands').glob('standard-*/STARTS.json') for r in json.loads(f.read_text())}
key = lambda r: (pile(r), r['target'])
print(len(S), 'names', len({r['name'] for r in S}), 'pieces', len({key(r) for r in S}), 'piles', len({pile(r) for r in S}), Counter(group_of(r) for r in S), Counter(r['command'] for r in S))
print('played before:', sum(r['name'] in {p['start'] for p in plays} for r in S), '| piece played:', sum(key(r) in {key(p) for p in plays} for r in S), '| piece drawn as a lesson:', sum(drawn_piece[key(r)] > 0 for r in S), '| piece in the older set:', sum(old_piece[key(r)] > 0 for r in S), '| barred pile:', sum(pile(r) in barred for r in S), '| standard pile:', sum(pile(r) in std for r in S))
print('lesson draws on the pile, median', np.median([drawn_pile[pile(r)] for r in S]), 'most', max(drawn_pile[pile(r)] for r in S), '| older recordings on the pile, most', max(older[pile(r)] for r in S))
for g, f in (('piece', 'piece_mm'), ('far', 'goal_mm')):
    v = [r.get(f) or 0 for r in S if group_of(r) == g]
    print(g, f, round(min(v)), round(max(v)))
if len(sys.argv) > 1:
    d = P / 'other-commands/far-test-1'
    d.mkdir(exist_ok=True)
    (d / 'EVALUATION-ONLY.txt').write_text('The far test of 262ce8a1 (Jan 1 16:25Z): 32 far pieces, 32 far goals, from rest. Never a loop task, never a lesson or correction on these piles.\n')
    (d / 'STARTS.json').write_text(json.dumps([dict(r, seed=620000 + i, number=0, limit_s=30.) for i, r in enumerate(S)]))
    (W / 'far-test.json').write_text(json.dumps(dict(names=[r['name'] for r in S], piles=sorted({pile(r) for r in S})), indent=1))
    skip = set((W / 'loop-skip.txt').read_text().split()) | {r['name'] for r in S}
    (W / 'loop-skip.txt').write_text('\n'.join(sorted(skip)) + '\n')
    print('WRITTEN, skip list', len(skip))
