"""The final start list of a round: new starts (other told pieces) and the base list, evenly mixed, the new ones a little earlier so that all of them play. Names, content hashes and doubles are looked at for every row.
usage: final_starts.py dagger-8 PART/OF NEW.json ...      PART/OF: which share of the new ones, drawn by chance, e.g. 0/2"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.sft_view import SftView, current, upcoming_piles

name, (part, of), files = sys.argv[1], map(int, sys.argv[2].split('/')), sys.argv[3:]
folder = P / 'other-commands' / name
new = [row for file in files for row in json.loads(Path(file).read_text())]
new = [new[i] for i in np.random.default_rng(20261229).permutation(len(new))][part::of]
base = json.loads((folder / 'STARTS-base.json').read_text())
kind = lambda r: (r['command'], '80+' if r['pieces'] >= 80 else '40-79' if r['pieces'] >= 40 else 'under 40')
rows = []
for own, pace in ((new, .8), (base, 1.)):
    count, seen = Counter(map(kind, own)), Counter()
    for r in own:
        rows.append(((seen[kind(r)] + .5) / count[kind(r)] * pace, len(rows), r))
        seen[kind(r)] += 1
rows = [r for *_, r in sorted(rows, key=lambda x: x[:2])]
views = [SftView(DATA / s / 'revisions' / current(DATA / s)) for s in ('sft-audited-20261226', 'sft')]
held = {v.report['segments'][k]['trajectory'] for v in views for k in v.report['validation_segments']}
shas = set(upcoming_piles(DATA / 'sft').values()).union(*(v.report['validation_piles'].values() for v in views)) | {r['pile_sha256'] for v in views for r in v.report['reserved_entries']} | {r['pile_sha256'] for v in views for r in v.report['recordings'].values() if r['trajectory'] in held}
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
for r in rows:
    doc = json.loads((P / r.get('recordings', 'data') / 'trajectories' / r['trajectory'] / 'trajectory.json').read_text())
    assert doc['pile_id'] == r['trajectory'].split('/')[0] and doc['pile_id'] not in barred and doc['pile_sha256'] not in shas, ('not allowed', r['name'])
    assert doc['command']['target_index'] == r['target'] and doc.get('success'), r['name']
earlier = [r for f in P.glob('other-commands/dagger-*/STARTS*.json') if f.parent != folder for r in json.loads(f.read_text())]
key = lambda r: (r['command'], r['trajectory'].split('/')[0], r['target'])
double = {key(r) for r in rows} & {key(r) for r in earlier if r['test_kind'] == 'whole'}
assert not double, sorted(double)[:3]
assert len({r['name'] for r in rows}) == len(rows) == len({r['seed'] for r in rows}) == len({key(r) for r in rows})
(folder / 'STARTS.json').write_text(json.dumps(rows, indent=1))
print(name, len(rows), 'starts,', len(new), 'new |', len({r['trajectory'].split('/')[0] for r in rows}), 'piles | all', dict(sorted(Counter(map(str, map(kind, rows))).items())), '| the first 210', dict(sorted(Counter(map(str, map(kind, rows[:210]))).items())))
