"""The fair grasp and push starts of 21f1f7ff (results/fair-starts) in the form validate.py plays, and whether they are fair. Rows with the same recording and moment share one start. usage: fair_starts.py"""
import json, sys
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
from so101.sft_view import SftView, current
B, W, D = Path('/Users/matt/data/dockyard/lego-planner-takeover/results/fair-starts'), Path(__file__).parent, Path('/Volumes/App Storage/lego-robot-data/data')
v = SftView(D / 'sft/revisions' / current(D / 'sft')).report; res = {x['pile_sha256'] for x in v['reserved_entries']}; val = v['validation_piles']; train = {json.loads((f / 'trajectory.json').read_text())['pile_sha256'] for f in (W / 'round2-in-C/trajectories').glob('*/*')}
for part in ('grasps', 'pushes'):
    names, rows = {}, []
    for s in json.loads((B / f'starts-{part}-validation.json').read_text()):
        key = s['trajectory'], json.dumps(s['late'], sort_keys=True); name = names.setdefault(key, f'f{part[0]}{len(names):03}')
        rows.append(dict(name=name, number=s['seed'] % 1000, seed=s['seed'] // 1000, kind=s['kind'], command=s['command'], trajectory=s['trajectory'], late=s['late'], target=s['target'], use='evaluation only', source=s))
    docs = {r['trajectory']: json.loads((D / 'trajectories' / r['trajectory'] / 'trajectory.json').read_text()) for r in rows}; sha = {d['pile_sha256'] for d in docs.values()}; assert len({(r['name'], r['number'], r['seed']) for r in rows}) == len(rows)
    print(part, len(rows), 'attempts from', len(names), 'starts,', len(sha), 'piles; on test lists', sum(d['pile_sha256'] in res or d['pile_id'] in val for d in {x['pile_sha256']: x for x in docs.values()}.values()), '; in the round-two set', len(sha & train), '; command and target agree', all(docs[r['trajectory']]['command']['phrase'] == r['command'] and docs[r['trajectory']]['command']['target_index'] == r['target'] for r in rows), {k: sum(r['kind'] == k for r in rows) for k in {r['kind'] for r in rows}})
    (W / f'fair-{part}.json').write_text(json.dumps(rows, indent=1))
