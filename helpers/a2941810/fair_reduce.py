"""Reduces fair.json to 21f1f7ff's to-play.json, keeping the names the server prepares under, and hands over the wide pushes played before. usage: fair_reduce.py"""
import json, shutil
from collections import Counter
from pathlib import Path
B, W = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path(__file__).parent; k = lambda r: (r['trajectory'], json.dumps(r['late'], sort_keys=True))
want = json.loads((B / 'results/fair-starts/to-play.json').read_text()); want = want if isinstance(want, list) else want['starts']
old = json.loads((W / 'fair-all.json').read_text()) if (W / 'fair-all.json').exists() else json.loads((W / 'fair.json').read_text()); (W / 'fair-all.json').write_text(json.dumps(old, indent=1)); name = {k(r): r['name'] for r in old}
rows = [dict(name=name.get(k(s)) or f'fx{i:03}', number=s['seed'] % 1000, seed=s['seed'] // 1000, kind=s['kind'], command=s['command'], trajectory=s['trajectory'], late=s['late'], target=s['target'], use='evaluation only', source=s) for i, s in enumerate(want)]
rows = [r for r in rows if r['command'] == 'push'] + [r for r in rows if r['command'] == 'grasp']; both = {(k(r), r['number'], r['seed']) for r in old}
print(len(rows), Counter((r['command'], r['kind']) for r in rows), 'new to the server', sum(r['name'][:2] == 'fx' for r in rows), '; same start and seed as in the first list', sum((k(r), r['number'], r['seed']) in both for r in rows)); (W / 'fair.json').write_text(json.dumps(rows, indent=1))
starts = [r for r in json.loads((W / 'wide-starts.json').read_text()) if r['command'] == 'push']
for part in ('new', 'k'):
    F, O = W / f'validation/wide-{part}', B / ('EVALUATION-ONLY-pushes-' + part); L = [l for l in map(json.loads, (F / 'attempts.jsonl').read_text().splitlines()) if l['command'] == 'push']
    for d in ('decisions', 'motion'):
        (O / d).mkdir(parents=True, exist_ok=True)
        for l in L: shutil.copyfile(F / d / f"{l['attempt']}.npz", O / d / f"{l['attempt']}.npz"); (O / d / f"{l['attempt']}.npz").chmod(0o644)
    (O / 'starts.json').write_text(json.dumps(starts, indent=1)); (O / 'attempts.jsonl').write_text(''.join(json.dumps(l) + '\n' for l in L)); print(O.name, len(L), Counter((l['kind'], l['success']) for l in L), {l['weights']['name'] for l in L})
