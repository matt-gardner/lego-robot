"""check_places.py NNN   A loop place list: count, finer share and where, barred or ask-only piles, pieces that are lessons or earlier tasks."""
import hashlib, json, sys
from pathlib import Path
import barred_piles
L = Path('/mnt/data/lego-planner-takeover/loop')
f = L / f'tasks/places-{sys.argv[1]}.json'
rows = json.loads(f.read_text())
key = lambda r: (r['trajectory'].split('/')[0], r['target'])
mine = [key(r) for r in rows]
lessons = {key(r) for p in L.glob('answered*.jsonl') for r in map(json.loads, p.read_text().splitlines()) if r.get('target') is not None}
other = {key(r) for p in L.glob('tasks/*.json') if p != f for r in json.loads(p.read_text())}
print(len(rows), 'rows,', len(set(mine)), 'tasks; finer at', [i for i, r in enumerate(rows) if r['grasp'] == 'finer'])
print('lessons', len(set(mine) & lessons), 'in other lists', len(set(mine) & other), 'barred', len({p for p, _ in mine} & barred_piles.never()), 'ask-only', sum(int(hashlib.sha256(p.encode()).hexdigest(), 16) % 5 == 0 for p, _ in mine), 'piles', len({p for p, _ in mine}))
