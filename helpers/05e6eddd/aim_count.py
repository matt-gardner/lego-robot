"""aim_count.py WORK [--drop]   Saved "beside / at the goal" answers of a work folder: kinds, near and far goals, final error. --drop: names of those to leave out (beside, but ending more than 3 mm off; at it: more than 8 mm off) go to WORK/audit/too-far-off.txt."""
import json
import sys
from collections import Counter
from pathlib import Path

W = Path('/mnt/data/lego-planner-takeover/other-commands') / sys.argv[1]
C, why, drop, errors = Counter(), Counter(), [], {}
for f in (W / 'states').glob('*.json'):
    for r in json.loads(f.read_text())['rows']:
        if r.get('held') is None:
            why[r['result'][:50]] += 1
            continue
        far = (r['goal'][0] ** 2 + r['goal'][1] ** 2) ** .5 >= .27
        if 'saved' not in r:
            why['far ' * far + r['held'] + ': ' + r['result'][:60]] += 1
            continue
        bad = r['error_mm'] > (3 if r['held'] == 'aside' else 5)
        C[r['held'], 'far' if far else 'near', 'left out' if bad else 'kept'] += 1
        errors.setdefault((r['held'], far), []).append(r['error_mm'])
        if bad:
            drop.append('/'.join(Path(r['saved']).parts[-2:]))
for key, n in sorted(C.items()):
    print(n, *key)
for key, e in errors.items():
    print('error mm', key, sorted(e)[len(e) // 2], 'median of', len(e))
print(why.most_common(14))
if '--drop' in sys.argv:
    (W / 'audit').mkdir(exist_ok=True)
    (W / 'audit/too-far-off.txt').write_text('\n'.join(drop) + '\n')
