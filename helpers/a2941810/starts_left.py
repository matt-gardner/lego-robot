"""How many starts are left by command and size of the pile, and why the others are not? Counts only."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

W, DATA, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data', Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.sft_view import SftView, current

had = [r for f in (*P.glob('other-commands/dagger-*/STARTS.json'), *P.glob('other-commands/own-attempts-*/STARTS.json')) if 'dagger-7' not in str(f) for r in json.loads(f.read_text())]
taken, pieces = {r['trajectory'] for r in had}, {(r['command'], r['trajectory'].split('/')[0], r['target']) for r in had}
barred = set(json.loads((W / 'barred-piles.json').read_text())['barred'])
for store in ('sft-audited-20261226', 'sft'):
    view = SftView(DATA / store / 'revisions' / current(DATA / store))
    training, sizes, why, free = {view.report['segments'][k]['trajectory'] for k in view.report['train_segments']}, {}, Counter(), Counter()
    for row in view.report['recordings'].values():
        name, pile = row['trajectory'], row['trajectory'].split('/')[0]
        file = DATA / 'piles' / pile / 'pile.json'
        if pile not in sizes:
            sizes[pile] = len(json.loads(file.read_text())['final_poses_xyzwxyz']) if file.exists() else -1
        size = '80+' if sizes[pile] >= 80 else '40-79' if sizes[pile] >= 40 else 'under 40'
        reason = 'barred' if pile in barred else 'not training' if name not in training else 'played before' if name in taken else 'free'
        why[row['command'], size, reason] += 1
        if reason == 'free':
            free[row['command'], size] += 1
    print(store, len(view.report['recordings']), 'recordings')
    for key, n in sorted(why.items()):
        print('  ', *key, n)
