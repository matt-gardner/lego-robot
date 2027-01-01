"""Was anything taught in turn-mix / turn-mix-2 (SCRIPT fast_mix) or is it to be taught now (fast_mix2) that lies on a barred pile? Turn answers by the trainer's own selection; ordinary windows and corrections by the two sets they were drawn from. CPU."""
import importlib
import json
import os
from pathlib import Path

os.environ['DRY'] = '1'
own = importlib.import_module(os.environ.get('SCRIPT', 'fast_mix'))
lists = json.loads((own.W / 'barred-piles.json').read_text())
short = set(json.loads((own.P / 'results/turn-data/guard-piles-short-60.json').read_text())['piles'])
barred, hashed = set(lists['barred']) - (short if own.__name__ == 'fast_mix' else set()), set(lists['checked'])
found = own.turn_rows()
pool = [r for pair in found[0] + found[1] + (found[4] if len(found) > 4 else []) for side in pair for r in side] + (found[3] if len(found) > 3 else [])
print(own.__name__, 'turn answers', len(pool), 'piles', len({r['pile'] for r in pool}), '| on barred piles', sum(r['pile'] in barred for r in pool), sorted({r['pile'] for r in pool} & barred)[:8], '| hash not looked at', sum(r['pile'] not in hashed for r in pool), sorted({r['pile'] for r in pool} - hashed)[:5])
from so101.sft_view import SftView
root = own.ROOT / 'data'
for name, folder in (('ordinary', root / 'sft'), ('corrections', root / 'corrections' / os.environ.get('SET', 'round-4-B-without-faulty') / 'sft')):
    view = SftView(folder / 'revisions' / json.loads((folder / 'CURRENT.json').read_text())['revision']).report
    piles = {view['segments'][k]['trajectory'].split('/')[0] for k in view['train_segments']}
    print(name, folder, 'trained piles', len(piles), '| on barred piles', len(piles & barred), sorted(piles & barred)[:8])
