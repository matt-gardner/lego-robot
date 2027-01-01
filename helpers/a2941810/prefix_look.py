"""Which shared-beginning rows name a replaced grasp. Reads two lists only."""
from collections import Counter
import json
import os
from pathlib import Path

DATA = Path(os.environ['LEGO_ROOT']) / 'data'
view = lambda s: json.loads((s / 'revisions' / json.loads((s / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())
old, new = view(DATA / 'sft-audited-20261226'), view(DATA / 'ordinary-look-first-20261227/sft')
gone = set(old['recordings']) - set(new['recordings'])
rows = old['prefix_audit']
print(len(gone), 'replaced |', len(rows), 'rows |', rows[0])
command = lambda rid: old['recordings'].get(rid, {}).get('command', 'not in the set')
print('parent gone, child stays:', Counter((command(r['parent']), command(r['child'])) for r in rows if r['parent'] in gone and r['child'] not in gone))
print('child gone:', Counter((command(r['parent']), command(r['child'])) for r in rows if r['child'] in gone))
print('already without a parent in the old set:', sum(r['parent'] not in old['recordings'] and r['child'] in old['recordings'] for r in rows))
stay = Counter(r['parent'] for r in rows if r['parent'] in gone and r['child'] not in gone and command(r['child']) == 'grasp')
print('gone parents with two or more staying grasp children:', sum(n > 1 for n in stay.values()))
