"""dagger-5: the starts of dagger-4's list that were not played and lie on no pile of the fixed short play; its order, numbers and seeds stay."""
import json, os
from collections import Counter
from pathlib import Path
P=Path(os.environ['LEGO_PLANNER'])/'other-commands'
rows=json.loads((P/'dagger-4/STARTS.json').read_text()); guard=set((P/'short-winner/piles.txt').read_text().split())
played={json.loads(l)['start'] for l in open(P/'dagger-4/attempts/attempts.jsonl')}; barred=set(json.loads(Path('barred-piles.json').read_text())['barred'])
pile=lambda r:r['trajectory'].split('/')[0]
keep=[r for r in rows if r['name'] not in played and pile(r) not in guard]
assert not {pile(r) for r in keep}&barred and all(r['use']=='training' for r in keep)
o=P/'dagger-5'; o.mkdir(exist_ok=False); (o/'STARTS.json').write_text(json.dumps(keep))
print(len(rows),'listed, played',sum(r['name'] in played for r in rows),', on guard piles',sum(pile(r) in guard for r in rows),'-> kept',len(keep),dict(Counter((r['command'],r['test_kind']) for r in keep)), 'first 40', dict(Counter(r['command'] for r in keep[:40])))
