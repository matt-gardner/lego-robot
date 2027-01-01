import json, os, sys
from pathlib import Path
sys.path[:0]=[os.environ['CODES']+'/code-closing/src']
from so101.sft_view import SftView
R=Path(os.environ['LEGO_ROOT'])/'data'; l=json.load(open('barred-piles.json'))
s=set(json.load(open(os.environ['LEGO_PLANNER']+'/results/turn-data/guard-piles-short-60.json'))['piles']); b=set(l['barred'])
v=SftView(R/'sft-audited-20261226/revisions/b2f42160517b8cd80cd606010efab69713e50177a238ceb2a2f25745eef29743').report
rows={x['trajectory']:x['pile_sha256'] for x in v['recordings'].values()}; t={v['segments'][k]['trajectory'] for k in v['train_segments']}; p={x.split('/')[0] for x in t}
held={v['segments'][k]['trajectory'] for k in v['validation_segments']}; sh={x['pile_sha256'] for x in v['reserved_entries']}|{rows[x] for x in held}|set(v['validation_piles'].values())
print('ordinary, the view really used: trained piles',len(p),'| barred by name, short play aside',len(p&(b-s)),'| by hash',len({rows[x] for x in t}&sh),'| on short play piles',len(p&s))
