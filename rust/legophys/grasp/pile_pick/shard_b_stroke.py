"""One fixed local-tip lateral contact PUSH per fresh seed; full native cold reset, no correction stroke."""
from shard_b_collect import c
import json,time,traceback
f=c.ROOT/'batch_1750-1789/accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4 and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.ROB)==c.ID['robot_sha256'];ss={int(x['pile'].split('/')[0][5:]):x for x in a['accepted']}
for s in (1788,1758,1761,1766,1787,1771,1757,1777,1783,1774):
 if time.time()>=c.cutoff:break
 x=ss[s]
 try:c.one(0,0,s,f.parent/x['pile'],x,c.sha(f),'push',f'B-stroke-{s}-push',compact=True)
 except Exception:traceback.print_exc()
