"""One short fresh-view lane. Bias for larger real face, keep original independent pixel checks intact."""
from shard_b_collect import c
import json,time
f=c.ROOT/'batch_1750-1789/accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4 and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'] and c.sha(c.ROB)==c.ID['robot_sha256'];ss={int(x['pile'].split('/')[0][5:]):x for x in a['accepted']}
for s in (1785,1762,1776,1773):
 if time.time()>=c.cutoff:break
 x=ss[s];c.one(0,0,s,f.parent/x['pile'],x,c.sha(f),'view',f'B-broad-{s}-view',compact='broad_view')
