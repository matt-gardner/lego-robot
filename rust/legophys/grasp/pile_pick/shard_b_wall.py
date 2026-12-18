"""One single-core specialist lane prioritizing opposite side walls and small accepted resets."""
import time,json,traceback
from shard_b_collect import c
f=c.ROOT/'batch_1750-1789/accepted.json';a=json.loads(f.read_text());assert len(a['gates'])==4 and c.sha(c.legophys._native.__file__)==c.ID['native_sha256'] and c.sha(c.ROB)==c.ID['robot_sha256'] and c.sha(c.ID['wheel'])==c.ID['wheel_sha256'];jobs=[]
for x in a['accepted']:
 p=f.parent/x['pile'];s=int(p.parent.name[5:]);
 if s==1750:continue
 assert 1752<=s<=1789;jobs.append((len(json.loads((p/'pile.json').read_text())['plan']),s,p,x))
for _,s,p,x in sorted(jobs):
 if time.time()>=c.cutoff:break
 try:c.one(0,0,s,p,x,c.sha(f),'grasp',f'B-side-{s}-grasp',compact='stable_wall')
 except Exception:traceback.print_exc()
