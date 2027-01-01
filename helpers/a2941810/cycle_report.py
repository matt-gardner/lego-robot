"""How the last cycles went, by command and size: usage cycle_report.py UPDATE..."""
import json,sys,os
import numpy as np
from collections import defaultdict
O=os.environ['LEGO_ROOT']+'/outputs/rl-sft-2/'
R=[json.loads(l) for l in open(O+'attempts/attempts.jsonl')]; L={d['update']:d for d in map(json.loads,open(O+'log.jsonl'))}
for l in open('rl-sft-2.log'):
    if '{"update"' in l: d=json.loads(l[l.index('{'):]); L.setdefault(d['update'],d)
for u in map(int,sys.argv[1:]):
    r=[x for x in R if x['repeat']==u]; w=np.array([x['outcome']['wall_s'] for x in r]); p=np.array([x['outcome']['physics_s'] for x in r]); play=L.get(u,{}).get('play_s',{}).get('all')
    print('CYCLE',u,'tries',len(r),'play',play,'slots filled',play and round(w.sum()/play/(20 if u<3 else 32 if u<6 else 24),2),'physics sum',round(p.sum()),'at once',play and round(p.sum()/play,1),'longest',np.sort(w)[-3:].round())
    by=defaultdict(list)
    for x in r: by[x['command'],'80+' if x['pieces']>=80 else '40-79' if x['pieces']>=40 else '<40',x['start'],x['group']].append(x)
    for k,v in sorted(by.items()):
        ok=[x['outcome']['episode_s'] for x in v if x['success']]; far=[x['outcome']['furthest'] for x in v if not x['success']]
        print(' ',*k,'before_s',v[0].get('before_s'),f"{len(ok)}/{len(v)}",'s',[round(min(ok),1),round(max(ok),1)] if ok else '-','failed:',{f:far.count(f) for f in set(far)},'physics',round(np.mean([x['outcome']['physics_s'] for x in v])))
