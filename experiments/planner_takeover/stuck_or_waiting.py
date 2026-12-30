import sys; sys.path[:0]=['/workspace/lego-planner/'+p for p in('src','scripts','experiments/planner_takeover')]
import json,collections
from pathlib import Path
import numpy as np, new_starts
E=Path('/mnt/data/lego-planner-takeover'); A=Path('/mnt/dockyard/lego-robot-data/outputs/rl-sft-2/attempts'); arm=new_starts.begin(E/'data')
r={x['attempt']:x for x in map(json.loads,(A/'attempts.jsonl').read_text().rpartition('\n')[0].splitlines())}
o=json.load(open('/tmp/planner/hesitate-10.json')); out=[]; c=collections.Counter(); early=collections.Counter()
for h in o:
    if h['stay_s']<=2: continue
    x=r[h['attempt']]; rows=x['outcome']['touches']['rows']; t0,t1=h['tick'],h['tick']+round(h['stay_s']*500)
    with np.load(A/'motion'/f"{h['attempt']}.npz") as m: j=m['tick_joint_positions_rad'].astype(float); told=m['requested_joint_targets_rad'].astype(float)
    with np.load(A/'decisions'/f"{h['attempt']}.npz") as d: ticks=[round(float(t)/.002) for t in d['time_s']]
    ks=np.arange(t0,min(t1,len(j)-1),50); under=np.array([arm.site(j[k])[2]-arm.site(told[k])[2] for k in ks])*1000; level=np.array([np.linalg.norm(arm.site(j[k])[:2]-arm.site(told[k])[:2]) for k in ks])*1000
    at=lambda tick: next((b for a,b in reversed(rows) if a<=tick),[])
    touch=[{int(p) for _,p,*_ in at(k)} for k in ks]; tt=np.mean([x['target'] in s for s in touch]); ot=np.mean([bool(s-{x['target'],-1}) for s in touch]); tab=np.mean([-1 in s for s in touch])
    kind='pressing down on something' if np.median(under)>=4 and (tt>.5 or ot>.5 or tab>.5) else 'touching, not pressing' if max(tt,ot,tab)>.5 else 'free'
    c[kind]+=1; h=dict(h,kind=kind,under=round(float(np.median(under)),1),told=tt>.5,other=ot>.5,table=tab>.5)
    # last decision before the stay where nothing is touched and the hand is 3 mm or more over where it touches next
    first=(x['outcome'].get('late_start') or {}).get('tick',0) or 0; k0=None
    firsttouch=next((a for a,b in rows if a>first and b),None)
    for k in range(len(ticks)-1,-1,-1):
        if ticks[k]>=t0+250 or ticks[k]<first: continue
        nxt=next((a for a,b in rows if a>ticks[k] and b),None)
        if at(ticks[k]) or nxt is None: continue
        if arm.site(j[ticks[k]])[2]-arm.site(j[min(nxt,len(j)-1)])[2]>=.003: k0=k; break
    h['free_k']=k0; h['lead_s']=None if k0 is None else round((t0-ticks[k0])*.002,1); out.append(h)
json.dump(out,open('/tmp/planner/hes_why.json','w'),default=bool)
print(len(out),dict(c)); p=[h for h in out if h['kind'].startswith('press')]
print('pressing: told piece',sum(h['told'] for h in p),'another piece',sum(h['other'] for h in p),'both',sum(h['told'] and h['other'] for h in p),'table',sum(h['table'] for h in p),'order under the hand mm 10/50/90',np.percentile([h['under'] for h in p],[10,50,90]).round(1))
print('never closes, of all/pressing/free',[(sum(not h['closes'] for h in out if f(h)),sum(1 for h in out if f(h))) for f in(lambda h:1,lambda h:h['kind'].startswith('press'),lambda h:h['kind']=='free')])
print('have a free decision before',sum(h['free_k'] is not None for h in p),'of',len(p),'lead s',np.percentile([h['lead_s'] for h in p if h['free_k'] is not None],[10,50,90]))
