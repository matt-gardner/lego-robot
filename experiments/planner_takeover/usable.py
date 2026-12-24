"""How many corrections would be usable by the proposal's rule."""
import json,glob,math,collections,numpy as np
turn=lambda a,b:math.degrees(2*math.acos(min(1,abs(float(np.dot(a,b))))))
C=collections.Counter();names=[];per=collections.defaultdict(list);allv=0
for p in sorted(glob.glob('/tmp/planner/real/*.json')):
    d=json.load(open(p));R=d['decisions'];f=np.load(p[:-5]+'.npz');good=[]
    g=lambda r:np.array(r['tries'][-1]['grasp']) if r['success'] and 'grasp' in r['tries'][-1] else None
    for i,r in enumerate(R):
        C['all']+=1
        if not r['success']: C['not saved']+=1;continue
        if r['kind']=='back up': C['backs up (later step)']+=1;continue
        if r['kind']=='straight':
            if r['stage']!='before contact': C['straight, but after a touch or closing']+=1;continue
            a=np.array(r['tries'][0]['grasp']) if 'grasp' in r['tries'][0] else None;b=g(r)
            if a is not None and (np.linalg.norm(a[:3]-b[:3])>.01 or turn(a[3:],b[3:])>20): C['nearest grasp failed, a clearly different one used']+=1;continue
            bad=False
            for j in (i-1,i+1):
                if 0<=j<len(R) and R[j]['kind']=='straight' and R[j]['stage']=='before contact' and g(R[j]) is not None and R[j]['moved_mm']-r['moved_mm']<1:
                    c=g(R[j]);bad|=np.linalg.norm(c[:3]-b[:3])>.01 or turn(c[3:],b[3:])>20
            if bad: C['neighbouring decision leads to a clearly different grasp']+=1;continue
        if len(f[f"time_s_{r['decision']}"])<53: C['too short']+=1;continue
        C['fits']+=1;good.append(r)
    # at most 4, at least 1 s apart, spread
    k=[];last=-9
    for r in good:
        if r['time_s']-last>=1-1e-6: k.append(r);last=r['time_s']
    if len(k)>4: k=[k[i] for i in np.linspace(0,len(k)-1,4).round().astype(int)]
    names+=[r['saved'].split('/trajectories/')[1] for r in k]
    per[d['attempt']['start_kind'],d['attempt']['success']].append(collections.Counter(r['kind'] for r in k))
print(C)
tot=collections.Counter()
for k,v in sorted(per.items()): s=sum(v,collections.Counter());tot+=s;print(k,len(v),'attempts',dict(s),'attempts with any',sum(bool(x) for x in v))
print('after the limit of 4 per attempt:',sum(tot.values()),dict(tot))
open('/tmp/planner/usable.txt','w').write('\n'.join(names)+'\n')
