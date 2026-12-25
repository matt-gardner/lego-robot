"""Second selection: from the third decision on, before contact, favouring hands that stand low and beside the piece. usage: select2.py RUN [OUT.txt]"""
import json,glob,math,collections,sys,numpy as np
from pathlib import Path
run=sys.argv[1]
turn=lambda a,b:math.degrees(2*math.acos(min(1,abs(float(np.dot(a,b))))))
A={r['name']:r for r in json.load(open('/tmp/planner/approach.json'))}
C=collections.Counter();K=[]
for p in sorted(glob.glob(f'/tmp/planner/{run}/*.json')):
    d=json.load(open(p));R=d['decisions'];f=np.load(p[:-5]+'.npz');cand=[]
    ok=lambda r:r['success'] and r['kind']=='straight' and r['stage']=='before contact'
    for i,r in enumerate(R):
        if r['decision']<2 or r['stage']!='before contact': continue
        C['third decision on, before contact']+=1
        if not ok(r): C['not saved' if not r['success'] else 'other kind: '+r['kind']]+=1;continue
        t=r['tries'];g=np.array(t[-1]['grasp']);a=np.array(t[0]['grasp']) if 'grasp' in t[0] else g
        if np.linalg.norm(a[:3]-g[:3])>.01 or turn(a[3:],g[3:])>20: C['nearest grasp failed']+=1;continue
        bad=False
        for j in (i-1,i+1):
            if 0<=j<len(R) and ok(R[j]) and abs(R[j]['decision']-r['decision'])==1:
                c=np.array(R[j]['tries'][-1]['grasp']);bad|=np.linalg.norm(c[:3]-g[:3])>.01 or turn(c[3:],g[3:])>20
        if bad: C['neighbours disagree']+=1;continue
        k=r['decision']
        if len(f[f'time_s_{k}'])<53: C['too short']+=1;continue
        h=f[f'site_{k}'][0];v=(h-g[:3])*1e3;lvl=float(np.hypot(*v[:2]));n=max(2,int(t[-1]['way_s']*30));W=f[f'site_{k}'][:n]
        cand.append(dict(name=r['name'],k=k,hand=h,quat=f[f'policy_arm_poses_{k}'][0][4,3:],lvl=lvl,over=float(v[2]),low=v[2]<25 and 15<=lvl<=60,rise=float((W[:,2].max()-W[0,2])*1e3),
            dir=float(np.degrees(np.arctan2(g[1]-h[1],g[0]-h[0])-np.arctan2(h[1],h[0]))%360),reach=float(np.hypot(*g[:2])*1e3),end=r['mm_end'],half=r['mm_half_second'],deg=r['deg_end'],aim=float(np.hypot(*(np.array(r['toward'][:2])-g[:2]))*1e3),
            saved=r.get('saved','').split('/trajectories/')[-1],kind=d['attempt'].get('start_kind'),won=d['attempt'].get('success')))
    C['fit the rules']+=len(cand);keep=[]
    # low-and-beside first, then the rest; a state counts as new if the hand stands 8 mm or 10 degrees from all kept ones
    for c in sorted(cand,key=lambda c:(not c['low'],c['k'])):
        if len(keep)>=8 or not c['low'] and sum(not x['low'] for x in keep)>=3: continue
        if all(np.linalg.norm(c['hand']-x['hand'])>.008 or turn(c['quat'],x['quat'])/np.linalg.norm(c['quat'])>10 for x in keep): keep.append(c)
    K+=keep
print(C);print('chosen',len(K),'from',len({c['name'] for c in K}),'attempts; low and beside',sum(c['low'] for c in K),'from',len({c['name'] for c in K if c['low']}))
print('per attempt',collections.Counter(collections.Counter(c['name'] for c in K).values()));print('starts',collections.Counter((c['kind'],c['won']) for c in K))
q=lambda v:'%.0f (%.0f..%.0f)'%tuple(np.percentile(v,[50,25,75])) if len(v) else '-'
for name,G in (('low and beside',[c for c in K if c['low']]),('others',[c for c in K if not c['low']])):
    if not G: continue
    print(name,len(G),'| level distance',q([c['lvl'] for c in G]),'over',q([c['over'] for c in G]),'rise',q([c['rise'] for c in G]),'rise>10:',sum(c['rise']>10 for c in G),'<3:',sum(c['rise']<3 for c in G),'| apart after .5 s',q([c['half'] for c in G]),'after 1.6 s',q([c['end'] for c in G]),'deg',q([c['deg'] for c in G]),'| plan end to grasp',q([c['aim'] for c in G]))
    print('   reach',{f'{a}-{b}':sum(a<=c['reach']<b for c in G) for a,b in ((140,180),(180,210),(210,235),(235,270))},'| grasp lies: further out',sum(c['dir']<45 or c['dir']>=315 for c in G),'left',sum(45<=c['dir']<135 for c in G),'nearer',sum(135<=c['dir']<225 for c in G),'right',sum(225<=c['dir']<315 for c in G))
if len(sys.argv)>2: Path(sys.argv[2]).write_text('\n'.join(c['saved'] for c in K)+'\n')
