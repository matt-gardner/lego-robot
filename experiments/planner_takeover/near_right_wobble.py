import numpy as np,json
from pathlib import Path
E=Path('/mnt/data/lego-planner-takeover'); r=json.load(open('/tmp/planner/why-way.json'))
def feats(j,q,a,t):
    i=np.clip(np.array([t-201,t-134,t-67,t]),0,None); o=np.clip(i-1,0,None); D=np.degrees
    w=np.arange(max(0,t-250),t+1)
    return D(np.ptp(j[w],0)),D(np.ptp(q[np.clip(w-1,0,None)],0)),D(q[t-1]-j[t]),D(a[t-1]-j[t])
S=[]
for n,x in enumerate(r):
    f=E/f"other-commands/{x['run']}/attempts"; d=np.load(f/'decisions'/f"{x['attempt']}.npz"); k=x['decision']; m=np.load(f/'motion'/f"{x['attempt']}.npz"); t=round(float(d['time_s'][k])/.002)
    j,q,a=[m[c].astype(float) for c in('tick_joint_positions_rad','requested_joint_targets_rad','applied_joint_targets_rad')]
    if n in(0,60):
        print('hist state',d['history_state'][k].round(3).tolist()); print('joint now ',j[t].round(3).tolist()); print('hist act',d['history_action'][k][-1].round(3).tolist(),'order',q[t-1].round(3).tolist(),'applied',a[t-1].round(3).tolist(),'before',d['applied_before_rad'][k].round(3).tolist())
    S.append((x['way'],*feats(j,q,a,t)))
T=[]
for s in json.load(open(E/'results/turn-data/turned-scenes-round5.json'))['scenes']:
    if s['kind']=='small':
        for e in s['recordings']:
            p=Path(e['folder']); b=json.loads((p/'trajectory.json').read_text())['correction']['decision_tick']; m=np.load(p/'motion.npz'); T.append((0,*feats(*[m[c].astype(float) for c in('tick_joint_positions_rad','requested_joint_targets_rad','applied_joint_targets_rad')],b)))
for n,G in(('play standing',[s for s in S if s[0]<2]),('play all',S),('small scenes',T)):
    print(n,len(G))
    for i,w in enumerate(('joints moved in 0.5 s','orders moved in 0.5 s','order minus joint','applied minus joint'),1):
        A=np.abs(np.array([s[i] for s in G])); print('   ',f'{w:22}','50%',np.median(A,0).round(2),'90%',np.percentile(A,90,axis=0).round(2))
