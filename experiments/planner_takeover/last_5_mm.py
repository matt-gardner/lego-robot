import json,sys,numpy as np
from pathlib import Path
from planner_takeover import PATIENT_S
from collect_trajectories import ROBOT,reserved_piles
from other_targets import evaluation_piles
from against_recordings import closing
from so101 import arm_planner as planner, demo_recorder
D=Path('/mnt/data/lego-planner-takeover/data'); W=D.parent/'work'
demo_recorder.engine(wheels=D/'engine'); arm=planner.Arm(str(D/'robot'/ROBOT))
held=set(reserved_piles(D)[0])|set(evaluation_piles(D)); P=[]
for p in sorted((D/'trajectories').glob('pile_*/traj_*/trajectory.json')):
    d=json.loads(p.read_bytes())
    if p.parent.parent.name not in held and d['command']['phrase']=='grasp' and d['success'] and not d['sft_exclusion'] and d['robot_sha256']==ROBOT[6:70]: P.append(p.parent)
rng=np.random.default_rng(2); B=(0,2,5,10,20,50,100,1000); C=np.zeros(len(B)-1); after=tot=0; beside=np.zeros(2)
for k in rng.permutation(len(P))[:300]:
    with np.load(P[k]/'motion.npz') as f: q=f['tick_joint_positions_rad'].astype(float); ph=f['tick_phase']; t=np.rint(f['time_s']/.002).astype(int)
    c=closing(ph); end=arm.site(q[c])[:3]; b=int(np.flatnonzero(ph=='approach')[0]); T=[x for x in t if b<=x<len(q)]
    s=np.array([arm.site(q[x])[:3] for x in T if x<c]); d=(s-end)*1e3; r=np.linalg.norm(d,axis=1)
    C+=np.histogram(r,B)[0]; tot+=len(T); after+=sum(x>=c for x in T)
    m=(r<20); beside+=[(np.hypot(d[m,0],d[m,1])>2).sum(), m.sum()]
print('ordinary',len(P),'grasp recordings; frames by mm before closing',dict(zip(B[1:],(C/tot).round(3))),'closing or later',round(after/tot,3),'; frames within 20 mm that are over 2 mm aside (level)',(beside[0]/beside[1]).round(3))
for f in ('sets-against-r2c.json','sets-against.json'):
    R=[r for r in json.load(open(W/f)) if not r['set'].startswith('ord')]; far=np.array([r['far'] for r in R]); print(f,len(R),dict(zip(B[1:],(np.histogram(far,B)[0]/len(R)).round(3))))
    m=far<20; lev=np.sqrt(np.maximum(0,far**2-np.array([r['over'] for r in R])**2)); print('   within 20 mm',m.sum(),'of them level over 2 mm',(lev[m]>2).mean().round(3),'level over 2 mm and open/not closing at once', ((lev>2)&m&(np.array([r['closes_s'] for r in R])>.1)).sum())
