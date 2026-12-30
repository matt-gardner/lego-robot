"""Failed grasps from rest: where does the hand stay near the piece? Per try: longest stay (within 5 mm and 5 deg) with open jaws, before the first closing, hand within 60 mm of the piece."""
import sys; sys.path[:0]=['/workspace/lego-planner/'+p for p in('src','scripts','experiments/planner_takeover')]
import json,hashlib,collections
from pathlib import Path
import numpy as np, new_starts
E=Path('/mnt/data/lego-planner-takeover'); A=Path('/mnt/dockyard/lego-robot-data/outputs/rl-sft-2/attempts'); arm=new_starts.begin(E/'data')
ask=lambda p:int(hashlib.sha256(p.encode()).hexdigest(),16)%5==0
barred=set(json.load(open(E/'other-commands/dagger-7/barred-piles.json'))['barred']); out=[]
for l in (A/'attempts.jsonl').read_text().rpartition('\n')[0].splitlines():
    x=json.loads(l); p=x['trajectory'].split('/')[0]
    if x['success'] or x['command']!='grasp' or not x['start'].endswith('_rest') or ask(p) or p in barred: continue
    try:
        with np.load(A/'motion'/f"{x['attempt']}.npz") as m: j=m['tick_joint_positions_rad'].astype(float); told=m['requested_joint_targets_rad'].astype(float)[:,5]; b=m['body_poses_xyz_wxyz'][:,x['target'],:3].astype(float); t=m['time_s']
    except FileNotFoundError: continue
    first=(x['outcome'].get('late_start') or {}).get('tick',0) or 0
    from_=np.flatnonzero((told[first+1:]<-.1)&(told[first:-1]>=-.1)); end=first+int(from_[0]) if len(from_) else len(j)-1
    ks=np.arange(first,end,50); s=np.array([arm.site(j[k])[:3] for k in ks]); r=np.degrees(j[ks,4]); best=(0,0)
    for a in range(len(ks)):
        c=a
        while c+1<len(ks) and np.linalg.norm(s[c+1]-s[a])<.005 and abs(r[c+1]-r[a])<5: c+=1
        piece=b[min(len(b)-1,np.searchsorted(t,ks[a]*.002))]
        if np.linalg.norm(s[a][:2]-piece[:2])<.04 and s[a][2]-piece[2]<.06 and c-a>best[0]: best=(c-a,a)
    n,a=best; piece=b[min(len(b)-1,np.searchsorted(t,ks[a]*.002))] if n else None
    out.append(dict(attempt=x['attempt'],start=x['start'],pile=p,target=x['target'],stay_s=n*.1,tick=int(ks[a]) if n else None,beside_mm=round(float(np.linalg.norm(s[a][:2]-piece[:2])*1000)) if n else None,high_mm=round(float((s[a][2]-piece[2])*1000)) if n else None,closes=bool(len(from_))))
json.dump(out,open('/tmp/planner/hesitate.json','w'))
v=np.array([o['stay_s'] for o in out]); print(len(out),'failed grasps from rest; longest stay near the piece over 2 s:',int((v>2).sum()),'over 5 s:',int((v>5).sum()),'never closes',sum(not o['closes'] for o in out))
h=[o for o in out if o['stay_s']>2]; print('beside median/90',np.percentile([o['beside_mm'] for o in h],[10,50,90]),'high',np.percentile([o['high_mm'] for o in h],[10,50,90]),'tasks',len({(o['pile'],o['target']) for o in h}))
