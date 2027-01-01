"""near_miss.py   Failed places of the loop whose piece ends within 8 mm of its goal, on the table, with the hand off it: what the play server measured, and why it says failed. Read only."""
import json,numpy as np
from collections import Counter
from pathlib import Path
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory
import returns
returns.begin(); arm=returns.tools['arm']
B=Path('/mnt/data/lego-planner-takeover'); D=B/'data'; F=B/'loop/plays'; n=Counter()
for r in map(json.loads,(F/'attempts.jsonl').read_text().splitlines()):
    if r['command']!='place': continue
    t=load_trajectory(B/r['recordings']/'trajectories'/r['trajectory'],piles=D/'piles',robots=D/'robot'); c=planner.surface_points(t.pile.part_bytes[r['target']])
    m=np.load(F/'motion'/(r['attempt']+'.npz')); T,Q,P=m['time_s'],m['joint_positions_rad'].astype(float),m['body_poses_xyz_wxyz'][:,r['target']].astype(float)
    X=[c@planner.rotation(p[3:]).T+p[:3] for p in P]; off=np.array([np.linalg.norm(planner.box_centre(x)[:2]-r['goal']) for x in X])*1e3; low=np.array([x[:,2].min() for x in X])*1e3
    gap=np.array([np.linalg.norm(x-arm.site(q)[:3],axis=1).min() for x,q in zip(X,Q)])*1e3
    down=(off<=8)&(low-planner.TABLE_Z*1e3<3)&(gap>12); run=best=0
    for d in down: run=run+1 if d else 0; best=max(best,run)
    o=r['outcome']; p=o.get('progress',{}); kind='success' if r['success'] else 'looks placed' if best>=15 and (low-low[0]).max()>10 else 'other'
    n[kind]+=1
    if kind!='other': print(r['attempt'],kind,'frames down',best,'really rose mm',round((low-low[0]).max()),'server lift',round(p.get('most_lift_mm',-1),1),'pinched ticks',p.get('pinched_ticks'),'furthest',o.get('furthest'),o.get('failure'),'end off',round(off[-1],1),'pieces',r['pieces'])
print(n)
