"""Ids of answers 'as recorded' from hands that stand within 80 mm of their grasp and are not right above it."""
import json,sys
from pathlib import Path
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from so101.grasp_continuation import turn_between, NEAR, OVER, STOPS
from collect_trajectories import ROBOT
data=Path('/mnt/dockyard/lego-robot-data/data'); demo_recorder.engine(wheels=data/'engine'); arm=planner.Arm(str(data/'robot'/ROBOT)); out={}
for folder in map(Path,sys.argv[2:]):
    ids=[]; n=over=0
    for p in sorted(folder.glob('trajectories/*/traj_*/trajectory.json')):
        d=json.loads(p.read_text()); k=d['correction']; n+=1
        if k['kind']!='as recorded': continue
        g=np.array(k['tries'][-1]['grasp']); at=arm.site(np.array(k['tries'][-1]['grasp_joints'])); t=k['decision_tick']
        with np.load(p.parent/'motion.npz') as f: q=f['tick_joint_positions_rad']
        h,b=arm.site(q[t]),arm.site(q[max(0,t-25)])
        if np.linalg.norm(h[:3]-b[:3])/.05>=.02 or np.linalg.norm(h[:3]-at[:3])>=NEAR: continue
        up=planner.rotation(at[3:])[:,2]; up=up*np.sign(up[2]); height=(h[:3]-at[:3])@up
        if np.linalg.norm(h[:3]-at[:3]-height*up)<OVER[0] and turn_between(h[3:],at[3:])<OVER[1]: over+=1; continue
        ids.append(d['trajectory_id'])
    out[str(folder)]=ids; print(folder.name if folder.name!='set' else folder,n,'to make again',len(ids),'only go down',over,flush=True)
json.dump(out,open(sys.argv[1],'w')); json.dump(sorted({i for v in out.values() for i in v}),open(sys.argv[1]+'.ids','w'))
