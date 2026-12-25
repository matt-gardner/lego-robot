import json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from so101.grasp_continuation import turn_between, THERE, HELD_OFF
from collect_trajectories import ROBOT
data=Path('/mnt/dockyard/lego-robot-data/data'); demo_recorder.engine(wheels=data/'engine'); arm=planner.Arm(str(data/'robot'/ROBOT)); ids={}
for folder in map(Path,sys.argv[2:]):
    n=0; key=str(folder); ids[key]=[]
    for p in sorted(folder.glob('trajectories/*/traj_*/trajectory.json')):
        d=json.loads(p.read_text()); k=d['correction']; t=k['decision_tick']; n+=1
        g=k['tries'][-1].get('grasp_joints')
        if k['kind'] in('carry on','as recorded') or not g: continue
        with np.load(p.parent/'motion.npz') as f: ph=f['tick_phase'][t:]; q=f['tick_joint_positions_rad']; o=f['requested_joint_targets_rad'][t-1]
        close=np.flatnonzero(ph=='close')
        if not len(close) or close[0]*.002<.2: continue
        b,h,told,e=arm.site(q[max(0,t-25)]),arm.site(q[t]),arm.site(o),arm.site(np.array(g))
        if np.linalg.norm(h[:3]-b[:3])/.05>=.02 or g[5]-q[t][5]>=THERE[2]: continue
        l,tn=np.linalg.norm(e[:3]-h[:3]),turn_between(h[3:],e[3:])
        if l<THERE[0] and tn<THERE[1] or l<HELD_OFF[0] and tn<HELD_OFF[1] and (told[:3]-h[:3])@(e[:3]-h[:3])>l*(l-THERE[0]): ids[key].append(d['trajectory_id'])
    print(folder,n,len(ids[key]),flush=True)
json.dump(ids,open(sys.argv[1],'w'))
