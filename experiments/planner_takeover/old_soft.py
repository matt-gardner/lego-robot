"""Answers of standing hands that still have the old soft way: settling twice .3 s after the way, where the present planner takes .3 in all."""
import json,glob,os
from pathlib import Path
from collections import Counter
import numpy as np
from so101 import arm_planner as planner, demo_recorder
from collect_trajectories import ROBOT
data=Path('/mnt/dockyard/lego-robot-data/data'); demo_recorder.engine(wheels=data/'engine'); arm=planner.Arm(str(data/'robot'/ROBOT)); O='/mnt/data/lego-planner-takeover/corrections/'; ids=[]; c=Counter(); n=Counter()
for s in ('grasp-near-quick','grasp-attempts-remade-quick','grasp-same-state-remade-quick','grasp-same-state-new-piles-quick','grasp-attempts-4-quick','grasp-attempts-4-same-state-quick','grasp-attempts-5','grasp-attempts-5-same-state'):
    for f in glob.glob(f'{O}{s}-20261225/trajectories/*/*/trajectory.json'):
        d=json.load(open(f)); k=d['correction']; t=k['decision_tick']; w=k['tries'][-1].get('way_s')
        if k['kind'] not in ('small move','straight') or w is None: continue
        with np.load(os.path.dirname(f)+'/motion.npz') as z: q,ph=z['tick_joint_positions_rad'],z['tick_phase']
        if np.linalg.norm(arm.site(q[t])[:3]-arm.site(q[max(0,t-25)])[:3])/.05>=.02: continue
        a=ph[t:]; cl=np.flatnonzero(a=='close')
        if not len(cl): continue
        n[s]+=1; op=np.flatnonzero(a[:cl[0]]!='approach'); last=(cl[0]-(op[-1]+1 if len(op) else 0))*.002
        if last-w>.5: ids.append(d['trajectory_id']); c[s,k['kind']]+=1
json.dump(ids,open('old-soft.ids','w')); print(len(ids),c,dict(n))
