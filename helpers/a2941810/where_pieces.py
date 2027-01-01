"""Where Matt's pieces lay from the robot's base, against the taught grasps: radius, direction, height, start pose."""
import json, os, sys
from pathlib import Path
import numpy as np
import why_hovers as h
from so101.trajectory_data import load_trajectory
P=Path(os.environ['LEGO_ROOT'])/'data/trajectories'
rng=np.random.default_rng(0); R=[];S=[]
fs=[f for f in sorted(P.glob('pile_*/traj_*'))]
for i in rng.permutation(len(fs)):
    d=json.loads((fs[i]/'trajectory.json').read_text())
    if d['command']['phrase'] not in('grasp','place'): continue
    m=np.load(fs[i]/'motion.npz'); b=m['body_poses_xyz_wxyz'][0,d['command']['target_index'],:3]
    R.append((np.linalg.norm(b[:2]),np.degrees(np.arctan2(b[1],b[0])),b[2])); S.append(np.degrees(m['joint_positions_rad'][0]))
    if len(R)>=400: break
R,S=np.array(R),np.array(S); q=[0,1,10,50,90,99,100]
print('taught radius cm',(100*np.percentile(R[:,0],q)).round(1),'direction',np.percentile(R[:,1],q).round(0),'height mm',(1000*np.percentile(R[:,2],q)).round(1))
print('taught start joints 1/50/99%',np.percentile(S,[1,50,99],0).round(0).tolist())
for f in sorted(h.PLAYS.glob('20261231-08*')):
    p=json.loads((f/'play.json').read_text())
    if p['model']=='planner' or not p.get('ended'): continue
    e=p['ended']; m=np.load(f/'motion.npz'); t=e['target']; b=m['body_poses_xyz_wxyz'][0,t,:3]; r=100*np.linalg.norm(b[:2])
    print(f.name[9:],e['command'],e['success'],e.get('failure'),'piece',t,'radius',round(r,1),'pct',round(100*(R[:,0]*100<r).mean()),'direction',round(float(np.degrees(np.arctan2(b[1],b[0])))),'height mm',round(1000*float(b[2]),1),'start',np.degrees(m['joint_positions_rad'][0]).round(0).tolist(), load_trajectory(h.w.PLANNER/'data/trajectories'/p['recording']).parts[t].get('name', load_trajectory(h.w.PLANNER/'data/trajectories'/p['recording']).parts[t]['part_id']))
