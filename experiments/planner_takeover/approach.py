"""Whole attempts, from their motion alone: where is the hand relative to the piece, and how do approaches end?"""
import sys,json,collections
from pathlib import Path
sys.path[:0]=['/workspace/lego-planner/src','/workspace/lego-planner/scripts']
import numpy as np
from so101 import arm_planner as P, demo_recorder
from so101.trajectory_data import load_trajectory
from collect_trajectories import ROBOT
D=Path('/mnt/dockyard/lego-robot-data/data');A=Path('/mnt/data/lego-planner-takeover/attempts')
demo_recorder.engine(wheels=D/'engine');arm=P.Arm(str(D/'robot'/ROBOT))
out=[]
for r in map(json.loads,open(A/'attempts.jsonl')):
    n=r['attempt'];m=np.load(A/'motion'/f'{n}.npz');d=np.load(A/'decisions'/f'{n}.npz')
    t=load_trajectory(D/'trajectories'/r['trajectory']);tar=r['target'];parts=t.pile.part_bytes
    time=m['time_s'];first=int(np.argmin(abs(time-r['outcome']['late_start']['time_s'])))
    B=m['body_poses_xyz_wxyz'];J=m['joint_positions_rad'];clouds=[P.surface_points(p) for p in parts]
    cen=lambda f,i:P.box_centre(clouds[i]@P.rotation(B[f,i,3:]).T+B[f,i,:3])
    S=np.array([arm.site(q)[:3] for q in J[first:]]);T=time[first:]-time[first]
    C=np.array([cen(first+k,tar) for k in range(len(S))]) if np.abs(B[first:,tar]-B[first,tar]).max()>1e-4 else np.repeat(cen(first,tar)[None],len(S),0)
    dist=np.linalg.norm(S-C,axis=1);hor=np.linalg.norm((S-C)[:,:2],axis=1);up=(S-C)[:,2]
    k=int(dist.argmin());low=int(S[:,2].argmin())
    others=np.array([cen(first+low,i) for i in range(len(parts))]);near=np.linalg.norm(others[:,:2]-S[low,:2],axis=1)
    jaw=m['requested_joint_targets_rad'][int(round(time[first]/.002)):,5];shut=np.flatnonzero(jaw<-.1)
    ks=int(min(len(S)-1,shut[0]*.002*30)) if len(shut) else None
    # plan end per decision vs piece
    E=np.array([arm.site(p[-1])[:3] for p in d['plan_rad']]);td=d['time_s']-time[first]
    ci=np.array([C[min(len(C)-1,int(round(x*30)))] for x in td])
    speed=np.linalg.norm(np.diff(S[::15],axis=0),axis=1)/.5*1e3
    out.append(dict(name=n,kind=r['kind'],success=r['success'],furthest=r['outcome']['furthest'],pieces=len(parts),T=float(T[-1]),closest_mm=dist[k]*1e3,closest_hor=hor[k]*1e3,closest_up=up[k]*1e3,closest_t=T[k],
      lowest_up=up[low]*1e3,lowest_hor=hor[low]*1e3,lowest_t=T[low],nearest_at_low=int(near.argmin()),target=tar,near_low=float(near.min()*1e3),shut_t=None if ks is None else float(T[ks]),shut_hor=None if ks is None else hor[ks]*1e3,shut_up=None if ks is None else up[ks]*1e3,
      end_hor=hor[-1]*1e3,end_up=up[-1]*1e3,start_hor=hor[0]*1e3,start_up=up[0]*1e3,plan_hor=(np.linalg.norm((E-ci)[:,:2],axis=1)*1e3).tolist(),plan_up=((E-ci)[:,2]*1e3).tolist(),hor=(hor[::15]*1e3).tolist(),up=(up[::15]*1e3).tolist(),speed=speed.tolist(),
      radial=[float(((s-c)[:2]@c[:2])/np.linalg.norm(c[:2])*1e3) for s,c in zip(S[::15],C[::15])],side=[float((c[0]*(s-c)[1]-c[1]*(s-c)[0])/np.linalg.norm(c[:2])*1e3) for s,c in zip(S[::15],C[::15])],az=float(np.degrees(np.arctan2(C[0,1],C[0,0]))),reach=float(np.linalg.norm(C[0,:2])*1e3)))
json.dump(out,open('/tmp/planner/approach.json','w'),default=float)
