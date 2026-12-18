"""Phase-aware physical kinematics supplement; never treats pile disturbance as a gate."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

src=Path(sys.argv[1]); d=np.load(src); result=json.loads(str(d['result'])); T=int(d['target']); P=d['bodies']; L=d['links'][:,:,0:7]; ph=d['phase'];times=d['t'];start=np.searchsorted(times,.5-1e-8); mask=np.arange(P.shape[1])!=T; xy=P[:,T,:3];
def rot(x):return R.from_quat(np.roll(x,-1,axis=-1))
def phase_motion(ids):
    p=xy[ids];part=rot(P[ids,T,3:]);grip=rot(L[ids,4,3:]);pos=grip.inv().apply(p-L[ids,4,:3]);rel=grip.inv()*part
    return dict(first_s=float(times[ids[0]]),last_s=float(times[ids[-1]]),world_net_mm=float(np.linalg.norm(p[-1]-p[0])*1000),world_path_mm=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*1000),jaw_frame_end_mm=float(np.linalg.norm(pos[-1]-pos[0])*1000),jaw_frame_max_mm=float(np.linalg.norm(pos-pos[0],axis=1).max()*1000),jaw_frame_max_deg=float(np.rad2deg((rel[0].inv()*rel).magnitude()).max()))
nei=np.linalg.norm(P[:,:,0:3]-P[start,None,:,0:3],axis=2)*1000
phase={k:phase_motion(np.flatnonzero(ph==k)) for k in dict.fromkeys(ph)};cmd=result.get('command') or ('grasp' if result.get('grasp_hold') else 'place');rec=dict(command=cmd,part=result['part'],target=T,target_world_net_mm=float(np.linalg.norm(xy[-1]-xy[start])*1e3),phase=phase,other_parts_gt1mm=int((nei[-1,mask]>1).sum()),other_max_mm=float(nei[-1,mask].max()),other_max_transient_mm=float(nei[start:,mask].max()),target_start_xyz_m=xy[start].tolist(),target_end_xyz_m=xy[-1].tolist())
if cmd=='grasp':rec['from_hold_onset_through_last_observation']=phase_motion(np.arange(np.flatnonzero(ph=='hold')[0],len(ph)))
if cmd=='push':rec['unique_gripper_commands_rad']=np.unique(d['cmd'][:,-1]).tolist(); rec['realized_gripper_minmax_rad']=[float(d['q'][:,-1].min()),float(d['q'][:,-1].max())]
# A full GRASP-prefix PLACE can have a historical 'rest' before carrying.
# Retain its pooled diagnostic, but never charge that gap to terminal stability.
if cmd=='place' and ph[-1]=='rest':
    start=int(np.flatnonzero(ph!='rest')[-1]+1) if np.any(ph!='rest') else 0
    rec['historical_pooled_rest']=dict(phase['rest']); phase['rest']=phase_motion(np.arange(start,len(ph)))
    rec['rest_measurement_scope']=dict(frame_start_inclusive=start,frame_end_inclusive=len(ph)-1,earlier_rest_frames=int(np.count_nonzero(ph[:start]=='rest')),definition='final contiguous post-withdrawal rest observations only')
src.with_suffix('.motion.json').write_text(json.dumps(rec,indent=2)+'\n')
