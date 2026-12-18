"""Per recorded command: track target through close/lift/release and the largest neighbour motion by phase."""
from pathlib import Path
import sys,json,numpy as np
from scipy.spatial.transform import Rotation
p=Path(sys.argv[1]); d=np.load(p);r=json.loads(str(d['result']));T=int(d['target']);t=d['t'];phase=d['phase'];B=d['bodies'];L=d['links'][:,4];txt=[json.loads(s) for s in json.loads(str(d['texts']))];names=[s['part_id'] for s in txt];
loc=Rotation.from_quat(L[:,[4,5,6,3]]).inv(); pos=loc.apply(B[:,T,:3]-L[:,:3]);rot=loc*Rotation.from_quat(B[:,T,:][:,[4,5,6,3]]);start=np.where(phase=='settle')[0][-1]; mask=np.array([i for i in range(len(txt)) if i!=T]);phases=[]
for ph in dict.fromkeys(phase):
 ii=np.flatnonzero(phase==ph);i,j=ii[0],ii[-1];delta=np.linalg.norm(B[ii][:,mask,:3]-B[start,mask,:3],axis=-1)*1000;idx=np.unravel_index(delta.argmax(),delta.shape);adj=np.max(np.linalg.norm(np.diff(B[ii][:,mask,:3],axis=0),axis=-1))*1000 if len(ii)>1 else 0
 phases.append(dict(phase=str(ph),time_s=[t[i],t[j]],target_end_xyz_mm=(B[j,T,:3]*1000).tolist(),target_z_vs_settle_mm=(B[j,T,2]-B[start,T,2])*1000,jaw_rel_range_mm=np.linalg.norm(pos[ii]-pos[i],axis=-1).max()*1000,jaw_rotation_from_phase_start_deg=np.rad2deg((rot[i].inv()*rot[ii]).magnitude().max()),max_neighbour_vs_settled_mm=delta[idx],worst_id=[int(mask[idx[1]]),names[mask[idx[1]]]],max_neighbour_between_frames_mm=adj))
result={k:r.get(k) for k in ('picked','grasp_pass','placed','aborted','grasp_hold','pivot_abort','pivot_in_grip_deg','lift_mm','goal_xy_m','final_xy_error_mm','final_z_above_rest_mm','final_up_face_tilt_deg','final_speed_m_s','neighbours','legophys_config','dt','robot_sha256','native','env')};result.update(target=T,part=names[T],description=txt[T]['provenance']['description'],command=p.stem,phases=phases,transient_jaw_motion_vs_close_end={});
close=np.where(phase=='close')[0][-1];
for ph in ('lift','hold','transport','place'):
 ii=np.flatnonzero(phase==ph)
 if len(ii):result['transient_jaw_motion_vs_close_end'][ph]={'max_mm':float(np.linalg.norm(pos[ii]-pos[close],axis=-1).max()*1000),'max_deg':float(np.rad2deg((rot[close].inv()*rot[ii]).magnitude().max()))}
if np.any(phase=='hold'):
 i=int(np.flatnonzero(phase=='hold')[0])-1  # last lift frame is the hold boundary, before the first sampled hold tick
 dist=np.linalg.norm(pos[i:]-pos[i],axis=1)*1000;ang=np.rad2deg((rot[i].inv()*rot[i:]).magnitude());result['hold_onset_through_final']=dict(start_s=t[i],end_s=t[-1],samples=len(dist),max_mm=dist.max(),end_mm=dist[-1],max_deg=ang.max(),end_deg=ang[-1])
p.with_suffix('.outcome.json').write_text(json.dumps(result,indent=1)+'\n')
