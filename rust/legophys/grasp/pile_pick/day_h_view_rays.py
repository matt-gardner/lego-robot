"""Held VIEW evidence with pixel-center nearest-surface camera rays only. No GL/RGB or dynamics."""
import itertools,json,sys
from pathlib import Path
import mujoco as mj
import numpy as np
import pp_render
from pile_pick import quat_rot
from shard_c_collect import OUT,sha,save

def audit(row):
 assert row.parent==OUT
 m=json.loads((row/'manifest.json').read_text());v=json.loads((row/'episode.verify.json').read_text());assert m['original_behavior_pass'] and v['bit_exact_all'] and m['recording_sha256']==v['sha256']==sha(row/'episode.npz')
 with np.load(row/'episode.npz') as z:
  r=json.loads(str(z['result']));t=z['t'];q=z['q'];b=z['bodies'];ph=z['phase'];cmd=z['cmd'];tp=z['tick_phase'];k=r['view']['hold_ticks'];assert r['command']=='view' and r['pass'] and k*r['dt']>=.999 and set(tp)<={'approach','settle','view'} and np.all(tp[-k:]=='view') and np.all(cmd[-k:]==cmd[-1]) and len(cmd)==len(tp) and abs(len(cmd)*r['dt']-t[-1])<1e-8
  ix=np.flatnonzero(ph=='view');assert len(ix)>=30 and np.array_equal(ix,np.arange(ix[0],len(t)))
  model,lo,hi,texts,T=pp_render.original_scene_model(z);data=mj.MjData(model);cid=model.camera('wrist_cam').id;target_id=model.body(f'brick{T}').id
  bmid=[model.body(f'brick{i}').mocapid[0] for i in range(len(texts))];jid=[model.joint(x).qposadr[0] for x in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')];W,H=640,480;focal=(H/2)/np.tan(np.deg2rad(model.cam_fovy[cid]/2));corners=np.array(list(itertools.product(*zip(lo[T],hi[T]))));grp=np.array([1,1,1,0,0,0],dtype=np.uint8);rows=[]
  for i in ix:
   data.qpos[jid]=q[i];data.mocap_pos[bmid]=b[i,:,:3];data.mocap_quat[bmid]=b[i,:,3:];mj.mj_fwdPosition(model,data);pos=data.cam_xpos[cid];rot=data.cam_xmat[cid].reshape(3,3);cc=(corners@quat_rot(b[i,T,3:]).T+b[i,T,:3]-pos)@rot;assert (-cc[:,2]).min()>0
   uv=np.c_[W/2+focal*cc[:,0]/-cc[:,2],H/2-focal*cc[:,1]/-cc[:,2]];low=np.maximum(0,np.floor(uv.min(0)).astype(int)-2);high=np.minimum([W,H],np.ceil(uv.max(0)).astype(int)+3);X,Y=np.meshgrid(np.arange(low[0],high[0]),np.arange(low[1],high[1]));X=X.ravel();Y=Y.ravel();vec=np.c_[(X+.5-W/2)/focal,-(Y+.5-H/2)/focal,-np.ones(len(X))]@rot.T;vec/=np.linalg.norm(vec,axis=1)[:,None];ids=np.full(len(X),-1,dtype=np.int32);dist=np.zeros(len(X));
   if len(X):mj.mj_multiRay(model,data,pos,vec.ravel(),grp,True,-1,ids,dist,None,len(X),10.)
   hit=(ids>=0)&(model.geom_bodyid[ids]==target_id);u=X[hit];y=Y[hit];bbox=[int(u.min()),int(y.min()),int(u.max()),int(y.max())] if len(u) else None;passed=bool(len(u)>=3072 and bbox[2]-bbox[0]>=40 and bbox[3]-bbox[1]>=40);rows.append(dict(frame=int(i),t_s=float(t[i]),pixels=int(len(u)),bbox_xyxy=bbox,passed=passed))
  result=dict(recording_sha256=v['sha256'],target_index=T,target_part=m['target_part'],fixture_sha256=sha(pp_render.FX),method='Pixel-center nearest-hit multiRay on original pp_render collision/arm visual scene, groups 0-2; no GL, raster, photoreal RGB or dynamics. Query only conservative projected target AABB; count pixels whose nearest unoccluded geometry belongs to named target.',width=W,height=H,threshold='s1750_test_view_end: all held frames >=3072 pixels and bbox x1-x0,y1-y0 each >=40',hold_ticks=k,held_frames=len(ix),min_held_pixels=min(x['pixels'] for x in rows),final_wrist_xyz_m=pos.tolist(),final_wrist_rot_local_to_world=rot.tolist(),final_q_rad=q[-1].tolist(),final_wrist_fovy_deg=float(model.cam_fovy[cid]),frames=rows,passed=all(x['passed'] for x in rows),rgb_exported=False)
  save(row/'held_view_endpoint.json',result);print(row.name,result['passed'],result['min_held_pixels'],rows[-1],flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:audit(OUT/name)
