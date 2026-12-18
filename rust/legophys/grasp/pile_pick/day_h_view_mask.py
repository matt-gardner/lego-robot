"""Original held-frame geom-ID test, ID buffers only; no RGB export, training, or dynamics."""
import sys,json
import numpy as np
import mujoco as mj
from shard_c_collect import OUT,sha,save
import pp_render

def audit(row):
 m=json.loads((row/'manifest.json').read_text());v=json.loads((row/'episode.verify.json').read_text());assert m['original_behavior_pass'] and v['bit_exact_all'] and m['recording_sha256']==v['sha256']==sha(row/'episode.npz');rows=[]
 with np.load(row/'episode.npz') as z:
  model,lo,hi,texts,T=pp_render.original_scene_model(z);data=mj.MjData(model);model.vis.global_.offwidth=640;model.vis.global_.offheight=480;model.vis.quality.offsamples=4;cid=model.camera('wrist_cam').id;target_ids=np.flatnonzero(model.geom_bodyid==model.body(f'brick{T}').id);opt=mj.MjvOption();opt.geomgroup[:]=[1,1,1,0,0,0];bmid=[model.body(f'brick{i}').mocapid[0] for i in range(len(texts))];jid=[model.joint(x).qposadr[0] for x in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')];b=z['bodies'];q=z['q'];t=z['t'];ix=np.flatnonzero(z['phase']=='view');r=json.loads(str(z['result']));k=r['view']['hold_ticks'];tp=z['tick_phase'];cmd=z['cmd'];assert r['command']=='view' and r['pass'] and k*r['dt']>=.999 and set(tp)<={'approach','settle','view'} and np.all(tp[-k:]=='view') and np.all(cmd[-k:]==cmd[-1]) and len(cmd)==len(tp) and abs(len(cmd)*r['dt']-t[-1])<1e-8 and len(ix)>=30 and np.array_equal(ix,np.arange(ix[0],len(t)))
  with mj.Renderer(model,480,640,max_geom=20000) as rnd:
   rnd.enable_segmentation_rendering()
   for i in ix:
    data.qpos[jid]=q[i];data.mocap_pos[bmid]=b[i,:,:3];data.mocap_quat[bmid]=b[i,:,3:];mj.mj_kinematics(model,data);mj.mj_camlight(model,data);rnd.update_scene(data,'wrist_cam',opt);seg=rnd.render();yy,xx=np.where((seg[...,1]==int(mj.mjtObj.mjOBJ_GEOM))&np.isin(seg[...,0],target_ids));box=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())] if len(xx) else None;rows.append(dict(frame=int(i),t_s=float(t[i]),pixels=int(len(xx)),bbox_xyxy=box,passed=bool(len(xx)>=3072 and box[2]-box[0]>=40 and box[3]-box[1]>=40)))
   camR=data.cam_xmat[cid].reshape(3,3).tolist()
  out=dict(recording_sha256=v['sha256'],target_index=T,target_part=m['target_part'],method='Original s1750_test_view_end / pp_render wrist geom-ID raster path only, original 640x480 and 4x MSAA; all held frames. No RGB, no physics steps.',fixture_sha256=sha(pp_render.FX),threshold='s1750_test_view_end: all held frames >=3072 pixels and bbox x1-x0,y1-y0 each >=40',hold_ticks=k,held_frames=len(ix),frames=rows,min_held_pixels=min(x['pixels'] for x in rows),final_wrist_xyz_m=data.cam_xpos[cid].tolist(),final_wrist_rot_local_to_world=camR,final_q_rad=q[-1].tolist(),passed=all(x['passed'] for x in rows),rgb_exported=False);save(row/'held_view_geometry_id.json',out);print(row.name,out['passed'],out['min_held_pixels'],rows[-1],flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:audit(OUT/name)
