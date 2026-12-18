"""Lossless unannotated wrist RGB, causal q/action intervals, separate mask labels."""
import json,os,sys,subprocess,tempfile
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from shard_c_collect import HERE,sha,save
import time
export_clock=time.monotonic()
row=Path(sys.argv[1]);from shard_f_stage_entry import enter
enter(row,'inputs');m=json.loads((row/'manifest.json').read_text()); f=row/'episode.npz'; w,h=256,192
with np.load(f,allow_pickle=False) as d:
 t=d['t']; q=d['q']; ctrl=d['cmd']; ticks=np.rint(t/.002).astype(np.int64); assert ticks[0]==0 and ticks[-1]<=len(ctrl) and np.all(np.diff(ticks)>0); assert np.isfinite(ctrl).all() and np.isfinite(q).all()
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp); env=dict(os.environ,WRIST='1',NO_BOX='1',TARGET_MASK_RAW=str(tmp/'mask'),LP_NUM_THREADS='1'); env.pop('TINT',None)
  subprocess.run([sys.executable,str(HERE/'pp_render.py'),str(f),str(tmp),'--size',f'{w}x{h}'],env=env,check=True)
  rgb=np.memmap(tmp/'frames.rgb',dtype='uint8',mode='r').reshape(len(t),h,w,3); assert rgb.max()>rgb.min(); mask=np.fromfile(tmp/'mask',dtype='uint8').reshape(len(t),h*w//8)
  # The pre-action observation i owns commands[ticks[i]:ticks[i+1]], never commands used to reach observation i.
  starts=ticks; ends=np.r_[ticks[1:],len(ctrl)]; assert np.array_equal(starts[1:],ends[:-1]); assert np.all(ends>=starts)
  np.savez_compressed(row/'inputs.npz',rgb_wrist=rgb,joints_rad=q,obs_time_s=t)
  np.savez_compressed(row/'supervision.npz',absolute_joint_targets_rad=ctrl,action_tick_start=starts,action_tick_end_exclusive=ends,target_mask_packbits=mask,mask_hw=np.array([h,w]))
  # Real wrist-only preview (10 fps; explicitly includes final observation).
  enc=imageio_ffmpeg.write_frames(str(row/'wrist.mp4'),(w,h),fps=10,codec='libx264',output_params=['-threads','1']); enc.send(None)
  for i in np.unique(np.r_[np.arange(0,len(t),3),len(t)-1]):enc.send(rgb[i].tobytes())
  enc.close(); meta=json.loads((tmp/'meta.json').read_text()); counts=np.unpackbits(mask,axis=1).sum(axis=1)
 with np.load(row/'inputs.npz',allow_pickle=False) as x,np.load(row/'supervision.npz',allow_pickle=False) as y:
  assert x['rgb_wrist'].shape==(len(t),h,w,3) and np.array_equal(x['joints_rad'],q) and np.array_equal(y['absolute_joint_targets_rad'],ctrl) and np.array_equal(y['target_mask_packbits'],mask)
 labels=dict(command=m['command'],target_part=m['target_part'],instance_in_scene=m['target_index'],goal_xy_preaction=m['goal_xy'] if m['command'] in ('push','place') else None)
 save(row/'labels.json',labels);save(row/'inputs.receipt.json',dict(schema='dense-wrist-causal-v1',visual_export_wall_s=time.monotonic()-export_clock,rgb_style='untinted collision-shape palette; render-only kinematics; no annotations',camera='wrist_cam',tick_s=.002,frames=len(t),controls=len(ctrl),aligned_load_verified=True,trainer_load_tested=False,private_context_excluded=True,terminal_mask_pixels=int(counts[-1]),visible_observations=int(np.count_nonzero(counts)),terminal_time_s=float(t[-1]),actual_images=True,max_link_mismatch_mm=meta['max_link_mismatch_mm'],files={k:sha(row/k) for k in ('inputs.npz','supervision.npz','labels.json','wrist.mp4')}))
