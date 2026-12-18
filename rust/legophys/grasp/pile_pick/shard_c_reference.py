"""Frozen public external-camera click references from frame zero; no simulator IDs in command."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from shard_c_collect import save,sha,HERE
from pile_pick import TABLE_Z
row=Path(sys.argv[1]);from shard_f_stage_entry import enter
enter(row,'reference');m=json.loads((row/'manifest.json').read_text());W,H=400,300
if not (row/'episode.applied.npz').exists():subprocess.run([sys.executable,str(HERE/'shard_c_applied.py'),str(row)],check=True)
# Prospective camera policy fixed before generation for F-003 onward. Never switch camera after judging one frame.
seq=int(row.name.split('-')[2 if row.name.startswith('F-held-') else 1]);camera='.205,0,.01,.40,145,-72' if seq>=3 else '0.245,0,0.015,0.49,240,-53'
with tempfile.TemporaryDirectory() as td:
 p=Path(td);env=dict(os.environ,FRAMES='0:1',WRIST='0',NO_BOX='1',FOLLOW='0',PUBLIC_CAMERA_JSON=str(p/'cam.json'),TARGET_MASK_RAW=str(p/'mask'),VISIBLE_TABLE_BITS=str(p/'table'),LP_NUM_THREADS='1');env.pop('TINT',None)
 subprocess.run([sys.executable,str(HERE/'pp_render.py'),str(row/'episode.npz'),str(p),'--size',f'{W}x{H}','--cam',camera],env=env,check=True)
 rgb=Image.frombytes('RGB',(W,H),(p/'frames.rgb').read_bytes());rgb.save(row/'public_source.png');mask=np.unpackbits(np.fromfile(p/'mask',dtype=np.uint8)).reshape(H,W).astype(bool);y,x=np.nonzero(mask);uv=None
 if len(x):
  # Select a visible surface pixel deep inside the segmented region, even for disjoint masks.
  from scipy.ndimage import distance_transform_edt
  v,u=np.unravel_index(distance_transform_edt(mask).argmax(),mask.shape);uv=[int(u),int(v)]
 dest=None;qualified=m['command'] not in ('push','place');cam=json.loads((p/'cam.json').read_text())
 if not qualified:
  # Ray projection for a fixed free perspective camera with square pixels.
  goal=np.r_[list(map(float,m['goal_xy'].split(','))),TABLE_Z];delta=goal-np.array(cam['pos']);fw=np.array(cam['forward']);up=np.array(cam['up']);right=np.cross(fw,up);dep=delta@fw;foc=H*cam['frustum_near']/(cam['frustum_top']-cam['frustum_bottom']);u=W/2+foc*(delta@right)/dep;v=H/2-foc*(delta@up)/dep
  if dep>0 and 0<=u<W and 0<=v<H:
   table=np.unpackbits(np.fromfile(p/'table',dtype=np.uint8)).reshape(H,W);visible=bool(table[int(v),int(u)])
   if visible:dest=[float(u),float(v)];qualified=True
  save(row/'destination_visibility.json',dict(projected_xy=[float(u),float(v)],visible_table_center=bool(qualified),method='actual initial camera object-ID render; not used as actor input'))
 save(row/'public_command.json',dict(schema='frozen-public-pixel-command-v1',command=m['command'],target_description=m['target_part'],resting_face_request=('same face up as before the grasp' if m['command']=='place' else None),source_camera='fixed_external',fixed_camera_config=camera,source_time_s=0,source_tick=0,source_rgb='public_source.png',source_rgb_sha256=sha(row/'public_source.png'),dimensions_wh=[W,H],pixel_convention='top-left origin; integer xy denotes pixel index',target_click_xy=uv,destination_click_xy=dest,goal_reference_type='table point projected to source camera' if m['command'] in ('push','place') else None,public_reference_available=bool(uv and qualified)))
