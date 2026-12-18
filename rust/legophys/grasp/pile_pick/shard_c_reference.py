"""Frozen public external-camera click references from frame zero; no simulator IDs in command."""
import json,os,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from shard_c_collect import save,sha,HERE
from pile_pick import TABLE_Z
row=Path(sys.argv[1]);m=json.loads((row/'manifest.json').read_text());W,H=400,300
frozen=row/'frozen_command_source.json';camarg=json.loads(frozen.read_text()).get('source_camera_parameters','0.245,0,0.015,0.49,240,-53') if frozen.exists() else '0.245,0,0.015,0.49,240,-53'
if not (row/'episode.applied.npz').exists():subprocess.run([sys.executable,str(HERE/'shard_c_applied.py'),str(row)],check=True)
with tempfile.TemporaryDirectory() as td:
 p=Path(td);env=dict(os.environ,FRAMES='0:1',WRIST='0',NO_BOX='1',FOLLOW='0',PUBLIC_CAMERA_JSON=str(p/'cam.json'),TARGET_MASK_RAW=str(p/'mask'),LP_NUM_THREADS='1');env.pop('TINT',None)
 env.update(SHARD_C_RENDER=str(HERE/'pp_render.py'),VISIBLE_TABLE_BITS=str(p/'table.bits'));subprocess.run([sys.executable,str(HERE.parents[3]/'overnight/D/table_render.py'),str(row/'episode.npz'),str(p),'--size',f'{W}x{H}','--cam',camarg],env=env,check=True)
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
   table=np.unpackbits(np.fromfile(p/'table.bits',np.uint8)).reshape(H,W);qualified=bool(table[int(v),int(u)]);dest=[float(u),float(v)] if qualified else None
 if uv and qualified:
  import runpy
  Base=runpy.run_path(str(HERE.parents[3]/'src/so101/control_model/command.py'))['BaseCommand']
  def rect(cx,cy,w,h):return [float(cx),float(cy),float(max(w,h)),float(min(w,h)),0. if w>=h else -np.pi/2]
  ents=[dict(entity_id='selected-object',role='object',box_cxcywhr=rect((x.max()+x.min()+1)/(2*W),(y.max()+y.min()+1)/(2*H),(x.max()-x.min()+1)/W,(y.max()-y.min()+1)/H))]
  if dest:
   # Project the predeclared task tolerance footprint around the fixed table point, not the terminal object.
   rad=.010 if m['command']=='place' else .008;pts=[]
   for ang in np.linspace(0,2*np.pi,72,endpoint=False):
    z=delta+rad*np.array([np.cos(ang),np.sin(ang),0]);pts.append([.5+foc*(z@right)/(W*(z@fw)),.5-foc*(z@up)/(H*(z@fw))])
   ents.append(dict(entity_id='declared-destination-region',role='destination',box_cxcywhr=rect(dest[0]/W,dest[1]/H,*np.ptp(pts,axis=0))))
  typed=dict(command_id=row.name,scene_id=row.name+'-initial',source_camera='fixed_external',source_timestamp=0.,phrase=m['command'],entities=ents);Base.from_dict(typed);save(row/'public_base_command.json',typed)
 save(row/'reference_receipt.json',dict(visible_target_pixels=len(x),destination_visible_table_center=qualified if m['command'] in ('push','place') else None,typed_command_checked=bool(uv and qualified),source_time_s=0,source_camera_parameters=camarg,source_rgb_sha256=sha(row/'public_source.png'),renderer_sha256=sha(HERE/'pp_render.py'),trainer_load_tested=False))
 save(row/'public_command.json',dict(schema='frozen-public-pixel-command-v1',command=m['command'],target_description=m['target_part'],source_camera='fixed_external',source_time_s=0,source_tick=0,source_rgb='public_source.png',source_rgb_sha256=sha(row/'public_source.png'),dimensions_wh=[W,H],pixel_convention='top-left origin; integer xy denotes pixel index',target_click_xy=uv,destination_click_xy=dest,goal_reference_type='table point projected to source camera' if m['command'] in ('push','place') else None,public_reference_available=bool(uv and qualified)))
