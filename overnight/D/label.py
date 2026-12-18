"""Translate initial external source-frame measurements into BaseCommand, not a simulator state.
Uses shard C's pinned separate non-MSAA segmentation renderer; RGB is not labeled or recolored.
"""
from collect import *
import tempfile,zipfile,io
from PIL import Image
# This pure BaseCommand module has no trainer dependencies; its parent package's __init__ imports torch/cv2.
import runpy
BaseCommand=runpy.run_path(str(repo/'src/so101/control_model/command.py'))['BaseCommand']
render=Path(os.environ.get('SHARD_C_RENDER','/tmp/shard-d-render/rust/legophys/grasp/pile_pick/pp_render.py'));render_sha='9916f24c7068ec55a9d7afbf117c2867da969ed78094f902e8326ceb917156b3'
def rect(x,y,width,height):return [float(x),float(y),float(max(width,height)),float(min(width,height)),0. if width>=height else -np.pi/2]
def label(d):
 assert sha(render)==render_sha;m=json.loads((d/'manifest.json').read_text());src=d/'episode.npz';cal=json.loads((d/'camera.json').read_text());r=m['result'];W,H=cal['width'],cal['height'];role=[];cam0=cal['external'];diag={}
 with tempfile.TemporaryDirectory() as td0:
  td=Path(td0);ee=dict(os.environ,NO_BOX='1',WRIST='0',FRAMES='0:1',FOLLOW='0',TINT='',TARGET_MASK_RAW=str(td/'mask'),PUBLIC_CAMERA_JSON=str(td/'projection.json'),VISIBLE_TABLE_BITS=str(td/'table.bits'));cargs=[*cam0['lookat'],cam0['distance'],cam0['azimuth'],cam0['elevation']];subprocess.run([sys.executable,str(Path(__file__).with_name('table_render.py')),str(src),str(td),'--size',f'{W}x{H}','--cam',','.join(map(str,cargs))],env=ee,check=True)
  with zipfile.ZipFile(d/'external.png.zip') as z:
   data=z.read('000000.png');arr=Image.open(io.BytesIO(data)).convert('RGB');assert arr.tobytes()==(td/'frames.rgb').read_bytes();diag['source_png_sha256']=hashlib.sha256(data).hexdigest()
  mask=np.unpackbits(np.fromfile(td/'mask',np.uint8)).reshape(H,W);yy,xx=np.where(mask);diag['visible_pixels']=len(xx)
  if len(xx):role.append(dict(entity_id='selected-object',role='object',box_cxcywhr=rect((xx.min()+xx.max()+1)/(2*W),(yy.min()+yy.max()+1)/(2*H),(xx.max()-xx.min()+1)/W,(yy.max()-yy.min()+1)/H)))
  cam=json.loads((td/'projection.json').read_text());pos=np.array(cam['pos']);fw=np.array(cam['forward']);up=np.array(cam['up']);right=np.cross(fw,up);height=cam['frustum_top']-cam['frustum_bottom'];near=cam['frustum_near'];aspect=W/H;diag['external_camera']=cam
  def project(point):
   v=point-pos;z=v@fw;assert z>0;return [.5+float(v@right/z*near)/(height*aspect),.5-float(v@up/z*near)/height]
  if m['command'] in ('place','push'):
   xy=np.fromstring(r['env']['GOAL'],sep=',');uv=project(np.r_[xy,-.003]);radius=.010 if m['command']=='place' else .008;circle=np.linspace(0,2*np.pi,73)[:-1];pts=np.array([project(np.r_[xy+radius*np.array([np.cos(a),np.sin(a)]),-.003]) for a in circle]);wh=np.ptp(pts,axis=0);role.append(dict(entity_id='declared-destination-region',role='destination',box_cxcywhr=rect(*uv,*wh)));diag['destination_region']='projected 10 mm PLACE or 8 mm PUSH goal-radius footprint, centered on predeclared XY on support plane'
   from visibility import dest_vis
   diag['destination_visibility']=dest_vis(cam,W,H,xy,radius,np.unpackbits(np.fromfile(td/'table.bits',np.uint8)).reshape(H,W).astype(bool))
 if not diag['visible_pixels'] or not diag.get('destination_visibility',{'grounded':True})['grounded']:
  save(d/'label_receipt.json',diag|dict(source='external.png.zip:000000.png',public_reference_available=False,reason='target or destination center occluded',source_time_s=0.0,source_camera='external'));raise ValueError('public source entity not visible in initial external command image')
 packet=dict(command_id=m['attempt_id'],scene_id=m['attempt_id']+'-initial',source_camera='external',source_timestamp=0.0,phrase=m['command'],entities=role);BaseCommand.from_dict(packet);save(d/'public_command.json',packet);save(d/'label_receipt.json',diag|dict(source='external.png.zip:000000.png',scene_from_initial_recorded_poses=True,reconstructed_labels=True,annotation_method='separate non-MSAA visible object segmentation bbox on original RGB camera + projected predefined goal, no private fields in public command',schema_check='BaseCommand.from_dict only; not trainer load',renderer_sha256=render_sha))
if __name__=='__main__':label(Path(sys.argv[1]))
