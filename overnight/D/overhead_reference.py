"""Optional extra frame-zero source, never replacement of an original observation. A single fixed high external camera for EVERY recorded trajectory, regardless of original visibility/pass. No endpoint data used to choose camera, target or goal."""
from collect import *
from label import BaseCommand,render,render_sha,rect
from PIL import Image
import tempfile
W,H=640,480;camarg='.205,0,.01,.40,145,-72';cut=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp()
def one(d,m):
 src=d/'episode.npz';assert sha(src)==m['recording_sha256'] and sha(render)==render_sha;target=m['target'];out=d/'overhead_reference';out.mkdir(exist_ok=True)
 with tempfile.TemporaryDirectory() as td0:
  td=Path(td0);ee=dict(os.environ,FRAMES='0:1',FOLLOW='0',WRIST='0',NO_BOX='1',TINT='',TARGET_MASK_RAW=str(td/'seg.bin'),PUBLIC_CAMERA_JSON=str(td/'cal.json'),VISIBLE_TABLE_BITS=str(td/'table.bits'));cmd=[sys.executable,str(Path(__file__).with_name('table_render.py')),str(src),str(td),'--size',f'{W}x{H}','--cam',camarg]
  with (out/'render.log').open('a') as log:subprocess.run(cmd,cwd=tools,env=ee,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=140)
  raw=(td/'frames.rgb').read_bytes();assert len(raw)==W*H*3;img=Image.frombytes('RGB',(W,H),raw);rgb=out/'source.png';img.save(rgb);assert Image.open(rgb).convert('RGB').tobytes()==raw;mask=np.unpackbits(np.fromfile(td/'seg.bin',np.uint8)).reshape(H,W);yy,xx=np.where(mask);cam=json.loads((td/'cal.json').read_text());source_sha=sha(rgb);receipt=dict(source='source.png',source_sha256=source_sha,frame=0,source_time_s=0.0,source_completed_ticks=0,width=W,height=H,visible_pixels=len(xx),fixed_camera=camarg,calibration=cam,render_sha256=render_sha,source_episode_sha256=m['recording_sha256'],policy='single fixed supplemental frame-0 camera for every recorded D episode; original RGB/public command unchanged; this is retrospective rendering of the actual initial state, not an original hardware or online image',public_command_available=False,trainer_load_test=False);entities=[]
  if len(xx):entities.append(dict(entity_id='selected-object',role='object',box_cxcywhr=rect((xx.min()+xx.max()+1)/(2*W),(yy.min()+yy.max()+1)/(2*H),(xx.max()-xx.min()+1)/W,(yy.max()-yy.min()+1)/H)))
  if m['command'] in ('place','push'):
   xy=np.fromstring(m['result']['env']['GOAL'],sep=',');pos=np.array(cam['pos']);fw=np.array(cam['forward']);up=np.array(cam['up']);right=np.cross(fw,up);foc=H*cam['frustum_near']/(cam['frustum_top']-cam['frustum_bottom'])
   def project(point):
    v=point-pos;z=v@fw;assert z>0;return [.5+foc/W*float(v@right/z),.5-foc/H*float(v@up/z)]
   uv=project(np.r_[xy,-.003]);radius=.01 if m['command']=='place' else .008;circle=np.linspace(0,2*np.pi,73)[:-1];pts=np.array([project(np.r_[xy+radius*np.array([np.cos(a),np.sin(a)]),-.003]) for a in circle]);wh=np.ptp(pts,axis=0);receipt['destination_visible']=all(0<=c<1 for c in uv)
   from visibility import dest_vis
   receipt['destination_visibility']=dest_vis(cam,W,H,xy,radius,np.unpackbits(np.fromfile(td/'table.bits',np.uint8)).reshape(H,W).astype(bool));receipt['destination_visible']=receipt['destination_visibility']['grounded']
   if receipt['destination_visible']:entities.append(dict(entity_id='declared-destination-region',role='destination',box_cxcywhr=rect(*uv,*wh)))
  if len(xx) and receipt.get('destination_visible',True):
   packet=dict(command_id=m['attempt_id'],scene_id=m['attempt_id']+'-initial',source_camera='fixed_external_overhead_640',source_timestamp=0.0,phrase=m['command'],entities=entities);BaseCommand.from_dict(packet);save(out/'public_command.json',packet);receipt['public_command_available']=True
  save(out/'receipt.json',receipt);print(d.name,'target source pixels',len(xx),flush=True)
if __name__=='__main__':
 while time.time()<cut:
  if int(Path('/sys/fs/cgroup/memory.current').read_text())>2_900_000_000:time.sleep(20);continue
  todo=[]
  for f in sorted(root.glob('D*/manifest.json')):
   m=json.loads(f.read_text());out=f.parent/'overhead_reference'
   if m['status']=='recorded' and not (out/'receipt.json').exists() and not (out/'error.json').exists():todo.append((f.parent,m))
  if not todo:time.sleep(20);continue
  d,m=todo[0]
  try:one(d,m)
  except Exception:
   out=d/'overhead_reference';out.mkdir(exist_ok=True);save(out/'error.json',dict(error=traceback.format_exc(),time=now()))
