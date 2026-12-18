"""Recover a visual command from the predeclared target/goal and *only* initial external frame. No post-action entity selection."""
from collect import *
import tempfile,zipfile,io
from PIL import Image
import mujoco,pp_render
sys.path.insert(0,str(repo/'src'));from so101.control_model.command import BaseCommand

def label(d):
 m=json.loads((d/'manifest.json').read_text());src=d/'episode.npz';cal=json.loads((d/'camera.json').read_text());r=m['result'];T=m['target'];W,H=cal['width'],cal['height'];role=[];cam0=cal['external'];diag={}
 def rect(x,y,width,height):return [float(x),float(y),float(max(width,height)),float(min(width,height)),0. if width>=height else -np.pi/2]
 original=mujoco.Renderer
 class Renderer(original):
  def __init__(self,model,*args,**kwargs):super().__init__(model,*args,**kwargs);self.model_ref=model
  def render(self,*args,**kw):
   rgb=super().render(*args,**kw);self.enable_segmentation_rendering();seg=super().render();self.disable_segmentation_rendering();model=self.model_ref
   gids=np.flatnonzero(model.geom_bodyid==model.body(f'brick{T}').id);yy,xx=np.where((seg[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&np.isin(seg[...,0],gids));diag['visible_pixels']=len(xx)
   if len(xx)==0:raise ValueError('target not visible in initial external command image')
   role.append(dict(entity_id='selected-object',role='object',box_cxcywhr=rect((xx.min()+xx.max()+1)/(2*W),(yy.min()+yy.max()+1)/(2*H),(xx.max()-xx.min()+1)/W,(yy.max()-yy.min()+1)/H)))
   cs=self.scene.camera;c=cs[0];pos=np.mean([v.pos for v in cs],axis=0);up=np.asarray(c.up);fw=np.asarray(c.forward);right=np.cross(fw,up);height=float(c.frustum_top-c.frustum_bottom);near=float(c.frustum_near);aspect=W/H
   def project(point):
    v=point-pos;z=v@fw;assert z>0;return [.5+float(v@right/z*near)/(height*aspect),.5-float(v@up/z*near)/height]
   diag['external_camera']=dict(optical_center_m=pos.tolist(),forward=fw.tolist(),up=up.tolist(),vertical_fov_deg=float(np.rad2deg(2*np.arctan(height/(2*near)))),renderer_native_clip_near_m=near)
   if m['command'] in ('place','push'):
    xy=list(map(float,r['env']['GOAL'].split(',')));uv=project(np.r_[xy,-.003]);radius=.010 if m['command']=='place' else .008;circle=np.linspace(0,2*np.pi,73)[:-1];pts=np.array([project(np.r_[xy+radius*np.array([np.cos(a),np.sin(a)]),-.003]) for a in circle]);wh=np.ptp(pts,axis=0);role.append(dict(entity_id='declared-destination-region',role='destination',box_cxcywhr=rect(*uv,*wh)));diag['destination_region']='projected 10 mm PLACE or 8 mm PUSH goal-radius footprint, centered on predeclared XY on support plane'
   return rgb
 with tempfile.TemporaryDirectory() as td0:
  td=Path(td0);mujoco.Renderer=Renderer;os.environ.update(NO_BOX='1',WRIST='0',FRAMES='0:1',TINT='');
  try:pp_render.main(str(src),str(td),f'{W}x{H}',[*cam0['lookat'],cam0['distance'],cam0['azimuth'],cam0['elevation']]);
  finally:mujoco.Renderer=original
  with zipfile.ZipFile(d/'external.png.zip') as z:
   data=z.read('000000.png');arr=Image.open(io.BytesIO(data)).convert('RGB');assert arr.tobytes()==(td/'frames.rgb').read_bytes();diag['source_png_sha256']=hashlib.sha256(data).hexdigest()
 packet=dict(command_id=m['attempt_id'],scene_id=m['attempt_id']+'-initial',source_camera='external',source_timestamp=0.0,phrase=m['command'],entities=role);BaseCommand.from_dict(packet);save(d/'public_command.json',packet);save(d/'label_receipt.json',diag|dict(source='external.png.zip:000000.png',scene_from_initial_recorded_poses=True,reconstructed_labels=True,annotation_method='visible object seg bbox on the original camera + projected predefined goal, no private fields in public command',schema_check='BaseCommand.from_dict only; not trainer load'))
if __name__=='__main__':label(Path(sys.argv[1]))
