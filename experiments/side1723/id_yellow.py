"""Match a visible body to its native index using actual arch video camera, segmentation geometry IDs and pose."""
import os,sys,json,tempfile
from pathlib import Path
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless',FRAMES='0:1',FOLLOW='1')
import mujoco as mj,numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick'));import pp_render
D=Path('/mnt/dockyard/lego-robot-data/outputs/side1723/s1723t109');d=np.load(D/'grasp.npz');texts=json.loads(str(d['texts']));old=mj.Renderer.render

def render(self,*args,**kw):
 rgb=old(self).copy();self.enable_segmentation_rendering();seg=old(self);self.disable_segmentation_rendering();gid=seg[:,:,0];valid=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(gid>=0);bodies=self._model.geom_bodyid[np.where(valid,gid,0)]; img=Image.fromarray(rgb);draw=ImageDraw.Draw(img);out=[]
 for i,t in enumerate(texts):
  yy,xx=np.where(valid & (bodies==self._model.body(f'brick{i}').id));
  if len(xx)<20:continue
  # Left half of settled first frame; label visible parts near bottom.
  if np.mean(xx)>275 or np.max(yy)<135:continue
  p=np.argmin((xx-xx.mean())**2+(yy-yy.mean())**2);x,y=xx[p],yy[p];m=json.loads(t);col=rgb[yy,xx].mean(0);out.append((i,m['part_id'],m['provenance']['description'],[int(x),int(y)],len(xx),col.round().astype(int).tolist()));draw.text((x-5,y-6),str(i),fill='white',stroke_width=1,stroke_fill='black')
 img.save(D/'yellow-id.png');print(json.dumps(out,indent=1));return rgb
mj.Renderer.render=render
with tempfile.TemporaryDirectory() as tmp:pp_render.main(str(D/'grasp.npz'),tmp,'512x384',[.24,0,.04,.22,235,-28])
