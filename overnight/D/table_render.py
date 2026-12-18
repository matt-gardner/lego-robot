"""Instrument only the already-separated ID renderer to measure visible pixels of the actual table. All RGB bytes still come from C's pinned unmodified renderer."""
import os,sys,runpy,hashlib
from pathlib import Path
import mujoco,numpy as np
script=Path(os.environ.get('SHARD_C_RENDER','/tmp/shard-d-render/rust/legophys/grasp/pile_pick/pp_render.py'));assert hashlib.file_digest(open(script,'rb'),'sha256').hexdigest()=='9916f24c7068ec55a9d7afbf117c2867da969ed78094f902e8326ceb917156b3';sys.path.insert(0,str(script.parent));base=mujoco.Renderer
class Capture(base):
 def __init__(self,m,*a,**kw):super().__init__(m,*a,**kw);self.table_id=m.geom('table').id
 def render(self,*a,**kw):
  arr=super().render(*a,**kw)
  if arr.ndim==3 and arr.shape[2]==2:
   mask=(arr[...,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(arr[...,0]==self.table_id);Path(os.environ['VISIBLE_TABLE_BITS']).write_bytes(np.packbits(mask.ravel()).tobytes())
  return arr
mujoco.Renderer=Capture;sys.argv[0]=str(script);runpy.run_path(str(script),run_name='__main__')
