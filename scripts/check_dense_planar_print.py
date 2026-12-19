"""Build all five print materials and freshly render the failing Ferrari tile head-on, separate from the trainer."""
import argparse,zipfile,io,json,hashlib
from pathlib import Path
import numpy as np
import mitsuba as mi
from PIL import Image
from so101.live_dense_photo import _Library,_mesh,PROFILES
from so101.dense_planar_print import SUPPORTED,printed_group
from so101.control_model.dense_tape import read,write,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('library',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=False);mi.set_variant('metal_ad_rgb');profile=read(PROFILES/'pile_pathtrace_v1.json');frame=dict(ldraw_to_body=np.eye(3).tolist(),metres_per_ldu=.0004);checks={}
    with zipfile.ZipFile(a.library/'complete.zip') as ar:
        lib=_Library(ar,a.library)
        for name in sorted(SUPPORTED):
            g=printed_group(lib,name,frame,profile,_mesh);m=g['print'];q=mi.traverse(m);uv=np.asarray(q['vertex_texcoords']).reshape(4,2);assert len(np.unique(uv,axis=0))==4 and set(map(tuple,uv))=={(0,0),(0,1),(1,0),(1,1)};im=ar.read(lib.names['parts/textures/'+name+'.png']);checks[name]=dict(source_png_sha256=hashlib.sha256(im).hexdigest(),texture_size=Image.open(io.BytesIO(im)).size,uv=uv.tolist())
            if name!='90498pt0':continue
            scene=mi.load_dict(dict(type='scene',tile=g,instance={'type':'instance','group':{'type':'ref','id':'tile'}},env={'type':'constant','radiance':1.},integrator={'type':'path','max_depth':3},sensor={'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[0,-.17,0],target=[0,0,0],up=[0,0,1]),'fov':48.,'film':{'type':'hdrfilm','width':512,'height':256}}));out=np.array(mi.Bitmap(mi.render(scene,spp=16,seed=61001)).convert(mi.Bitmap.PixelFormat.RGB,mi.Struct.Type.UInt8,srgb_gamma=True));assert out.shape==(256,512,3);Image.fromarray(out).save(a.out/'ferrari-tile.png')
    write(a.out/'render-receipt.json',dict(variant=mi.variant(),builds=checks,image_sha256=sha(a.out/'ferrari-tile.png')))
if __name__=='__main__':main()
