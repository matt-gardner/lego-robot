"""One official 87079pxf assembly. No generic TEXMAP parser or fallback geometry."""
import colorsys
import hashlib
import io
import numpy as np
import mitsuba as mi
from PIL import Image

DAT='81d2aad4803035149384fcd752a1f266b5c4a41c62c9a7bc438450f1e1b768e9'
PNG='718fe533cec46098cc86b9d066aa9cbeca89a4e6e7207e010c2b6dfcea51255e'

def asset(lib,key,h):
    blob=lib.z.read(lib.names[key]);assert hashlib.sha256(blob).hexdigest()==h,key;return blob

def geometry(lib):
    rows=[s.split() for s in asset(lib,'parts/87079pxf.dat',DAT).decode().splitlines() if s.strip()];i=next(i for i,f in enumerate(rows) if f[:4]==['0','!TEXMAP','START','PLANAR']);refs=[f for f in rows[:i] if f[0]!='0'];assert len(refs)==5 and refs[0][-1]=='s\\87079s01.dat' and all(f[:2]==['4','16'] for f in refs[1:]);body,colors=lib.faces(refs[0][-1]);edge=np.array([f[2:] for f in refs[1:]],float).reshape(4,4,3);v=np.concatenate([body,edge[:,[0,1,2]],edge[:,[0,2,3]]]);colors=np.concatenate([colors,np.full(8,16)]);face=rows[i+1];assert face[:4]==['0','!:','4','0'];xyz=np.array(face[4:],float).reshape(4,3)
    # LDView TREModel::activateTexmap (4bf4db23), independent signed distances
    # to the two planes, NOT a Gram-matrix inverse: the third anchor is skew.
    a,b,c=np.array(rows[i][4:13],float).reshape(3,3);axes=np.stack([b-a,c-a]);uv=((xyz-a)@axes.T)/np.sum(axes*axes,axis=1);return v,colors,xyz,uv

def group(lib,name,frame,profile,solid_mesh):
    from so101.live_dense_photo import _linear
    assert name=='87079pxf';v,c,xyz,uv=geometry(lib);R=np.asarray(frame['ldraw_to_body']).T;scale=frame['metres_per_ldu'];v=(v@R)*scale;keep=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>1e-14;v,c=v[keep],c[keep];g={'type':'shapegroup'};base=colorsys.hsv_to_rgb((int(hashlib.md5(name.encode()).hexdigest()[:6],16)%360)/360,.45,.85)
    for j,k in enumerate(np.unique(c)):
        val=None if k==16 else (int(k)&0xffffff if k>=0x2000000 else lib.colors[int(k)]);rgb=base if val is None else np.array([val>>16,(val>>8)&255,val&255])/255;g['cad'+str(j)]=solid_mesh('cad'+str(j),v[c==k],_linear(rgb),profile)
    im=Image.open(io.BytesIO(asset(lib,'parts/textures/87079pxf.png',PNG)));assert im.mode=='RGB' and im.size==(316,654);pixels=_linear(np.asarray(im,dtype=np.float32)/255).astype(np.float32);tex=mi.load_dict({'type':'bitmap','bitmap':mi.Bitmap(pixels),'raw':True,'wrap_mode':'clamp','filter_type':'bilinear'});props=mi.Properties();props['bsdf']=mi.load_dict({'type':'roughplastic','alpha':profile['plastic_roughness'],'int_ior':profile['plastic_ior'],'diffuse_reflectance':tex});m=mi.Mesh('printed_face',4,2,props,has_vertex_normals=False,has_vertex_texcoords=True);params=mi.traverse(m);params['vertex_positions']=(xyz@R*scale).astype(np.float32).ravel();params['vertex_texcoords']=uv.astype(np.float32).ravel();params['faces']=np.array([0,1,2,0,2,3],np.uint32);params.update();g['print']=m;return g
