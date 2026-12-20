"""Exact single planar printed quad in the five verified official LDraw root parts; other dialects still fail closed."""
import colorsys,hashlib,io
import numpy as np
import mitsuba as mi
from PIL import Image

SUPPORTED={'39266p01','39266p02','39266p03','3622p06','90498pt0','87079pxf'}


def printed_group(lib,name,frame,profile,solid_mesh):
    if name=='87079pxf':
        from .dense_defender_tile import group
        return group(lib,name,frame,profile,solid_mesh)
    root='parts/'+name+'.dat';lines=[s.split() for s in lib.z.read(lib.names[root]).decode('utf-8-sig').splitlines() if s.strip()];starts=[i for i,f in enumerate(lines) if f[:2]==['0','!TEXMAP'] and f[2:3]==['START']];assert len(starts)==1;i=starts[0];tag=lines[i];assert tag[:4]==['0','!TEXMAP','START','PLANAR'] and len(tag)==14
    refs=[f for f in lines[:i] if f[0]!='0'];assert len(refs)==1 and refs[0][:2]==['1','16'] and np.array_equal(np.array(refs[0][2:14],float),[0,0,0,1,0,0,0,1,0,0,0,1]);assert ['CW'] not in [f[-1:] for f in lines if 'BFC' in f]
    face=lines[i+1];assert face[:4]==['0','!:','4','16'] and len(face)==16 and lines[i+2]==['0','!TEXMAP','FALLBACK'] and lines[i+3]==face[2:] and lines[i+4:] in ([],[['0','!TEXMAP','END']]);sub=refs[0][14].replace('\\','/');assert sub.endswith('.dat');v,c=lib.faces(sub);keep=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>1e-14;v=v[keep];c=c[keep];R=np.asarray(frame['ldraw_to_body']).T;scale=frame['metres_per_ldu'];v=v@R*scale
    base=np.array(colorsys.hsv_to_rgb((int(hashlib.md5(name.encode()).hexdigest()[:6],16)%360)/360,.45,.85));lin=lambda rgb:np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);group={'type':'shapegroup'}
    for j,k in enumerate(np.unique(c)):
        val=None if k==16 else (int(k)&0xffffff if k>=0x2000000 else lib.colors[int(k)]);rgb=base if val is None else np.array([val>>16,(val>>8)&255,val&255])/255;group['cad'+str(j)]=solid_mesh('cad'+str(j),v[c==k],lin(rgb),profile)
    xyz=np.array(face[4:],float).reshape(4,3);p0,p1,p2=np.array(tag[4:13],float).reshape(3,3);axes=np.stack([p1-p0,p2-p0]);uv=(xyz-p0)@axes.T@np.linalg.inv(axes@axes.T);assert np.allclose(np.sort(uv,axis=0),[[0,0],[0,0],[1,1],[1,1]],atol=1e-8)
    im=np.asarray(Image.open(io.BytesIO(lib.z.read(lib.names['parts/textures/'+tag[-1].lower()]))).convert('RGBA'),np.float32)/255.;alpha=im[:,:,3:];pixels=(lin(im[:,:,:3])*alpha+lin(base)[None,None,:]*(1-alpha)).astype(np.float32);assert pixels.std()>0
    tex=mi.load_dict({'type':'bitmap','bitmap':mi.Bitmap(np.ascontiguousarray(pixels)),'raw':True,'wrap_mode':'clamp','filter_type':'bilinear'});props=mi.Properties();props['bsdf']=mi.load_dict({'type':'roughplastic','alpha':profile['plastic_roughness'],'int_ior':profile['plastic_ior'],'diffuse_reflectance':tex});m=mi.Mesh('printed_face',4,2,props,has_vertex_normals=False,has_vertex_texcoords=True);params=mi.traverse(m);params['vertex_positions']=(xyz@R*scale).astype(np.float32).ravel();params['vertex_texcoords']=uv.astype(np.float32).ravel();params['faces']=np.array([0,1,2,0,2,3],np.uint32);params.update();group['print']=m;return group
