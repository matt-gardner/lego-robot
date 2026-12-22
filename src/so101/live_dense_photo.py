"""Persistent renderer for recorded Rust episodes. No dynamics, raster I/O or image cache on disk.

One instance per serial consumer; a Mitsuba scene is mutable and not thread-safe.
SO101_LDRAW_SOURCE may override the directory containing complete.zip and ldraw/LDConfig.ldr.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
import operator
import os
from pathlib import Path
import re
import zipfile

import drjit as dr
import mitsuba as mi
import numpy as np
from scipy.spatial.transform import Rotation

PROFILES = Path(__file__).with_name('renderer_profiles')
DEFAULT_LDRAW = '/mnt/dockyard/lego-robot-data/data/catalog/source'


def _linear(rgb):
    a=np.asarray(rgb); return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)


class _Library:
    def __init__(self,z,root):
        self.z=z; self.names={n.lower().removeprefix('ldraw/'):n for n in z.namelist()}; self.colors={}; self.cache={}
        for line in (root/'ldraw/LDConfig.ldr').read_text().splitlines():
            c=re.search(r'!COLOUR .*?CODE\s+(\d+)\s+VALUE\s+#([A-Fa-f0-9]{6})',line)
            if c:self.colors[int(c[1])]=int(c[2],16)

    def faces(self,name):
        name=name.replace('\\','/').lower(); key=next(k for k in ('parts/'+name,'p/'+name,name) if k in self.names)
        if key in self.cache:return self.cache[key]
        verts=[]; cols=[]; cw=False; inv=False
        for line in self.z.read(self.names[key]).decode('utf-8-sig',errors='replace').splitlines():
            f=line.split()
            if not f:continue
            if f[0]=='0':
                if '!TEXMAP' in f:raise ValueError('texture mapping not supported: '+key)
                if f[1:2]==['BFC']:
                    if 'CW' in f:cw=True
                    if 'CCW' in f:cw=False
                    if 'INVERTNEXT' in f:inv=True
                continue
            if f[0] not in ('1','3','4'):continue
            color=int(f[1],0)
            if f[0]=='1':
                h=np.array(f[2:14],float); m=h[3:].reshape(3,3); v,c=self.faces(' '.join(f[14:])); v=v@m.T+h[:3]
                if bool(np.linalg.det(m)<0)^inv:v=v[:,[0,2,1]]
                inv=False; verts.append(v);cols.append(np.where(c==16,color,c));continue
            v=np.array(f[2:],float).reshape(-1,3);tri=v[[[0,1,2]]] if len(v)==3 else v[[[0,1,2],[0,2,3]]];verts.append(tri[:,[0,2,1]] if cw else tri);cols.append(np.full(len(tri),color))
        result=(np.concatenate(verts),np.concatenate(cols)) if verts else (np.empty((0,3,3)),np.empty(0,int)); self.cache[key]=result;return result

    def part(self,name,frame):
        v,c=self.faces(name+'.dat'); v=(v@np.asarray(frame['ldraw_to_body']).T)*frame['metres_per_ldu']; good=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>1e-14; v=v[good];c=c[good]; rgb=np.empty((len(c),3)); hue=(int(hashlib.md5(name.encode()).hexdigest()[:6],16)%360)/360
        for code in np.unique(c):
            if code==16:rgb[c==code]=colorsys.hsv_to_rgb(hue,.45,.85)
            else:
                val=int(code)&0xffffff if code>=0x2000000 else self.colors[int(code)];rgb[c==code]=np.array([val>>16,(val>>8)&255,val&255])/255
        return v,_linear(rgb)


def _transform(rot,pos):
    m=np.eye(4);m[:3,:3]=rot;m[:3,3]=pos;return mi.ScalarTransform4f(m)


def _mesh(name,v,color,p):
    v=v.reshape(-1,3); prop=mi.Properties(); prop['bsdf']=mi.load_dict({'type':'roughplastic','alpha':p['plastic_roughness'],'int_ior':p['plastic_ior'],'diffuse_reflectance':{'type':'rgb','value':np.asarray(color).reshape(-1,3)[0].tolist()}})
    m=mi.Mesh(name,len(v),len(v)//3,prop,has_vertex_normals=False); pars=mi.traverse(m);pars['vertex_positions']=np.asarray(v,np.float32).ravel();pars['faces']=np.arange(len(v),dtype='uint32');pars.update(); m.add_attribute('vertex_color',3,np.asarray(np.broadcast_to(color,v.shape),np.float32).ravel());return m


def _sensor(fov,w,h):
    return {'type':'perspective','fov_axis':'y','fov':fov,'near_clip':.001,'far_clip':4,'sampler':{'type':'independent'},'film':{'type':'hdrfilm','width':w,'height':h,'rfilter':{'type':'tent'}}}


class RecordedPhotoRenderer:
    """Wrist camera scene for one ``so101.trajectory_data.Trajectory``."""

    def __init__(self, trajectory, *, variant='llvm_ad_rgb'):
        if variant not in ('metal_ad_rgb', 'llvm_ad_rgb'):
            raise ValueError(f'Unsupported explicit renderer variant: {variant}')
        p=self._profile=json.loads((PROFILES/'pile_pathtrace_v1.json').read_text()); mi.set_variant(variant)
        if mi.variant() != variant: raise RuntimeError('Renderer variant mismatch')
        if variant == 'llvm_ad_rgb': dr.set_thread_count(p['threads'])
        T=mi.ScalarTransform4f
        RecordedPhotoRenderer.bind_trajectory(self, trajectory)
        scene={'type':'scene','integrator':{'type':'path','max_depth':p['max_depth'],'rr_depth':5},'env':{'type':'constant','radiance':p['environment_radiance']},'key':{'type':'rectangle','to_world':T.look_at(origin=p['key_origin'],target=[.22,0,-.003],up=[0,1,0])@T.scale([p['key_half_size']]*2+[1]),'emitter':{'type':'area','radiance':p['key_radiance']}}}
        # The source film at 1024 spp needs 122,880,000 paths. Bound transient
        # wavefront storage on unified memory; keep all 1024 samples in one film.
        if variant == 'metal_ad_rgb': scene['integrator']['samples_per_pass'] = 256
        root=Path(os.environ.get('SO101_LDRAW_SOURCE',DEFAULT_LDRAW)); groups={}
        with zipfile.ZipFile(root/'complete.zip') as archive:
            lib=_Library(archive,root)
            for i,x in enumerate(self.parts):
                nm=x['part_id']; key='cad_group_'+nm
                from so101.dense_planar_print import SUPPORTED,printed_group
                if nm not in groups and nm in SUPPORTED:
                    groups[nm]=printed_group(lib,nm,x['frame'],p,_mesh)
                if nm not in groups:
                    v,c=lib.part(nm,x['frame']); palette,which=np.unique(c,axis=0,return_inverse=True); groups[nm]={'type':'shapegroup',**{f'cad{k}':_mesh(f'cad{k}',v[which==k],rgb0,p) for k,rgb0 in enumerate(palette)}}
                scene[key]=groups[nm];scene[f'b{i}']={'type':'instance','group':{'type':'ref','id':key}}
        with np.load(PROFILES/'dense_arm_visual_v1.npz',allow_pickle=False) as rig:
            meta=self._rig=json.loads(rig['meta'].item())
            for g in meta['geoms']:
                i=g['id']; kind=g['kind']; rgb=_linear(np.array(g['color'],np.float32));bs={'type':'roughplastic','alpha':p['plastic_roughness'],'diffuse_reflectance':{'type':'rgb','value':rgb.tolist()}}
                if kind=='mesh':obj=_mesh('robot',rig[f'v{i}'][rig[f'f{i}']],rgb,p)
                elif kind=='plane':obj=mi.load_dict({'type':'rectangle','to_world':T.scale([2,2,1]),'bsdf':{**bs,'alpha':p['table_roughness'],'diffuse_reflectance':{'type':'rgb','value':p['table_linear_rgb']}}})
                elif kind=='box':obj=mi.load_dict({'type':'cube','to_world':T.scale(g['size']),'bsdf':bs})
                elif kind=='cylinder':
                    rad,hl=g['size'][:2];obj=mi.load_dict({'type':'cylinder','p0':[0,0,-hl],'p1':[0,0,hl],'radius':rad,'bsdf':bs})
                else:raise ValueError(kind)
                key=f'robot_group_{i}';scene[key]={'type':'shapegroup','object':obj};scene[f'r{i}']={'type':'instance','group':{'type':'ref','id':key}}
        for i,rb in enumerate(self.static_boxes):
            rot=Rotation.from_quat(np.roll(rb[2] if len(rb)>2 else [1,0,0,0],-1)).as_matrix();scene[f'rim{i}']={'type':'cube','to_world':_transform(rot,rb[0])@T.scale(rb[1]),'bsdf':{'type':'roughplastic','alpha':.16,'diffuse_reflectance':{'type':'rgb','value':[.25,.23,.2]}}}
        scene['sensor']=_sensor(meta['wrist_fovy'],320,240); self._sc=mi.load_dict(scene,optimize=False); self._pars=mi.traverse(self._sc)
        self._frame(0)

    def bind_trajectory(self, trajectory):
        """Use another recording of the same parts and walls without rebuilding the scene."""
        bodies, links = trajectory['body_poses_xyz_wxyz'], trajectory['arm_poses_xyz_wxyz']
        if hasattr(self, '_bodies') and (bodies.shape[1:] != self._bodies.shape[1:] or links.shape[1:] != self._links.shape[1:]):
            raise ValueError('pose topology mismatch')
        self._bodies, self._links = bodies, links
        self.num_observations = len(links)
        self.parts, self.static_boxes = trajectory.parts, trajectory.static_boxes
        self.target_index, self.target_part = trajectory.command['target_index'], trajectory.target_part
        self._index = None  # Force every transform dirty, even for the same frame number.

    def _frame(self,i):
        if i==self._index:return
        if not (0<=i<self.num_observations):raise IndexError(i)
        poses=self._links[i];rots=Rotation.from_quat(np.roll(poses[:,3:],-1,axis=1)).as_matrix()
        def attached(g):
            j=g['link']; pos=np.asarray(g['pos']); rot=np.asarray(g['rot'])
            return (pos,rot) if j<0 else (poses[j,:3]+rots[j]@pos,rots[j]@rot)
        for j,body in enumerate(self._bodies[i]):self._pars[f'b{j}.to_world']=_transform(Rotation.from_quat(np.roll(body[3:],-1)).as_matrix(),body[:3])
        for g in self._rig['geoms']:
            pos,rot=attached(g);self._pars[f'r{g["id"]}.to_world']=_transform(rot,pos)
        org,rot=attached(self._rig['camera']);self._pars['sensor.to_world']=mi.ScalarTransform4f.look_at(origin=org,target=org-rot[:,2],up=rot[:,1]);self._pars.update(); self._index=i

    def _render(self,sensor,seed):
        p=self._profile; pix=mi.render(self._sc,sensor=sensor,spp=p['samples'],seed=seed); return np.array(mi.Bitmap(pix*p['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB,mi.Struct.Type.UInt8,srgb_gamma=True),copy=True)

    def render_wrist(self,source_observation_index:int)->np.ndarray:
        i=operator.index(source_observation_index);self._frame(i);return self._render(0,self._profile['seed']+i)
