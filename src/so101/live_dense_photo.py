"""Persistent renderer for recorded Rust episodes. No dynamics, raster I/O or image cache on disk.

One instance per serial consumer; a Mitsuba scene is mutable and not thread-safe.
SO101_LDRAW_SOURCE may override the directory containing complete.zip and ldraw/LDConfig.ldr.
"""
from __future__ import annotations

import colorsys
from copy import deepcopy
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
from so101.dense_oriented_command import projected_disk_mask, update_photo_command

PROFILES = Path(__file__).with_name('renderer_profiles')
DEFAULT_LDRAW = '/mnt/dockyard/lego-robot-data/lego-canonical/pieces/source'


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


def _roughplastic(spec, pool, *, inline=False):
    """Share immutable materials only within this scene, by the entire plugin spec.

    Keep missing/explicit defaults distinct. No rounding, palette reduction,
    material-ID reuse across scenes, or change to the triangles carrying a print.
    """
    if pool is None:
        return spec if inline else mi.load_dict(spec)
    if spec['type'] != 'roughplastic':
        raise ValueError('unsupported shared material')
    key = json.dumps(spec, sort_keys=True, separators=(',', ':'), allow_nan=False)
    if key not in pool:
        pool[key] = mi.load_dict(spec)
    return pool[key]


def _mesh(name,v,color,p,materials=None):
    v=v.reshape(-1,3); prop=mi.Properties(); prop['bsdf']=_roughplastic({'type':'roughplastic','alpha':p['plastic_roughness'],'int_ior':p['plastic_ior'],'diffuse_reflectance':{'type':'rgb','value':np.asarray(color).reshape(-1,3)[0].tolist()}},materials)
    m=mi.Mesh(name,len(v),len(v)//3,prop,has_vertex_normals=False); pars=mi.traverse(m);pars['vertex_positions']=np.asarray(v,np.float32).ravel();pars['faces']=np.arange(len(v),dtype='uint32');pars.update(); m.add_attribute('vertex_color',3,np.asarray(np.broadcast_to(color,v.shape),np.float32).ravel());return m


def _sensor(fov,w,h):
    return {'type':'perspective','fov_axis':'y','fov':fov,'near_clip':.001,'far_clip':4,'sampler':{'type':'independent'},'film':{'type':'hdrfilm','width':w,'height':h,'rfilter':{'type':'tent'}}}


class RecordedPhotoRenderer:
    @classmethod
    def open(cls, episode_dir: str | Path, *, variant='llvm_ad_rgb') -> RecordedPhotoRenderer:
        return cls(Path(episode_dir), variant=variant)

    def __init__(self,episode_dir, *, variant='llvm_ad_rgb'):
        if variant not in ('metal_ad_rgb', 'llvm_ad_rgb'):
            raise ValueError(f'Unsupported explicit renderer variant: {variant}')
        row=Path(episode_dir); p=self._profile=json.loads((PROFILES/'pile_pathtrace_v1.json').read_text()); mi.set_variant(variant)
        if mi.variant() != variant: raise RuntimeError('Renderer variant mismatch')
        if variant == 'llvm_ad_rgb': dr.set_thread_count(p['threads'])
        T=mi.ScalarTransform4f
        with np.load(row/'episode.npz',allow_pickle=False) as a:
            self._bodies=a['bodies']; self._links=a['links']; texts=list(map(json.loads,json.loads(a['texts'].item()))); rim=json.loads(a['rim'].item()); target=int(a['target'])
        self.num_observations=len(self._links)
        scene={'type':'scene','integrator':{'type':'path','max_depth':p['max_depth'],'rr_depth':5},'env':{'type':'constant','radiance':p['environment_radiance']},'key':{'type':'rectangle','to_world':T.look_at(origin=p['key_origin'],target=[.22,0,-.003],up=[0,1,0])@T.scale([p['key_half_size']]*2+[1]),'emitter':{'type':'area','radiance':p['key_radiance']}}}
        # The source film at 1024 spp needs 122,880,000 paths. Bound transient
        # wavefront storage on unified memory; keep all 1024 samples in one film.
        if variant == 'metal_ad_rgb': scene['integrator']['samples_per_pass'] = 256
        root=Path(os.environ.get('SO101_LDRAW_SOURCE',DEFAULT_LDRAW)); groups={}
        materials = {} if getattr(self, 'scene_local_materials', False) else None
        with zipfile.ZipFile(root/'complete.zip') as archive:
            lib=_Library(archive,root)
            for i,x in enumerate(texts):
                nm=x['part_id']; key='cad_group_'+nm
                from so101.dense_planar_print import SUPPORTED,printed_group
                if nm not in groups and nm in SUPPORTED:
                    # Share only the solid palette materials; the textured print
                    # remains uniquely bound to its original bitmap/UV mesh.
                    from functools import partial
                    solid_mesh = _mesh if materials is None else partial(_mesh,materials=materials)
                    groups[nm]=printed_group(lib,nm,x['frame'],p,solid_mesh)
                if nm not in groups:
                    v,c=lib.part(nm,x['frame']); palette,which=np.unique(c,axis=0,return_inverse=True); groups[nm]={'type':'shapegroup',**{f'cad{k}':_mesh(f'cad{k}',v[which==k],rgb0,p,materials) for k,rgb0 in enumerate(palette)}}
                scene[key]=groups[nm];scene[f'b{i}']={'type':'instance','group':{'type':'ref','id':key}}
        with np.load(PROFILES/'dense_arm_visual_v1.npz',allow_pickle=False) as rig:
            meta=self._rig=json.loads(rig['meta'].item())
            for g in meta['geoms']:
                i=g['id']; kind=g['kind']; rgb=_linear(np.array(g['color'],np.float32));bs={'type':'roughplastic','alpha':p['plastic_roughness'],'diffuse_reflectance':{'type':'rgb','value':rgb.tolist()}}
                if kind=='mesh':obj=_mesh('robot',rig[f'v{i}'][rig[f'f{i}']],rgb,p,materials)
                elif kind=='plane':obj=mi.load_dict({'type':'rectangle','to_world':T.scale([2,2,1]),'bsdf':_roughplastic({**bs,'alpha':p['table_roughness'],'diffuse_reflectance':{'type':'rgb','value':p['table_linear_rgb']}},materials,inline=True)})
                elif kind=='box':obj=mi.load_dict({'type':'cube','to_world':T.scale(g['size']),'bsdf':_roughplastic(bs,materials,inline=True)})
                elif kind=='cylinder':
                    rad,hl=g['size'][:2];obj=mi.load_dict({'type':'cylinder','p0':[0,0,-hl],'p1':[0,0,hl],'radius':rad,'bsdf':_roughplastic(bs,materials,inline=True)})
                else:raise ValueError(kind)
                key=f'robot_group_{i}';scene[key]={'type':'shapegroup','object':obj};scene[f'r{i}']={'type':'instance','group':{'type':'ref','id':key}}
        for i,rb in enumerate(rim):
            rot=Rotation.from_quat(np.roll(rb[2] if len(rb)>2 else [1,0,0,0],-1)).as_matrix();scene[f'rim{i}']={'type':'cube','to_world':_transform(rot,rb[0])@T.scale(rb[1]),'bsdf':_roughplastic({'type':'roughplastic','alpha':.16,'diffuse_reflectance':{'type':'rgb','value':[.25,.23,.2]}},materials,inline=True)}
        scene['sensor']=_sensor(meta['wrist_fovy'],320,240); self._sc=mi.load_dict(scene,optimize=False); self._pars=mi.traverse(self._sc);self._index=None;self._source=None
        self._frame(0)
        if getattr(self, 'wrist_only', False):
            # The entity policy has no external camera. Do not construct even a
            # diagnostic external sensor or load external-image command bindings.
            self.target_index = target
            self.target_part = texts[target]['part_id']
            return
        geometry_only=getattr(self,'validation_geometry_only',False)
        ref=json.loads((row/('frozen_command_source.json' if geometry_only else 'reference_receipt.json')).read_text()); x,y,z,d,az,el=map(float,ref['source_camera_parameters'].split(','));az,el=np.deg2rad([az,el]); forward=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)]);center=np.array([x,y,z]); self._sensor=mi.load_dict({**_sensor(meta['source_fovy'],400,300),'to_world':T.look_at(origin=center-d*forward,target=center,up=[0,0,1])})
        if geometry_only:
            from so101.dense_oriented_command import command_box,command_context
            assert ref['source_tick']==0 and target==ref['target_index'] and texts[target]['part_id']==ref['target_part']; phrase=ref['command']; yy,xx=np.mgrid[:300,:400]; rays,_=self._sensor.sample_ray(0,.5,mi.Point2f((xx.ravel()+.5)/400,(yy.ravel()+.5)/300),mi.Point2f(.5)); si=self._sc.ray_intersect(rays); byname={s.id():s for s in self._sc.shapes()}; mask=np.asarray(si.instance==byname[f'b{target}']).reshape(300,400)
            if not mask.any():raise ValueError('named target invisible in source')
            entities=[{'entity_id':'selected-object','role':'object','box_cxcywhr':command_box(mask)}]; dest=None
            if phrase in ('place','push'):
                xy=ref['goal_xy']; xy=np.asarray(list(map(float,xy.split(','))) if isinstance(xy,str) else xy); assert xy.shape==(2,) and np.isfinite(xy).all(); o=np.asarray(rays.o).reshape(3,-1).T; direction=np.asarray(rays.d).reshape(3,-1).T
                with np.errstate(divide='ignore',invalid='ignore'):
                    t=(-.003-o[:,2])/direction[:,2]; dist=np.square(o[:,:2]+t[:,None]*direction[:,:2]-xy).sum(axis=1); dist=np.where((t>0)&np.isfinite(dist),dist,np.inf)
                loc=int(dist.argmin()); dy,dx=divmod(loc,400); table=np.asarray(si.instance==byname[f'r{meta["table"]}']).reshape(300,400)
                if dist[loc]>.0015**2 or not table[dy,dx]:raise ValueError('destination center occluded')
                goal=projected_disk_mask(rays.o,rays.d,xy,-.003,.010 if phrase=='place' else .008,300,400); assert goal[dy,dx]; dest=[dx,dy]; entities.append({'entity_id':'declared-destination-region','role':'destination','box_cxcywhr':command_box(goal)})
            self._command={'command_id':row.name,'scene_id':row.name+'-initial','source_camera':'fixed_external','source_timestamp':0.,'phrase':phrase,'entities':entities}; command_context(self._command); self._grounding={'binding':'fresh_geometry_only_no_original_click_asserted','visible_target_pixels':int(mask.sum()),'goal_xy':dest,'goal_center_visible':dest is not None,'same_source_camera':ref['source_camera_parameters'],'target_index':target,'target_part':texts[target]['part_id'],'source_tick':0}; return
        orig=json.loads((row/'public/source_binding.json').read_text());cmd=json.loads((row/'public/public_command.json').read_text())
        if orig['source_tick']!=0 or orig['rgb_sha256']!=ref['source_rgb_sha256'] or orig['dimensions_wh']!=[400,300]:raise ValueError('unmatched source camera receipt')
        yy,xx=np.mgrid[:300,:400];rays,_=self._sensor.sample_ray(0,.5,mi.Point2f((xx.ravel()+.5)/400,(yy.ravel()+.5)/300),mi.Point2f(.5)); si=self._sc.ray_intersect(rays); byname={s.id():s for s in self._sc.shapes()};yv,xv=np.where(np.asarray(si.instance==byname[f'b{target}']).reshape(300,400));dest=orig.get('destination_click_xy')
        if not len(xv):raise ValueError('named target invisible in source')
        if dest is not None:
            dx,dy=np.rint(dest).astype(int); table=np.asarray(si.instance==byname[f'r{meta["table"]}']).reshape(300,400)
            if not (0<=dx<400 and 0<=dy<300 and table[dy,dx]):raise ValueError('destination center occluded')
        click=orig['target_click_xy']; dist=(xv-click[0])**2+(yv-click[1])**2;k=int(np.argmin(dist))
        if dist[k]>16:raise ValueError('recorded source click diverges from target')
        goal_mask=None
        if dest is not None:
            freeze=json.loads((row/'frozen_command_source.json').read_text()); xy=freeze['goal_xy']; xy=list(map(float,xy.split(','))) if isinstance(xy,str) else xy
            goal_mask=projected_disk_mask(rays.o,rays.d,xy,-.003,.010 if cmd['phrase']=='place' else .008,300,400)
            if not goal_mask[dy,dx]:raise ValueError('goal disk not aligned with frozen source')
        mask=np.zeros((300,400),bool);mask[yv,xv]=True;update_photo_command(cmd,mask,goal_mask)
        self._command=cmd; self._grounding={'visible_target_pixels':int(len(xv)),'click_xy':[int(xv[k]),int(yv[k])],'goal_xy':dest,'goal_center_visible':dest is not None,'same_source_camera':ref['source_camera_parameters'],'target_index':target,'target_part':texts[target]['part_id'],'source_tick':0}

    @property
    def command(self)->dict:return deepcopy(self._command)

    @property
    def grounding(self)->dict:return deepcopy(self._grounding)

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

    def render_source(self)->np.ndarray:
        if self._source is None:
            self._frame(0); self._source=self._render(self._sensor,self._profile['seed']);self._source.flags.writeable=False
        return self._source.copy()

    def render_wrist(self,source_observation_index:int)->np.ndarray:
        i=operator.index(source_observation_index);self._frame(i);return self._render(0,self._profile['seed']+i)
