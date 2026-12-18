"""Appearance-only Mitsuba renderer for recorded dense Rust scenes. Never steps dynamics."""
import argparse
import colorsys
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import zipfile

import cv2
import drjit as dr
import mitsuba as mi
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/mnt/dockyard/lego-robot-data')
LDRAW = DATA/'lego-canonical/pieces/source'
PROFILE = ROOT/'src/so101/renderer_profiles/pile_pathtrace_v1.json'
FIXTURE = ROOT/'rust/legophys/fasttests/fixtures/stack_place_3003_press.json'

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def linear(rgb):
    a=np.asarray(rgb); return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

class Library:
    def __init__(self):
        self.z=zipfile.ZipFile(LDRAW/'complete.zip'); self.names={n.lower().removeprefix('ldraw/'):n for n in self.z.namelist()}; self.colors={}; self.hashes={}
        for line in (LDRAW/'ldraw/LDConfig.ldr').read_text().splitlines():
            c=re.search(r'!COLOUR .*?CODE\s+(\d+)\s+VALUE\s+#([A-Fa-f0-9]{6})',line)
            if c:self.colors[int(c[1])]=int(c[2],16)
    @lru_cache(None)
    def faces(self,name):
        name=name.replace('\\','/').lower(); key=next(k for k in ('parts/'+name,'p/'+name,name) if k in self.names); raw=self.z.read(self.names[key]); self.hashes[key]=hashlib.sha256(raw).hexdigest(); verts=[]; cols=[]; cw=False;inv=False
        for line in raw.decode('utf-8-sig',errors='replace').splitlines():
            f=line.split();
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
                h=np.array(f[2:14],float); m=h[3:].reshape(3,3); v,c=self.faces(' '.join(f[14:])); v=v@m.T+h[:3];
                if bool(np.linalg.det(m)<0)^inv:v=v[:,[0,2,1]]
                inv=False; verts.append(v);cols.append(np.where(c==16,color,c));continue
            v=np.array(f[2:],float).reshape(-1,3);tri=v[[[0,1,2]]] if len(v)==3 else v[[[0,1,2],[0,2,3]]];verts.append(tri[:,[0,2,1]] if cw else tri);cols.append(np.full(len(tri),color))
        if not verts:return np.empty((0,3,3)),np.empty(0,int)
        return np.concatenate(verts),np.concatenate(cols)
    def part(self,name,frame):
        v,c=self.faces(name+'.dat'); v=(v@np.asarray(frame['ldraw_to_body']).T)*frame['metres_per_ldu']; good=np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>1e-14; v=v[good];c=c[good]; rgb=np.empty((len(c),3)); hue=(int(hashlib.md5(name.encode()).hexdigest()[:6],16)%360)/360
        for code in np.unique(c):
            if code==16:rgb[c==code]=colorsys.hsv_to_rgb(hue,.45,.85)
            else:
                val=int(code)&0xffffff if code>=0x2000000 else self.colors[int(code)];rgb[c==code]=np.array([val>>16,(val>>8)&255,val&255])/255
        return v,np.repeat(linear(rgb),3,axis=0)

def transform(rot,pos):
    m=np.eye(4);m[:3,:3]=rot;m[:3,3]=pos;return mi.ScalarTransform4f(m)

def mesh(name,v,color,prof):
    v=v.reshape(-1,3); idx=np.arange(len(v),dtype='uint32'); prop=mi.Properties(); bs={'type':'roughplastic','alpha':prof['plastic_roughness'],'int_ior':prof['plastic_ior'],'diffuse_reflectance':{'type':'rgb','value':np.asarray(color).reshape(-1,3)[0].tolist()}}; prop['bsdf']=mi.load_dict(bs); m=mi.Mesh(name,len(v),len(v)//3,prop,has_vertex_normals=False); pars=mi.traverse(m);pars['vertex_positions']=np.asarray(v,np.float32).ravel();pars['faces']=idx;pars.update(); m.add_attribute('vertex_color',3,np.asarray(np.broadcast_to(color,v.shape),np.float32).ravel());return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('episode',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--indices',required=True,type=Path);ap.add_argument('--audit-only',action='store_true');args=ap.parse_args(); row=args.episode;out=args.output;out.mkdir(parents=True,exist_ok=True); a=np.load(row/'episode.npz',allow_pickle=False); q=a['q']; b=a['bodies']; links=a['links']; texts=list(map(json.loads,json.loads(a['texts'].item()))); prof=json.loads(PROFILE.read_text()); mi.set_variant('llvm_ad_rgb'); dr.set_thread_count(prof['threads']); T=mi.ScalarTransform4f; lib=Library(); scene={'type':'scene','integrator':{'type':'path','max_depth':prof['max_depth'],'rr_depth':5},'env':{'type':'constant','radiance':prof['environment_radiance']},'key':{'type':'rectangle','to_world':T.look_at(origin=prof['key_origin'],target=[.22,0,-.003],up=[0,1,0])@T.scale([prof['key_half_size']]*2+[1]),'emitter':{'type':'area','radiance':prof['key_radiance']}}}; groups={}; model=mj.MjModel.from_xml_string(json.loads(FIXTURE.read_text())['compiled']['xml']);data=mj.MjData(model); camid=model.camera('wrist_cam').id
    for i,x in enumerate(texts):
        nm=x['part_id']; group=groups.get(nm)
        if group is None:
            v,c=lib.part(nm,x['frame']); palette,which=np.unique(c[::3],axis=0,return_inverse=True); group={'type':'shapegroup',**{f'cad{k}':mesh(f'cad{k}',v[which==k],rgb0,prof) for k,rgb0 in enumerate(palette)}};groups[nm]=group
        key='cad_group_'+nm;scene[key]=group;scene[f'b{i}']={'type':'instance','group':{'type':'ref','id':key}}
    joints=[model.joint(s).qposadr[0] for s in ('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')]; robot=[]
    for i in range(model.ngeom):
        body=model.body(model.geom_bodyid[i]).name
        if body in ('goal_left','goal_right','obstacle_box') or model.geom_group[i] not in (0,1,2) or model.geom_rgba[i,3]==0:continue
        kind=model.geom_type[i]; mid=int(model.geom_matid[i]); rgb=model.mat_rgba[mid,:3] if mid>=0 else model.geom_rgba[i,:3];bs={'type':'roughplastic','alpha':prof['plastic_roughness'],'diffuse_reflectance':{'type':'rgb','value':linear(rgb).tolist()}}
        if kind==mj.mjtGeom.mjGEOM_MESH:
            m=model.geom_dataid[i]; v=model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m]+model.mesh_vertnum[m]]; faces=model.mesh_face[model.mesh_faceadr[m]:model.mesh_faceadr[m]+model.mesh_facenum[m]]; obj=mesh('robot',v[faces],linear(rgb),prof)
        elif kind==mj.mjtGeom.mjGEOM_PLANE:obj=mi.load_dict({'type':'rectangle','to_world':T.scale([2,2,1]),'bsdf':{**bs,'alpha':prof['table_roughness'],'diffuse_reflectance':{'type':'rgb','value':prof['table_linear_rgb']}}})
        elif kind==mj.mjtGeom.mjGEOM_BOX:obj=mi.load_dict({'type':'cube','to_world':T.scale(model.geom_size[i]),'bsdf':bs})
        elif kind==mj.mjtGeom.mjGEOM_CYLINDER:
            rad,hl=model.geom_size[i,:2];obj=mi.load_dict({'type':'cylinder','p0':[0,0,-hl],'p1':[0,0,hl],'radius':float(rad),'bsdf':bs})
        else: raise ValueError(f'Unsupported robot geometry {i}: {kind}')
        group={'type':'shapegroup','object':obj};key=f'robot_group_{i}';scene[key]=group;scene[f'r{i}']={'type':'instance','group':{'type':'ref','id':key}};robot.append(i)
    for i,rb in enumerate(json.loads(a['rim'].item())):
        rot=Rotation.from_quat(np.roll(rb[2] if len(rb)>2 else [1,0,0,0],-1)).as_matrix();scene[f'rim{i}']={'type':'cube','to_world':transform(rot,rb[0])@T.scale(rb[1]),'bsdf':{'type':'roughplastic','alpha':.16,'diffuse_reflectance':{'type':'rgb','value':[.25,.23,.2]}}}
    scene['sensor']={'type':'perspective','fov_axis':'y','fov':float(model.cam_fovy[camid]),'near_clip':.001,'far_clip':4,'sampler':{'type':'independent'},'film':{'type':'hdrfilm','width':320,'height':240,'rfilter':{'type':'tent'}}}; sc=mi.load_dict(scene,optimize=False); pars=mi.traverse(sc); ln=['shoulder','upper_arm','lower_arm','wrist','gripper','moving_jaw_so101_v1']; max_fk=0.;indices=np.load(args.indices); print('CADs',len(groups),'bodies',len(texts),'frames',len(indices),'spp',prof['samples'],flush=True)
    def frame(i):
        nonlocal max_fk
        data.qpos[joints]=q[i];mj.mj_kinematics(model,data);mj.mj_camlight(model,data);err=max(np.linalg.norm(data.xpos[model.body(n).id]-links[i,j,:3]) for j,n in enumerate(ln));max_fk=max(max_fk,float(err));assert err<1e-7
        for j,body in enumerate(b[i]):pars[f'b{j}.to_world']=transform(Rotation.from_quat(np.roll(body[3:],-1)).as_matrix(),body[:3])
        for j in robot:pars[f'r{j}.to_world']=transform(data.geom_xmat[j].reshape(3,3),data.geom_xpos[j]);
        rot=data.cam_xmat[camid].reshape(3,3);org=data.cam_xpos[camid]; pars['sensor.to_world']=T.look_at(origin=org,target=org-rot[:,2],up=rot[:,1]);pars.update()
    def image(s,name,seed):
        pix=mi.render(sc,sensor=s,spp=prof['samples'],seed=seed); arr=np.asarray(mi.Bitmap(pix*prof['exposure_gain']).convert(mi.Bitmap.PixelFormat.RGB,mi.Struct.Type.UInt8,srgb_gamma=True)); assert np.ptp(arr)>20; tmp=out/(name+'.tmp.png'); assert cv2.imwrite(str(tmp),cv2.cvtColor(arr,cv2.COLOR_RGB2BGR));tmp.replace(out/(name+'.png'))
    frame(0); ref=json.loads((row/'reference_receipt.json').read_text()); x,y,z,d,az,el=map(float,ref['source_camera_parameters'].split(',')); az,el=np.deg2rad([az,el]);forward=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)]); target=np.array([x,y,z]);org=target-d*forward; sensor=mi.load_dict({'type':'perspective','fov_axis':'y','fov':float(model.vis.global_.fovy),'to_world':T.look_at(origin=org,target=target,up=[0,0,1]),'near_clip':.001,'far_clip':4,'film':{'type':'hdrfilm','width':400,'height':300,'rfilter':{'type':'tent'}}});
    yy,xx=np.mgrid[:300,:400]; uv=mi.Point2f((xx.ravel()+.5)/400,(yy.ravel()+.5)/300); rays,_=sensor.sample_ray(0,.5,uv,mi.Point2f(.5)); si=sc.ray_intersect(rays); byname={s.id():s for s in sc.shapes()}; ti=int(a['target']); mask=np.asarray(si.instance==byname[f'b{ti}']).reshape(300,400); table=np.asarray(si.instance==byname[f'r{model.geom("table").id}']).reshape(300,400); yv,xv=np.where(mask); assert len(xv)>0, 'target invisible in photoreal source'; orig=json.loads((row/'public/source_binding.json').read_text()); cmd=json.loads((row/'public/public_command.json').read_text()); dest=orig.get('destination_click_xy'); di=None if dest is None else np.rint(dest).astype(int); assert di is None or (0<=di[0]<400 and 0<=di[1]<300 and table[di[1],di[0]]), 'goal occluded in photoreal source'; click0=orig['target_click_xy']; dist=(xv-click0[0])**2+(yv-click0[1])**2; ix=int(np.argmin(dist)); assert dist[ix]<=16,'target camera mismatch'; cmd['entities'][0]['box_cxcywhr']=[float((xv.max()+xv.min()+1)/800),float((yv.max()+yv.min()+1)/600),float((xv.max()-xv.min()+1)/400),float((yv.max()-yv.min()+1)/300),0.];
    def record(name, value, immutable=True):
        path = out / name
        if immutable and path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f'checkpoint mismatch: {path}')
            return
        tmp = out / (name + '.tmp'); tmp.write_text(json.dumps(value)); tmp.replace(path)

    def check_png(path, height, width):
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.shape != (height,width,3) or arr.dtype != np.uint8 or np.ptp(arr) <= 20:
            raise ValueError(f'bad image: {path}')
        return sha(path)

    assert indices.dtype.kind in 'iu' and indices.ndim == 1 and len(indices) and np.all(np.diff(indices.astype(np.int64)) > 0) and indices[0]>=0 and indices[-1]<len(q)
    rec_hash=sha(row/'episode.npz'); timing=args.indices.with_name('timing.json')
    if timing.exists():
        plan=json.loads(timing.read_text()); assert plan['source_sha256']==rec_hash and plan['source_frames']==len(q)
        assert np.array_equal(indices,np.concatenate([np.arange(lo,hi+1) for lo,hi in plan['segments']]))
    assert sha(row/'public_source.png')==ref['source_rgb_sha256']==orig['rgb_sha256']
    setup={'recording_sha256':rec_hash,'ldraw_dependencies':lib.hashes,'fixture_sha256':sha(FIXTURE),'profile_sha256':sha(PROFILE),'mitsuba':mi.__version__,'spp':prof['samples'],'wrist_size':[320,240],'source_size':[400,300],'material_note':'LDraw print colors; inherited body colors use original deterministic scene palette','renderer':'path tracing, no physics steps'}
    if any(out.glob('wrist_*.png')) and not all((out/f).is_file() for f in ('setup.json','source.png','grounding.json','command.json')):raise ValueError('incomplete checkpoint metadata')
    record('setup.json',setup)
    if cmd['phrase'].lower() == 'view':
        if dest is not None or len(cmd['entities']) != 1:raise ValueError('VIEW must be unary')
        end=int(indices[-1]); assert end == len(q)-1 and str(a['phase'][end]).lower()=='view'
        frame(end)
        ys,xs=np.mgrid[:240,:320]; uv_end=mi.Point2f((xs.ravel()+.5)/320,(ys.ravel()+.5)/240)
        end_rays,_=sc.sensors()[0].sample_ray(0,.5,uv_end,mi.Point2f(.5)); end_hits=sc.ray_intersect(end_rays)
        my,mx=np.where(np.asarray(end_hits.instance==byname[f'b{ti}']).reshape(240,320))
        assert len(mx), 'final wrist target is not visible on actual CAD'
        box=np.array([mx.min(),my.min(),mx.max()+1,my.max()+1],float)
        original= json.loads((row/'episode.wrist_region.json').read_text())[-1]
        sz=cv2.imread(str(row/'episode.final_wrist.png')).shape; sx,sy=320/sz[1],240/sz[0]
        rb=(np.array(original['bbox_xyxy'])+[0,0,1,1])*[sx,sy,sx,sy]
        overlap=float(np.prod(np.maximum(0,np.minimum(box[2:],rb[2:])-np.maximum(box[:2],rb[:2])))); iou=overlap/(np.prod(box[2:]-box[:2])+np.prod(rb[2:]-rb[:2])-overlap)
        ratio=len(mx)/(sx*sy*original['pixels']); assert iou>.65 and .5<ratio<2 and abs(original['t']-a['t'][end])<1e-8, 'final wrist camera/visibility mismatch'
        record('final_wrist_visibility.json',{'target_index':ti,'part_id':texts[ti]['part_id'],'index':end,'time_s':float(a['t'][end]),'visible_pixels':len(mx),'bbox_xyxy_exclusive':box.astype(int).tolist(),'resolution_wh':[320,240],'reference_bbox_iou':float(iou),'reference_area_ratio':ratio,'source_target_pixels':int(len(xv))})
        frame(0)
    record('source_evidence.json',{p.name:sha(p) for p in (row/'manifest.json',row/'episode.verify.json',row/'reference_receipt.json',row/'public/source_binding.json',row/'public/public_command.json')})
    if not (out/'source.png').exists():
        if args.audit_only:raise ValueError('missing frozen source')
        image(sensor,'source',prof['seed'])
    record('command.json',cmd); record('grounding.json',{'visible_target_pixels':int(len(xv)),'click_xy':[int(xv[ix]),int(yv[ix])],'goal_xy':dest,'goal_center_visible':di is not None,'source_sha256':check_png(out/'source.png',300,400),'same_source_camera':ref['source_camera_parameters']})
    record('inputs.json',{'indices_sha256':sha(args.indices),'timing_sha256':sha(timing) if timing.exists() else None,'original_source_sha256':orig['rgb_sha256'],'ldconfig_sha256':sha(LDRAW/'ldraw/LDConfig.ldr'),'recording_sha256':rec_hash,'setup_sha256':sha(out/'setup.json'),'drjit':dr.__version__,'mujoco':mj.__version__})
    cached={p.name:check_png(p,240,320) for p in out.glob('wrist_*.png') if not p.name.endswith('.tmp.png')}
    expected={f'wrist_{i:04d}.png' for i in indices}; assert cached.keys()<=expected
    ledger=out/'wrist_sha256.json'
    if ledger.exists():
        assert json.loads(ledger.read_text()).items()<=cached.items(), 'wrist checkpoint mismatch'
    record(ledger.name,cached,False)
    if args.audit_only:return
    for n,i in enumerate(indices):
        name=f'wrist_{i:04d}'; frame(int(i))
        if name+'.png' not in cached:
            image(0,name,prof['seed']+int(i)); cached[name+'.png']=check_png(out/(name+'.png'),240,320); record(ledger.name,cached,False)
            print('saved',n+1,'of',len(indices),'observation',i,flush=True)
    assert cached.keys()==expected
    record('complete.json',{'frames':len(indices),'max_link_position_error_m':max_fk,'wrist_hashes_sha256':sha(ledger)}); print('complete',flush=True)
if __name__=='__main__':main()
