"""Finite export of existing s1750 demos only. No planner, trainer, collection or admission.
Use init/state/visual/finish stages; all original paths are read-only. Source refs and
wrist segmentation use the hash-pinned C renderer, never review annotations.
"""
import hashlib,json,math,os,runpy,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
HERE=Path(__file__).parent.resolve(); ROOT=Path(os.environ['O']); REF=Path(os.environ.get('S1750_EXPORTER_REF','/tmp/s1750-c-ref/rust/legophys/grasp/pile_pick')); RENDER=REF/'pp_render.py'; BASE=HERE.parents[3]/'src/so101/control_model/command.py'; stage,key=sys.argv[1:3]; rows={'view':('view39hold','view'),'grasp':('grasp87','grasp'),'place':('place84vertical','place'),'push':('clean-push-followup/p78/push','push')}; stem,cmd=rows[key];src=ROOT/(stem+'.npz'); row=ROOT/'input-examples-v1'/key; pub=row/'public';priv=row/'private';sup=row/'supervision'; sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
assert sha(RENDER)=='9916f24c7068ec55a9d7afbf117c2867da969ed78094f902e8326ceb917156b3' and sha(REF/'shard_c_inputs.py')=='c264407bd6563d893393c85b960c445881bcade5aa98a35abd84ade258fec811'; start=time.monotonic(); v=json.loads(src.with_suffix('.verify.json').read_text()); assert sha(src)==v['sha256'] and v['bit_exact_all']; d=np.load(src,allow_pickle=False);r=json.loads(str(d['result']));t=d['t'];q_obs=d['q'];nom=d['cmd'];dt=r['dt'];N=len(nom);ticks=np.rint(t/dt).astype(np.int64);assert ticks[0]==0 and ticks[-1]<=N and np.max(abs(ticks*dt-t))<1e-8 and np.all(np.diff(ticks)>0)
# Remove all leftover planning, annotation and renderer options before touching the world.
for k,val in r['env'].items():
    if val is None:os.environ.pop(k,None)
    else:os.environ[k]=val
os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file'],LP_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless');
for k in ('TINT','FRAMES','FOLLOW','WRIST','WRIST_REGION_JSON','TARGET_MASK_RAW','PUBLIC_CAMERA_JSON','XY_GOAL_RADIUS_MM','ARCS'):os.environ.pop(k,None)
if stage=='init':
    row.mkdir(parents=True,exist_ok=False)
    for sub in (pub,priv,sup):sub.mkdir()
    shutil.copyfile(src,priv/'episode.npz');assert sha(priv/'episode.npz')==v['sha256'];
    flags=dict(system_ok=v['energy_whole']['system_ok'],static_ok=v['energy_whole']['static_ok'],part_pair_ok=v['energy_whole']['part_part_ok'],flagged_100ms_gt_1uJ=v['flagged_100ms_gt_1uJ'],phase_excess_uJ=v['phase_excess_uJ'],max_neighbor_speed_m_s=v['max_neighbor_speed_m_s'],projection_sum_uJ=v['energy_whole']['W_proj_total_uJ'],worst_static_work_uJ=v['energy_whole']['worst_static_work_uJ']); reason=[]
    for k in ('system_ok','static_ok','part_pair_ok'):
        if not flags[k]: reason.append(k+'=false')
    if flags['flagged_100ms_gt_1uJ']:reason.append('flagged_100ms')
    if any(x>1 for x in flags['phase_excess_uJ'].values()):reason.append('positive_phase_gt_1uJ')
    if v['energy_whole']['W_proj_max_uJ']>0:reason.append('positive_projection')
    if flags['max_neighbor_speed_m_s'][0]>.3:reason.append('other_speed_gt_0.3')
    goal=r['env']['GOAL'];orig_goal=np.fromstring(goal,sep=',')
    if cmd in ('push','place'): assert np.array_equal(d['goal'][:2],orig_goal)
    save(priv/'manifest.json',dict(command=cmd,target_index=int(d['target']),target_part=r['part'],goal_xy=goal,source=str(src),source_sha256=v['sha256'],energy_receipt=str(src.with_suffix('.verify.json')),energy_receipt_sha256=sha(src.with_suffix('.verify.json')),review_only=bool(reason),flags=flags,reasons=reason,split_group='list26:seed_01750',split=None,training=False,admission=False));print('staged',src,row,flush=True)
elif stage=='state':
    import legophys,pile_pick as p
    assert sha(legophys._native.__file__)==v['native_sha256'] and sha(p.ROBOT)==v['robot_sha256'] and legophys.CONFIG==v['config'];w,*_=p.build();assert w.dt==dt==.002; q=np.empty((N+1,6));dq=np.empty_like(q); applied=np.empty((N,6));frames=0;B=d['bodies'];L=d['links'];assert not (pub/'native_causal.npz').exists()
    for i in range(N+1):
        q[i]=w.joints();dq[i]=w.joint_velocities()
        if frames<len(ticks) and i==ticks[frames]:
            assert np.array_equal(q[i],q_obs[frames]) and np.array_equal(w.poses(),B[frames]) and np.array_equal(w.arm_poses(),L[frames]);frames+=1
        if i<N:
            applied[i]=p.ff(w,nom[i]);w.control(applied[i].tolist());w.step(1)
        if i%1000==0:print('state tick',i,'/',N,flush=True)
    assert frames==len(ticks) and np.isfinite(dq).all() and np.isfinite(applied).all();previous=np.vstack([np.zeros((1,6)),applied]);mask=np.arange(N+1)>0;np.savez_compressed(pub/'native_causal.npz',joint_q_rad=q,joint_qdot_rad_s=dq,previous_applied_joint_setpoints_rad=previous,has_previous_applied=mask,previous_control_index=np.arange(N+1)-1,obs_to_tick=ticks,dt_s=dt);np.savez_compressed(priv/'applied_exact.npz',applied_joint_setpoints_rad=applied);save(priv/'state_receipt.json',dict(exact_frames=frames,exact_all_recorded_state=True,native_ticks=N,terminal_tick=N,engine=legophys.CONFIG,native_so_sha256=sha(legophys._native.__file__),wall_s=time.monotonic()-start));print('state ready',frames,'frames',time.monotonic()-start,flush=True)
elif stage=='visual':
    assert not (pub/'inputs.npz').exists();subprocess.run([sys.executable,str(REF/'shard_c_inputs.py'),str(priv)],check=True);shutil.move(priv/'inputs.npz',pub/'inputs.npz');shutil.move(priv/'supervision.npz',sup/'supervision.npz');shutil.move(priv/'wrist.mp4',row/'wrist.mp4');
    # First camera is C's common fixed reference. Fallback views, if necessary, use only
    # the initial frame; never select a camera, click or goal using future observations.
    candidates=['0.245,0,0.015,0.49,240,-53','0.245,0,0.025,0.50,45,-40','0.245,0,0.025,0.50,115,-55','0.26,0,0.025,0.53,185,-65'];W,H=400,300;T=int(d['target']);go=np.fromstring(r['env']['GOAL'],sep=',');assert cmd not in ('push','place') or np.array_equal(go,d['goal'][:2]);options=[]; best=None
    def rect(cx,cy,dx,dy):return [float(cx),float(cy),float(max(dx,dy)),float(min(dx,dy)),0. if dx>=dy else -math.pi/2]
    for ci,cam in enumerate(candidates):
        with tempfile.TemporaryDirectory() as td0:
            td=Path(td0);env=dict(os.environ,FRAMES='0:1',WRIST='0',NO_BOX='1',FOLLOW='0',PUBLIC_CAMERA_JSON=str(td/'cam.json'),TARGET_MASK_RAW=str(td/'mask'));subprocess.run([sys.executable,str(RENDER),str(src),str(td),'--size','400x300','--cam',cam],env=env,check=True)
            pixels=(td/'frames.rgb').read_bytes();mask=np.unpackbits(np.fromfile(td/'mask',np.uint8)).reshape(H,W).astype(bool);yy,xx=np.nonzero(mask);cal=json.loads((td/'cam.json').read_text());dest=None;ok=True
            def proj(xy):
                delta=np.r_[xy,-.003]-cal['pos'];fw=np.array(cal['forward']);up=np.array(cal['up']);right=np.cross(fw,up);dep=delta@fw;foc=H*cal['frustum_near']/(cal['frustum_top']-cal['frustum_bottom']);return np.array([W*.5+foc*(delta@right)/dep,H*.5-foc*(delta@up)/dep]),dep
            if cmd in ('push','place'):
                dest,dep=proj(go);ok=bool(dep>0 and 0<=dest[0]<W and 0<=dest[1]<H)
            options.append(dict(camera=cam,target_visible_pixels=len(xx),destination_in_frame=ok));
            if not len(xx) or not ok:continue
            v0,u0=np.unravel_index(distance_transform_edt(mask).argmax(),mask.shape);bbox=rect((xx.min()+xx.max()+1)/(2*W),(yy.min()+yy.max()+1)/(2*H),(xx.max()-xx.min()+1)/W,(yy.max()-yy.min()+1)/H);ent=[dict(entity_id='selected-object',role='object',box_cxcywhr=bbox)]
            if dest is not None:
                rad=.008 if cmd=='push' else .010;theta=np.linspace(0,2*math.pi,73)[:-1];pts=np.array([proj(go+rad*np.array([math.cos(a),math.sin(a)]))[0] for a in theta]);sx,sy=np.ptp(pts,axis=0);ent.append(dict(entity_id='declared-destination-region',role='destination',box_cxcywhr=rect(dest[0]/W,dest[1]/H,sx/W,sy/H)))
            if best is None or len(xx)>best[0]:best=(len(xx),cam,pixels,mask.copy(),[int(u0),int(v0)],None if dest is None else dest.tolist(),ent,cal)
            if len(xx)>=100:break
    if best is None:raise ValueError('No initial reference binds the target and required destination')
    count,cam,pix,mask,click,dest,ent,cal=best;Image.frombytes('RGB',(W,H),pix).save(pub/'public_source.png');assert np.asarray(Image.open(pub/'public_source.png')).tobytes()==pix and mask[click[1],click[0]]; np.savez_compressed(sup/'source_mask.npz',target_mask_packbits=np.packbits(mask.ravel()),mask_hw=[H,W]);packet=dict(command_id='cmd-'+key,scene_id='local-source-'+key,source_camera='external',source_timestamp=0.,phrase=cmd,entities=ent);bc=runpy.run_path(str(BASE))['BaseCommand'];bc.from_dict(packet);save(pub/'public_command.json',packet);save(pub/'source_binding.json',dict(command_schema='BaseCommand',camera='external',source_tick=0,source_time_s=0.,rgb_file='public_source.png',rgb_sha256=sha(pub/'public_source.png'),dimensions_wh=[W,H],pixel_convention='top-left origin; integer xy indexes a pixel',target_click_xy=click,destination_click_xy=dest));save(priv/'visual_receipt.json',dict(visible_target_pixels=count,selected_camera=cam,camera_choices=options,calibration=cal,renderer_sha256=sha(RENDER),C_reference='497a11d10f25dc34f8e3c54035f6eeb904734939',wall_s=time.monotonic()-start,actor_tint=False));print('visual ready',count,time.monotonic()-start,flush=True)
else:raise ValueError(stage)
