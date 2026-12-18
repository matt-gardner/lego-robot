"""One predeclared closed-jaw stroke on an outer lateral patch. IK and both jaw collision
hulls locate the actual leading toe; full arm sweep screened against neighboring geometry.
Usage: ... TARGET=78 PILE_DIR_DEG=210 LOCAL_OFF_MM=18 RAD_M=.225 GOAL_SHIFT_MM=14 STROKE_MM=25 python s1750_clean_push.py OUTDIR --run
"""
import itertools,json,math,os,sys,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import pick_plan as plan, pile_pick as p
from push_try import load

out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True); T=int(os.environ['TARGET']);cc=-.17453
ang=math.radians(float(os.environ.get('PILE_DIR_DEG','210')));u=np.array([math.cos(ang),math.sin(ang)]);b=np.array([-u[1],u[0]]); offb=float(os.environ.get('LOCAL_OFF_MM','18'))*.001;dst=float(os.environ.get('GOAL_SHIFT_MM','14'))*.001;stroke=float(os.environ.get('STROKE_MM','25'))*.001
pj,P,texts=load(os.environ['PILE']); v=p.world_points(P,[plan.dense_points(tx) for tx in texts]);cent=(v[T].min(0)+v[T].max(0))[:2]/2; proj=(v[T][:,:2]-cent)@u;lat=(v[T][:,:2]-cent)@b;sel=abs(lat-offb)<.0045;rear=proj[sel].min();patch=sel & (proj<=rear+.004); hit=cent+offb*b+rear*u; low=v[T][patch,2].min();hi=v[T][patch,2].max();cen=np.vstack(v)[:,:2].mean(0); rel=hit-cen
baseyaw=math.pi-math.atan2(rel[1],rel[0])+math.radians(float(os.environ.get('SIDE_DEG','0')));yd=math.degrees(baseyaw);yaw=math.radians(yd);rot=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]);baseoff=np.array([float(os.environ.get('RAD_M','.225')),0])-rot@hit;poseenv=dict(PILE_YAW_DEG=repr(yd),OFFX=repr(float(baseoff[0])),OFFY=repr(float(baseoff[1]))); os.environ.update(poseenv);p.YAW[0]=yaw;p.OFFSET[:]=[*baseoff,0];w,rob,_,_,_=p.build();ori=np.asarray(w.poses()); local=[plan.dense_points(t) for t in texts];world=p.world_points(ori,local);verts=p.world_points(ori,[p.shape_points(tx) for tx in texts]); c=(verts[T].min(0)+verts[T].max(0))*.5;goal=c[:2]+(rot@u)*dst;wp=rot@hit+baseoff;dirw=rot@u; heading=math.atan2(dirw[1],dirw[0]);q0=np.asarray(w.joints());doc=json.loads(p.ROBOT.read_text());volumes=plan.ArmVolumes(doc)
J=[]
for li in (4,5):
    gvs=[]
    for g in doc['description']['links'][li]:
        if g['kind']=='mesh':pts=np.asarray(g['vertices'])
        elif g['kind']=='box':pts=np.array(list(itertools.product([-1,1],repeat=3)))*g['size']
        else:continue
        gvs.append(pts@p.quat_rot(g['pose']['quat']).T+g['pose']['xyz'])
    J.append(np.vstack(gvs))

def corners(qq):
    links=np.asarray(w.arm_fk(qq.tolist()));return np.vstack([v@p.quat_rot(links[j,3:]).T+links[j,:3] for j,v in zip((4,5),J)])

def ik(pos,h,seed):
    q,err,_,ok=rob.ik(w,'grasp',pos.tolist(),float(h),seed=seed.tolist());return np.r_[q[:5],cc] if ok else None

others=np.vstack([g[::2] for i,g in enumerate(world) if i!=T]);owners=np.concatenate([np.full(len(g[::2]),i) for i,g in enumerate(world) if i!=T]);region=abs(others[:,0]-wp[0])<.16;others=others[region];owners=owners[region];tree=cKDTree(others); trials=[];plans=[]
for hidx,h in enumerate([heading+math.pi/2,heading-math.pi/2,heading,heading+math.pi]):
    # Calibrate leading toe location in the target face-height band relative to native grasp site.
    loc=np.r_[wp,max(low+.009,.012)];q=ik(loc,h,q0)
    if q is None:continue
    for _ in range(3):
        toe=corners(q);site=np.asarray(rob.site_pose(w,'grasp',q.tolist()))[:3]; zmin=toe[:,2].min();band=toe[toe[:,2]<zmin+max(.0015,min(.004,hi-low))];lead=(band[:,:2]@dirw).max();front=band[band[:,:2]@dirw>lead-.0015];center=front[:,:2].mean(0); loc=np.r_[wp-(center-site[:2]),site[2]+max(p.TABLE_Z+.00065,low+.0006)-zmin];q=ik(loc,h,q)
        if q is None:break
    if q is None:continue
    st=loc-np.r_[dirw*.007,0];en=loc+np.r_[dirw*stroke,0];above=st+[0,0,.07];qa=ik(above,h,q0);qd=ik(st,h,q);qe=ik(en+[0,0,.07],h,q)
    if any(x is None for x in (qa,qd,qe)):continue
    path=[];seed=qd
    for a in np.linspace(.025,1,40):
        seed=ik(st*(1-a)+en*a,h,seed)
        if seed is None:break
        path.append(seed)
    if len(path)!=40:continue
    # Subsample neighbor surfaces, test containment using all measured collision leaves; still a preflight only.
    ids=set();ns=0
    tests=[*np.linspace(np.r_[q0[:5],cc],qa,11),*np.linspace(qa,qd,13),*path[::4],*np.linspace(path[-1],qe,9)]
    for qq in tests:
        links=np.asarray(w.arm_fk(qq.tolist())); # prune by link-sphere proximity before the exact point-in-hull test
        near=np.unique(np.concatenate([tree.query_ball_point(pos[:3],.09) for pos in links[2:]]).astype(int));
        if len(near):
            mask,_=volumes.hits(links,others[near]);ns+=int(mask.sum());ids.update(owners[near][mask].tolist())
    trials.append(dict(hidx=hidx,h=float(h),other_body_sample_hits=sorted(ids),n_sample_hits=ns));plans.append((len(ids),ns,hidx,dict(hd=float(h),qa=qa[:5].tolist(),qd=qd[:5].tolist(),qe=qe[:5].tolist(),qs=[qq.tolist() for qq in path],d=dirw.tolist(),L=dst,start=st.tolist(),end=en.tolist())))
if not plans:raise RuntimeError('No IK-feasible local sweep')
_,_,hidx,selected=min(plans,key=lambda x:x[:3]);rec=dict(target=T,part=pj['plan'][T]['part_id'],placement=poseenv,goal_xy_m=goal.tolist(),pile_push_dir_deg=math.degrees(ang),local_off_mm=offb*1000,contact_xy_pile_m=hit.tolist(),patch_z_range_m=[float(low),float(hi)],center_shift_mm=dst*1000,stroke_mm=stroke*1000,all_preflight=trials,selected_hidx=hidx,stroke=selected);file=out/'plan.json';file.write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items() if k!='stroke'},flush=True)
if '--run' in sys.argv:
    env=dict(os.environ,CMD='push',TARGET=str(T),GOAL=','.join(repr(float(x)) for x in goal),PUSH_CORRECT='0',PUSH_LOCAL_PLAN=str(file));sys.exit(subprocess.run([sys.executable,'-u',str(p.HERE/'dense_run.py'),str(out/'push.npz')],env=env).returncode)
