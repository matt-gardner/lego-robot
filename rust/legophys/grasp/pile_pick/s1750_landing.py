"""One s1750/87 pilot: canonical face-up landing chosen from the held terminal pose.
Preflight chooses a supported edge touchdown using native FK and actual link/table clearances.
The goal is the final origin after rotating the plate level about its table edge; not its position when the jaws open.
"""
import itertools,json,math,os,sys,hashlib,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as RR
root=Path(os.environ['O']); src=root/'grasp87.npz';out=Path(os.environ.get('S1750_PILOT_DIR',str(root/'grasp-first-87-pilot')));out.mkdir(exist_ok=True);assert not (out/'outcome.json').exists(), 'preserve completed pilot; use a new directory';d=np.load(src);r=json.loads(str(d['result']));T=int(d['target']);assert T==87 and r['grasp_pass'];os.environ.update({k:v for k,v in r['env'].items() if v is not None});os.environ.update(TARGET=str(T),GRASP_ONLY='0',GOAL='0,0');import pile_pick as p
from pp_record import SmoothServo,CLOSE
w,robot,pile,texts,_=p.build(); nq=np.asarray(w.arm_limits());doc=json.loads(p.ROBOT.read_text());geo=[]
for j,gs in enumerate(doc['description']['links']):
    vs=[]
    for g in gs:
        k=g['kind'];sz=g.get('size',[0,0,0]);
        if k=='mesh':v=np.asarray(g['vertices'])
        elif k=='box':v=np.asarray(list(itertools.product([-1,1],repeat=3)))*sz
        elif k in ('sphere','capsule'):
            h=sz[0];v=np.array(list(itertools.product([-1,1],repeat=3)))*[h,h,h+(sz[1] if k=='capsule' else 0)]
        else:continue
        vs.extend(v@p.quat_rot(g['pose']['quat']).T+g['pose']['xyz'])
    geo.append(np.asarray(vs))
pts=p.shape_points(texts[T]);lo,hi=pts.min(0),pts.max(0);assert np.allclose(lo,[-.064,-.032,-.0032]) and np.allclose(hi,[.064,.032,0]);P=d['bodies'][-1];q0=d['q'][-1];bp=P[T];Q0=p.quat_rot(bp[3:]);assert Q0[2,2]>.7;tab=p.TABLE_Z;others=np.vstack([p.shape_points(tx)@p.quat_rot(po[3:]).T+po[:3] for j,(tx,po) in enumerate(zip(texts,P)) if j!=T]);tree=cKDTree(others[:,:2]);panbase=np.array([.0388,0,0]);ph='transport'

def fk(q):return np.array(w.arm_fk(list(map(float,q))))
def attach(q,B):
    F=fk(q)[4];R=p.quat_rot(F[3:]);return R.T@(B[:3]-F[:3]),R.T@p.quat_rot(B[3:])
def predicted(q,rel):
    F=fk(q)[4];R=p.quat_rot(F[3:]);return F[:3]+R@rel[0],R@rel[1]
def solve(seed,xyz,zrow,rel):
    def err(x):
        a,U=predicted(np.r_[x,CLOSE],rel);return np.r_[a-xyz,.08*(U[2]-zrow)]
    h=least_squares(err,np.clip(seed[:5],nq[:5,0]+1e-8,nq[:5,1]-1e-8),bounds=(nq[:5,0],nq[:5,1]),max_nfev=70,ftol=1e-11,xtol=1e-11,gtol=1e-11);return None if np.linalg.norm(h.fun[:3])>.0006 or np.linalg.norm(h.fun[3:])>.0015 else np.r_[h.x,CLOSE]
def armclear(q):
    F=fk(q);return min(float((v@p.quat_rot(F[j,3:]).T+F[j,:3])[:,2].min()-tab) for j,v in enumerate(geo) if j>=2 and len(v))
def rotate_level(U):
    n=U[:,2];v=np.cross(n,[0,0,1.]);a=np.arctan2(np.linalg.norm(v),n[2]);return RR.from_rotvec(v/max(1e-12,np.linalg.norm(v))*a).as_matrix()@U
def away(q,B):
    F=fk(q)[4];u=F[:2]-B[:2];return u/np.linalg.norm(u)
rel0=attach(q0,bp);plans=[];fr=out/'selected.json';
if sys.argv[1]=='plan':
    assert not fr.exists();
    for ang in [32,40,48,-32,-40,-48]:
        qq=q0.copy();qq[0]-=np.deg2rad(ang);pan,U=predicted(qq,rel0);dist=tree.query(pan[:2])[0];
        if dist<.09:continue
        for axis,sgn,th in itertools.product([0,1],[-1,1],[25,32,40,48]):
            v=np.zeros(3);v[2]=np.cos(np.deg2rad(th));v[axis]=sgn*np.sin(np.deg2rad(th)); lowedge=np.zeros(3);lowedge[axis]=lo[axis] if sgn>0 else hi[axis];lowedge[2]=lo[2]; zflat=tab-v@lowedge;desired=np.r_[pan[:2],zflat+.0001];q=solve(qq,desired,v,rel0)
            if q is None:continue
            actual,R=predicted(q,rel0);tip=actual+R@lowedge;level=rotate_level(R);final=tip-level@lowedge;cl=armclear(q);oc=armclear(np.r_[q[:5],.15]); edgevec=(R@lowedge)[:2];ux=away(q,actual); far=float(-edgevec@ux); # distal edge must touch far from wrist
            clr=tree.query(final[:2])[0]-np.linalg.norm([.064,.032]);
            if min(cl,oc)<.003 or clr<.008 or far<.019:continue
            pre=solve(qq,np.r_[desired[:2],pan[2]],v,rel0)
            if pre is None:continue
            score=abs(ang)+.25*th-40*min(cl,.025)-10*clr
            plans.append(dict(score=float(score),pan_deg=ang,axis=axis,sign=sgn,tilt_deg=th,pandestination=pan.tolist(),center_touch=desired.tolist(),touchdown_row=v.tolist(),lowedge_local=lowedge.tolist(),pan_q=qq.tolist(),pre_q=pre.tolist(),touch_q=q.tolist(),goal_xyz_m=final.tolist(),clear_to_table_mm=cl*1000,open_clear_mm=oc*1000,clear_to_neighbors_mm=clr*1000,far_mm=far*1000,flat_rotation=level.tolist(),resting_down_face='local -Z',resting_up_face='local +Z',orientation_rule='local +Z within 5 deg of world +Z; yaw unconstrained',xy_threshold_mm=8,rest_threshold_m_s=.001))
    if not plans:raise RuntimeError('No acceptable static landing geometry; no physics run')
    result=min(plans,key=lambda a:a['score']);result.update(n_feasible=len(plans),prefix_commands=len(d['cmd']),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest());fr.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=1));sys.exit()

plan=json.loads(fr.read_text()); goal=np.array(plan['goal_xyz_m']); v=np.array(plan['touchdown_row']); edge=np.array(plan['lowedge_local']);snap=root/'grasp87.postlift.snapshot'; stop=np.flatnonzero(d['tick_phase']=='lift')[-1]+1; f=int(np.argmin(abs(d['t']-w.dt*stop)));w=type(w).restore(snap.read_bytes());assert np.array_equal(w.poses(),d['bodies'][f]); cmd=d['cmd']; ot=d['t'];old_q=d['q'];old_b=d['bodies'];old_l=d['links']; k=f+1
for i in range(stop,len(cmd)):
    p.control(w,cmd[i]);w.step(1)
    if k<len(ot) and round(ot[k]/w.dt)==i+1:
        assert np.array_equal(w.poses(),old_b[k]) and np.array_equal(w.joints(),old_q[k]) and np.array_equal(w.arm_poses(),old_l[k]);k+=1
assert k==len(ot) and np.array_equal(w.poses(),P);print('full original 5550-control prefix reproduced',flush=True)
N=len(cmd);rows=[];phases=[];touch=[];acc=set();nxt=len(ot)/30

def sample():
    global nxt
    phases.append(ph)
    for c in w.current_arm_contacts():acc.add((int(c[0]),int(c[1])))
    if w.time>=nxt-1e-9:
        rows.append((w.time,w.joints(),w.arm_poses(),w.poses(),ph));touch.append(sorted(acc));acc.clear();nxt+=1/30
sv=SmoothServo(w,q0=cmd[-1],on_tick=sample);sec=lambda x:round(x/w.dt);qpan=np.array(plan['pan_q']); qpan[-1]=CLOSE;sv.move(qpan,sec(2.5));sv.hold(sec(.2));
def actual():return np.array(w.joints()),np.array(w.poses()[T]);
def pre_touch_rel(q,B):
    rel=attach(q,B);tq=solve(q,np.array(plan['center_touch']),v,rel)
    if tq is None:return rel,np.array(plan['center_touch'])
    tx,R=predicted(tq,rel);final=tx+R@edge-rotate_level(R)@edge
    return rel,np.r_[tx[:2]+goal[:2]-final[:2],tab-v@edge+.0001]
def move_pose(xyz,zrow,s):
    q,B=actual();rel=attach(q,B); q1=solve(q,xyz,zrow,rel)
    if q1 is None:raise ValueError('unreachable measured pose');
    sv.move(q1,sec(s))
q,B=actual();rel,td=pre_touch_rel(q,B);move_pose(np.r_[td[:2],max(B[2],.085)],v,1.4);sv.hold(sec(.25));ph='place';
for gap,duration in [(.020,1.3),(.005,.8),(.0001,.75)]:
    q,B=actual();rel,td=pre_touch_rel(q,B);move_pose(td+[0,0,gap],v,duration);sv.hold(sec(.12))
def status():
    q,B=actual();U=p.quat_rot(B[3:]);wp=pts@U.T+B[:3];return dict(t=w.time,center=B[:3].tolist(),low_gap_mm=float((wp[:,2].min()-tab)*1e3),table_contacts=sum(1 for a,b,g in w.current_contacts() if {a,b}=={0,T+1} and g<1e-5),tilt=float(np.rad2deg(np.arccos(U[2,2]))),arm_clear_mm=armclear(q)*1000)
# Hardware would use a support/contact sensor. Do not silently proceed with an unsupported high drop.
for _ in range(3):
    st=status();print('touch',st,flush=True)
    if st['low_gap_mm']<.35:break
    if st['arm_clear_mm']<1 or st['low_gap_mm']>8:break
    q,B=actual();rel,td=pre_touch_rel(q,B);move_pose(B[:3]-[0,0,min(.004,.0003+.001*st['low_gap_mm'])],v,.4);sv.hold(sec(.1))
st=status();before=st.copy();q,B=actual();rel=attach(q,B); ux=away(q,B); seed=sv.cmd.copy();ph='release';
# Guarded release: open just enough to unload clamp (not maximum opening). Move the
# hooked wrist away *in the plane of the tilted plate* while the remote edge is supported.
op=.14;sv.move(np.r_[seed[:5],op],sec(.32));q1,B1=actual();gr=np.array(w.arm_poses()[4]);R=p.quat_rot(gr[3:]);Robj=p.quat_rot(B[3:]); u3=np.r_[ux,0.];u3-=Robj[:,2]*(Robj[:,2]@u3);u3/=np.linalg.norm(u3);qprev=q1.copy();wp=[]
for away_dist in np.linspace(.001,.055,55):
    tgt=gr[:3]+away_dist*u3
    def fn(x):
        H=fk(np.r_[x,op])[4]; rot=p.quat_rot(H[3:]); return np.r_[H[:3]-tgt,.05*RR.from_matrix(R.T@rot).as_rotvec()]
    h=least_squares(fn,np.clip(qprev[:5],nq[:5,0]+1e-8,nq[:5,1]-1e-8),bounds=(nq[:5,0],nq[:5,1]),max_nfev=40);qprev=np.r_[h.x,op];
    if np.linalg.norm(h.fun[:3])>.0015 or armclear(qprev)<.001:break
    wp.append(qprev)
if wp:sv.path(wp,sec(.95))
sv.hold(sec(.25));ph='retract';sv.move(np.r_[sv.cmd[:5],.75],sec(.4));sv.move(np.r_[old_q[0,:5],.75],sec(2.2));ph='rest';sv.hold(sec(1.5));st=status();q,B=actual();err=float(np.linalg.norm(B[:2]-goal[:2])*1e3);speed=float(np.linalg.norm(w.velocities()[T][:3]));ct=[c for c in w.current_arm_contacts() if c[1]==T+1];atrest=bool(speed<.001 and st['low_gap_mm']<.5 and st['table_contacts']>0);passed=bool(err<=8 and st['tilt']<=5 and atrest and not ct)
A={key:np.concatenate([d[key],np.asarray([row[ix] for row in rows])]) for ix,key in enumerate(['t','q','links','bodies','phase'])};A.update(cmd=np.r_[cmd,np.array(sv.cmd_log)],tick_phase=np.r_[d['tick_phase'],np.array(phases)],touch=json.dumps(json.loads(str(d['touch']))+touch));assert np.array_equal(A['cmd'][:N],cmd);mask=np.arange(len(P))!=T;dx=np.linalg.norm(np.asarray(w.poses())[:,:3]-d['bodies'][15,:,:3],axis=1)*1e3
res=dict(command='place',env=dict(r['env'],GOAL=','.join(map(str,goal[:2])),GRASP_ONLY='0'),pile=r['pile'],robot_file=r['robot_file'],dt=w.dt,legophys_config=r['legophys_config'],target=T,part=r['part'],picked=True,placed=passed,goal_xy_m=list(goal[:2]),intended_orientation=plan['orientation_rule'],actual_pre_release=before,withdraw_path_mm=len(wp),terminal=st,after_withdraw_rest_s=1.5,final_xy_error_mm=err,final_tilt_deg=st['tilt'],final_up_face_tilt_deg=st['tilt'],final_speed_m_s=speed,clear=not ct,at_rest=atrest,release_check=dict(outcome='clear' if not ct else 'contact'),lift_mm=r['lift_mm'],sim_s=w.time,grasp_source_sha256=plan['source_sha256'],prefix_commands=N,neighbours=dict(n_final_gt_1mm=int((dx[mask]>1).sum()),final_disp_mm_max=float(dx[mask].max())))
np.savez(out/'place87.npz',**A,**{k:d[k] for k in ('version','texts','rim','target')},goal=np.r_[goal,RR.from_matrix(plan['flat_rotation']).as_quat()[[3,0,1,2]]],result=json.dumps(res));(out/'outcome.json').write_text(json.dumps(res,indent=2));print('DONE',res['placed'],err,st,flush=True)
