"""Tilt-aware edge-pinch PLACE suffix for s1750/87: use native SO-101 FK to solve
object origin + plate normal (5 DOF). A physics snapshot after the exactly replayed
lift accelerates iteration. The published trajectory still contains every control
from the original untouched pile and must pass fresh from-start verification.
"""
import os,sys,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

src,out=map(Path,sys.argv[1:3]); orig=np.load(src); result=json.loads(str(orig['result'])); orig_env=result['env']; os.environ.update({k:v for k,v in orig_env.items() if v is not None}); os.environ.update(GRASP_ONLY='0',TARGET=str(int(orig['target'])),GOAL='0.355,0.190'); import pile_pick as p
from pp_record import SmoothServo,CLOSE
w,robot,pile,texts,rim=p.build(); target=int(orig['target']); goalxy=np.array([.355,.19]); snapshot=src.with_suffix('.postlift.snapshot'); stop=np.flatnonzero(orig['tick_phase']=='lift')[-1]+1; f=int(np.argmin(abs(orig['t']-w.dt*stop))); start_q=orig['q'][f]; bp=orig['bodies'][f,target]; pts=p.shape_points(texts[target]); rp=p.quat_rot(bp[3:]); upaxis=int(abs(rp[2]).argmax()); localup=np.eye(3)[upaxis]*np.sign(rp[2,upaxis]); bounds=np.asarray(w.arm_limits())[:5];

def site(q):
    z=np.asarray(robot.site_pose(w,'grasp',list(map(float,np.r_[q[:5],CLOSE])))); return z[:3],p.quat_rot(z[3:])

def relative(q,body):
    s,R=site(q); return R.T@(body[:3]-s), R.T@p.quat_rot(body[3:]);

def solve(seed,xyz,n,rel):
    b,L=rel
    def err(q):
        s,R=site(q); norm=R@L@localup
        return np.r_[s+R@b-xyz, .09*(norm-n)]
    h=least_squares(err,np.clip(seed[:5],bounds[:,0]+1e-8,bounds[:,1]-1e-8),bounds=(bounds[:,0],bounds[:,1]),ftol=1e-12,gtol=1e-12,xtol=1e-12,max_nfev=100)
    if np.linalg.norm(h.fun[:3])>.0015 or np.linalg.norm(h.fun[3:])>.004: raise ValueError(f'not reachable {xyz} {n} err={h.fun}')
    return np.r_[h.x,CLOSE]

rel=relative(start_q,bp); lifted_z=float(bp[2]); zflat=-.003 - (pts@localup).min(); angle=math.radians(30.); Rz=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1]]); n0=rp@localup; nrot=Rz@n0; seed=np.array(start_q); seed[0]+=angle
# First move beyond the pile by panning. Then level progressively, ending over the declared goal.
xpan=(Rz@(bp[:3]-[.0388,0,0]))+np.array([.0388,0,0]); hi=np.r_[goalxy,lifted_z]; up=np.array([0.,0.,1.]); pan=solve(start_q,xpan,nrot,rel); seed=pan; path=[]
for a in np.linspace(.05,1,20):
    n=nrot*(1-a)+up*a; n/=np.linalg.norm(n); qq=solve(seed,xpan*(1-a)+hi*a,n,rel); path.append(qq); seed=qq
for z in [lifted_z,.04,.025,zflat+.008]: print('goal feasibility',z,solve(seed,np.r_[goalxy,z],up,rel),flush=True)
if os.environ.get('PLAN_ONLY')=='1':sys.exit()
w=type(w).restore(snapshot.read_bytes()); assert np.array_equal(w.poses(),orig['bodies'][f]); assert np.array_equal(w.joints(),start_q)
phase='transport'; rows=[]; phases=[]; touches=[]; acc=set(); nxt=(f+1)/30

def sample():
    global nxt
    phases.append(phase)
    for c in w.current_arm_contacts():acc.add((int(c[0]),int(c[1])))
    if w.time>=nxt-1e-9:
        rows.append((w.time,w.joints(),w.arm_poses(),w.poses(),phase));touches.append(sorted(acc));acc.clear();nxt+=1/30

sec=lambda x:round(x/w.dt); servo=SmoothServo(w,q0=orig['cmd'][stop-1],on_tick=sample); servo.move(pan,sec(3));servo.path(path,sec(2));servo.hold(sec(.2));
phase='place'; actual=np.array(w.poses()[target]);rel=relative(np.array(w.joints()),actual); q=servo.cmd.copy();qs=[]
for a in np.linspace(.025,1,40):
    xyz=actual[:3]*(1-a)+np.r_[goalxy,zflat+.007]*a; q=solve(q,xyz,up,rel);qs.append(q)
servo.path(qs,sec(2.0));servo.hold(sec(.3));phase='release';op=np.array(w.arm_limits())[5,1];servo.move(np.r_[q[:5],op],sec(.7));servo.hold(sec(.3));
# Withdraw in-plane, away from the pinched edge. Do not lift the lower finger through the plate.
ss,R=site(servo.cmd); body=np.array(w.poses()[target]); heading=ss-body[:3]; heading[2]=0; heading/=np.linalg.norm(heading); seed=servo.cmd.copy(); qs=[]
for d in np.linspace(.001,.043,28):
    pos=ss+heading*d; qq,ep,er,ok=robot.ik(w,'grasp',pos.tolist(),0.,seed=seed.tolist(),desired_rot=R.tolist());
    if not ok:break
    seed=np.r_[qq[:5],op];qs.append(seed)
if qs:servo.path(qs,sec(.9))
phase='retract';servo.move(np.r_[orig['q'][0,:5],op],sec(2.5));phase='rest';servo.hold(sec(1)); assert rows
ar={k:np.concatenate([orig[k][:f+1],np.asarray([row[ix] for row in rows])]) for ix,k in enumerate(['t','q','links','bodies','phase'])}; ar.update(cmd=np.r_[orig['cmd'][:stop],np.array(servo.cmd_log)],tick_phase=np.r_[orig['tick_phase'][:stop],np.array(phases)],touch=json.dumps(json.loads(str(orig['touch']))[:f+1]+touches)); assert len(ar['cmd'])==len(ar['tick_phase']); final=np.asarray(w.poses());err=float(np.linalg.norm(final[target,:2]-goalxy)*1e3);endtilt=math.degrees(math.acos(np.clip((p.quat_rot(final[target,3:])@localup)[2],-1,1))); dx=np.linalg.norm(final[:,:3]-ar['bodies'][15,:,:3],axis=1)*1e3;dx[target]=0;contacts=w.current_arm_contacts(); result.pop('grasp_hold',None); result.pop('grasp_pass',None); result.update(command='place',goal_xy_m=goalxy.tolist(),final_xy_error_mm=err,final_up_face_tilt_deg=endtilt,final_speed_m_s=float(np.linalg.norm(w.velocities()[target][:3])),terminal_contact=contacts,placed=bool(err<=8 and endtilt<5 and not any(int(c[1])==target+1 for c in contacts)),sim_s=w.time,release_start='7 mm clearance intention; horizontal backoff',source_prefix_ticks=int(stop),neighbours=dict(n_final_gt_1mm=int((dx>1).sum()),final_disp_mm_max=float(dx.max())),env=dict(orig_env,GRASP_ONLY='0',GOAL=','.join(map(str,goalxy))))
for k in ('place_checks_skipped','final_tilt_deg','final_body_z_tilt_deg','final_z_above_rest_mm','corridor_max_part_z_mm','held_brick_bottom_z_mm_at_lift','goal_clearance_mm','wall_s','arm_depth_max_mm','cmd_peak_jerk_rad_s3'):result.pop(k,None)
np.savez(out,**ar,goal=np.r_[goalxy,zflat,final[target,3:]],result=json.dumps(result),**{k:orig[k] for k in ('version','texts','rim','target')});print('placed',result['placed'],err,endtilt,flush=True)
