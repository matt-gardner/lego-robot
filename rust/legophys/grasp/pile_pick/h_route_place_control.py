"""One fixed-goal, non-quota continuation of the repaired 1950 prefix. No bulk entry point."""
import json,math,os,shutil,sys,subprocess,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from h_route_same_target_report import sha,SOURCE,PIN
from h_place_endpoint import assess,RULE

BASE=SOURCE.parents[3]/'h-route-repair-validation-v1'; PREFIX=BASE/'Hprep-place-control-1950'; OUT=BASE/'original-goal-place-v1'; HASH='bf123fa4994275bcdee0d789efd681f476485fc49ab464207d379ad947cda696'
def write(name,value):
    with (OUT/name).open('x') as f:json.dump(value,f,indent=2,allow_nan=False)

def main():
    if sys.argv[1:] not in (['--plan-only'],['--one-continuation']):raise SystemExit('Specify --plan-only or --one-continuation')
    plan_only=sys.argv[1:] == ['--plan-only']
    meta=json.loads((PREFIX/'trial.json').read_text()); assert sha(SOURCE)==PIN and sha(PREFIX/'episode.npz')==HASH and not OUT.exists() and shutil.disk_usage(BASE).free>45*2**30
    os.environ.update(meta['env']);import pile_pick as p,pp_record as rr,legophys,jaw_dir,release_check
    assert sha(Path(legophys._native.__file__))==meta['native_sha256'] and sha(p.ROBOT)==meta['robot_sha256'] and sha(p.PILE/'pile.json')==meta['pile_sha256'] and sha(p.PILE/'world.snapshot')==meta['snapshot_sha256']
    z=np.load(PREFIX/'episode.npz',allow_pickle=False);old=json.loads(str(z['result']));q=z['q'];bones=z['bodies'];links=z['links'];times=z['t'];commands=z['cmd'];T=int(z['target']);assert T==34 and old['part']=='3003p13' and old['grasp_pass'];goal=np.array(old['goal_xy_m']);assert np.array_equal(goal,[.1819,-.105]) and old['env']['GOAL']==meta['env']['GOAL']=='0.1819,-0.1050'
    w,robot,pj,texts,rim=p.build();assert w.dt==.002 and pj['plan'][T]['part_id']=='3003p13';loc=[p.shape_points(s) for s in texts];me=p.world_points(bones[-1],loc);held=q[-1];site0=np.asarray(robot.site_pose(w,'grasp',held.tolist()));R0=p.quat_rot(site0[3:]);rel=(me[T]-site0[:3])@R0;bodyrel=(bones[-1,T,:3]-site0[:3])@R0;tree=cKDTree(np.vstack([x[:,:2] for i,x in enumerate(me) if i!=T]));limits=np.asarray(w.arm_limits());qpan=held.copy();qpan[0]+=math.radians(38);qpan[5]=rr.CLOSE;assert limits[0,0]<qpan[0]<limits[0,1]
    sp=np.asarray(robot.site_pose(w,'grasp',qpan.tolist()));rot=p.quat_rot(sp[3:]);foot=rel@rot.T+sp[:3];clear_mm=float(tree.query(foot[:,:2])[0].min()*1000);assert clear_mm>=8;off=max(0.,foot[:,2].min()-p.TABLE_Z-.0005);head=math.radians(old['heading_deg']+38);seed=qpan;path=[]
    for zz in np.linspace(sp[2],sp[2]-off,max(2,int(np.ceil(off/.002))+1))[1:]:
        qs,_,_,ok=robot.ik(w,'grasp',[*sp[:2],zz],head,seed=seed.tolist(),desired_rot=rot.tolist());assert ok,'infeasible descent; no physics';seed=np.r_[qs[:5],rr.CLOSE];path.append(seed)
    sp1=np.asarray(robot.site_pose(w,'grasp',seed.tolist()));pred=(bodyrel@p.quat_rot(sp1[3:]).T+sp1[:3])[:2];assert np.linalg.norm(pred-goal)<=.010 and p.quat_rot(bones[-1,T,3:])[2,2]>=math.cos(math.radians(5));n=len(commands);obs=np.rint(times/w.dt).astype(int);assert n==obs[-1]==5250
    if plan_only:
        print(json.dumps(dict(prefix_ticks=n,goal_xy_m=goal.tolist(),signed_face='+Z',pan_deg=38,predicted_release_xy_m=pred.tolist(),error_mm=float(np.linalg.norm(pred-goal)*1000),physics_ticks=0)));return
    OUT.mkdir(exist_ok=False);write('frozen_task.json',dict(prefix_sha256=HASH,original_recording_sha256=PIN,quota_credit=False,retries=0,target=T,part='3003p13',goal_xy_m=goal.tolist(),signed_face='+Z',pan_deg=38,predicted_release_xy_m=pred.tolist(),clearance_mm=clear_mm,grade_rule=RULE,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    j=0;applied=[];qslog=[w.joints()];vslog=[w.joint_velocities()]
    for k in range(n+1):
        if j<len(obs) and obs[j]==k:
            observed={'bodies':(w.poses(),bones[j]),'links':(w.arm_poses(),links[j]),'q':(w.joints(),q[j])}
            bad={key:float(np.max(np.abs(np.asarray(a)-b))) for key,(a,b) in observed.items() if not np.array_equal(a,b)}
            if bad:
                write('prefix_mismatch.json',dict(tick=k,observation=j,max_abs_errors=bad,new_actions=0));print('PREFIX DIVERGED',k,bad,flush=True);return
            j+=1
        if k<n:
            a=p.ff(w,commands[k]);applied.append(a);w.control(a);w.step(1);qslog.append(w.joints());vslog.append(w.joint_velocities())
    assert j==len(obs);jaw=lambda:sorted({int(a) for a,b,*_ in w.current_arm_contacts() if b==T+1});heldlinks=jaw();other=[(int(a),int(b)) for a,b,*_ in w.current_contacts() if T+1 in (a,b)];write('prefix_exact.json',dict(controls=n,observations=j,all_pose_joint_link_comparisons_exact=True,handoff_links=heldlinks,handoff_other_contact=other,new_actions=0));assert {4,5}<=set(heldlinks) and not other,'no secure handoff';print('PREFIX EXACT',n,j,flush=True)
    state='transport';frames=[];ph=[];ticks=[];touch=[];seen=set();next_sample=len(times)/30;support=[];w.configure_impulse_ledger(True)
    def sample():
        nonlocal next_sample
        ticks.append(state);qslog.append(w.joints());vslog.append(w.joint_velocities());seen.update((int(a),int(b)) for a,b,*_ in w.current_arm_contacts());
        if state=='rest':
            signed={}
            for pair in w.impulse_ledger(body_id=T+1)['last_native_interval']['pairs']:
                for e,o,sgn in [('a','b',-1),('b','a',1)]:
                    if pair[e]['kind']=='pile' and pair[e]['body_id']==T+1:
                        key=pair[o]['kind'];signed[key]=signed.get(key,0.)+sgn*pair['impulse_on_b_world_ns'][2]
            support.append(signed)
        if w.time>=next_sample-1e-9:
            frames.append((w.time,w.poses(),w.arm_poses(),w.joints()));ph.append(state);touch.append(sorted(seen));seen.clear();next_sample+=1/30
    class Servo(rr.SmoothServo):
        def _tick(self):
            a=p.ff(self.w,self.cmd);applied.append(a);self.w.control(a);self.w.step(1);self.cmd_log.append(self.cmd.copy());self.on_tick()
    servo=Servo(w,q0=commands[-1],on_tick=sample);sec=lambda s:int(round(s/w.dt));touched=lambda world:any({int(a),int(b)}=={0,T+1} and gap<=1e-5 for a,b,gap in world.current_contacts());servo.move(qpan,sec(2));servo.hold(sec(.3));state='place';servo.path(path,sec(2),stop=touched);servo.hold(sec(.3))
    jawpts=[];doc=json.loads(p.ROBOT.read_text());
    for i in (4,5):
        vv=[]
        for g in doc['description']['links'][i]:
            v=np.asarray(g['vertices']).reshape(-1,3) if g['kind']=='mesh' else np.array(list(itertools.product([-1,1],repeat=3)))*g['size'];vv.append(v@p.quat_rot(g['pose']['quat']).T+g['pose']['xyz'])
        jawpts.append(np.vstack(vv))
    def jawclear(ll):return min(float((v@p.quat_rot(x[3:]).T+x[:3])[:,2].min()-p.TABLE_Z) for v,x in zip(jawpts,np.asarray(ll)[4:6]))
    def height():
        obj=np.asarray(w.poses()[T]);return float((loc[T]@p.quat_rot(obj[3:]).T+obj[:3])[:,2].min()-p.TABLE_Z)
    for _ in range(4):
        gap=height();jc=jawclear(w.arm_poses());
        if touched(w) or gap<=.00025 or jc<.0007:break
        nom=np.array(robot.site_pose(w,'grasp',servo.cmd.tolist()))[:3];nom[2]-=min(.00125,gap-.0002,jc-.0005);qq,_,_,ok=robot.ik(w,'grasp',nom.tolist(),head,seed=servo.cmd.tolist(),desired_rot=rot.tolist());adj=np.r_[qq[:5],rr.CLOSE] if ok else None
        if not ok or jawclear(w.arm_fk(adj.tolist()))<.00035:break
        servo.move(adj,sec(.3),stop=touched);servo.hold(sec(.15))
    state='release';before=float(w.joints()[5]);before_target=np.asarray(w.poses()[T][:3]);clinks=np.asarray(w.arm_poses());site=np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]);openh=height()*1000;opened=limits[5,0]+.3*(limits[5,1]-limits[5,0]);servo.move(np.r_[servo.cmd[:5],opened],sec(.8));servo.hold(sec(.3));after_open_links=jaw()
    if after_open_links:
        away=jaw_dir.fixed_finger_away(clinks,np.asarray(w.arm_poses()),site)
        def ik(pos,seed):
            qq,_,_,ok=robot.ik(w,'grasp',np.asarray(pos).tolist(),head,seed=np.asarray(seed).tolist(),desired_rot=rot.tolist());return qq[:5] if ok else None
        release_check.release_clear(w,T,lambda qq,s:servo.move(qq,sec(s)),ik,lambda:np.array(robot.site_pose(w,'grasp',w.joints())[:3]),servo.cmd.copy(),float(limits[5,1]),away_dir=lambda:away,tries=1,shakes=1,seg_s=.4,lift_mm=5.);opened=float(servo.cmd[5])
    opened_ok=bool(w.joints()[5]>before);state='retract';servo.move(np.r_[qpan[:5],opened],sec(1.2));servo.move(np.r_[q[0,:5],opened],sec(2));end_site=np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]);dist=float(np.linalg.norm(end_site-np.asarray(w.poses()[T][:3])));withdrawn=bool(dist>np.linalg.norm(site-before_target));state='rest';first=np.asarray(w.poses()[T]);servo.hold(sec(1));fp=np.asarray(w.poses()[T]);face=float(np.degrees(np.arccos(np.clip(p.quat_rot(fp[3:])[2,2],-1,1))));xy=float(np.linalg.norm(fp[:2]-goal)*1000);rest=[first,*[np.asarray(f[1])[T] for f,k in zip(frames,ph) if k=='rest'],fp];h=height()*1000;table=any({int(a),int(b)}=={0,T+1} for a,b,*_ in w.current_contacts());end=assess(rest,xy,h,face,opened_ok,withdrawn,jaw(),table)
    assert len(applied)==n+len(servo.cmd_log)==n+len(ticks) and len(qslog)==len(vslog)==len(applied)+1
    tt,bb,ll,qq=zip(*frames);np.savez_compressed(OUT/'continuation.npz',prefix_sha256=HASH,source_prefix_ticks=n,suffix_cmd=servo.cmd_log,suffix_tick_phase=ticks,suffix_phase=ph,suffix_obs_t=tt,suffix_bodies=bb,suffix_links=ll,suffix_q=qq,suffix_touch=json.dumps(touch),all_applied_setpoints=applied,all_q=qslog,all_qdot=vslog,prev_control_index=np.arange(len(qslog))-1,dt=w.dt)
    J=sum(x.get('static',0.) for x in support);write('support.json',dict(rest_tick_signed_vertical_impulses_Ns=support,static_upward_net_Ns=J,rest_duration_s=len(support)*w.dt));res=dict(quota_credit=False,goal_xy_m=goal.tolist(),actual_xy_m=fp[:2].tolist(),xy_error_mm=xy,signed_face='+Z',face_tilt_deg=face,height_mm=h,opening_height_mm=openh,links_after_open=after_open_links,terminal_site_to_target_mm=dist*1000,signed_static_upward_impulse_Ns=J,endpoint=end,prefix_ticks=n,new_ticks=len(ticks),continuation_sha256=sha(OUT/'continuation.npz'),strict_energy_checked=False,standalone_suffix_replay_checked=False);write('result.json',res);print(json.dumps(res),flush=True)
if __name__=='__main__':main()
