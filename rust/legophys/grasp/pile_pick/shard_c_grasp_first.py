"""Derive a public destination from an actually held grasp; freeze before independently playing its original-reset prefix and new suffix."""
import collections,datetime,hashlib,json,math,os,sys,time,subprocess
from pathlib import Path
import numpy as np
from shard_e_generation_guard import acquire

from h_place_support import RULE as PLACE_GRADE_RULE, assess, target_static_vertical_ns

if sys.argv[1:]==['--grade-probe']:
 # The same entry point, interpreter and grade function as a real suffix. No recording or dynamics.
 rest=np.tile([0,0,0,1,0,0,0],(30,1));kw=dict(rest_static_ns=[.01]*500,expected_ticks=500);assert assess(rest,10,1,5,True,True,[],False,**kw)['passed']
 assert not assess(rest,10,1,5,True,True,[4],True,**kw)['passed'] and not assess(rest,10,1,5,True,True,[],True,rest_static_ns=[],expected_ticks=500)['passed']
 print(json.dumps(dict(rule=PLACE_GRADE_RULE,entrypoint=str(Path(__file__).resolve()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),grade_inputs=['declared_xy','table_height','declared_face_free_yaw','measured_open','withdrawn','terminal_clear_of_arm','signed_static_rest_support','postwithdrawal_rest_path'],boundaries_checked=True,physics_ticks=0)));sys.exit(0)
if Path(sys.argv[2]).name.startswith('H-placeonly-'):
 from h_campaign_parity import at_parity
 if at_parity():raise SystemExit('PLACE parity reached before placement phase; no physics')
print('PLACE GRADE RULE',PLACE_GRADE_RULE,flush=True)
row0=Path(sys.argv[1]); row=Path(sys.argv[2]);_e_lease=acquire(row);assert row0.parent==row.parent and row.parent.name=='H-continuous-001' and not row.exists(); m0=json.loads((row0/'manifest.json').read_text()); assert m0['command']=='grasp' and m0['original_behavior_pass'];d=np.load(row0/'episode.npz');old=json.loads(str(d['result']));assert old['grasp_pass'];env=dict(m0['env'],**{k:v for k,v in old['env'].items() if v is not None});env.update(CMD='place',GRASP_ONLY='0',FIXED_PLACE_GOAL='1');os.environ.update(env)
import pile_pick as p,pp_record as rr,legophys,release_check
from shard_c_collect import save,sha,ID,cutoff
from scipy.spatial import cKDTree
assert time.time()<cutoff and sha(legophys._native.__file__)==ID['native_sha256'] and sha(p.ROBOT)==ID['robot_sha256'] and sha(row0/'episode.npz')==m0['recording_sha256'];row.mkdir();start=time.time();T=m0['target_index'];P=d['bodies'];Q=d['q'];L=d['links'];times=d['t'];commands=d['cmd'];phase=d['phase'];tk=np.rint(times/.002).astype(int);n=len(commands);assert len(commands)>0 and tk[-1]==n;w,robot,pj,texts,rim=p.build();assert w.dt==.002;loc=[p.shape_points(x) for x in texts];me=p.world_points(P[-1],loc);held=Q[-1];site0=np.asarray(robot.site_pose(w,'grasp',held.tolist()));R0=p.quat_rot(site0[3:]);rel=(me[T]-site0[:3])@R0;bodyrel=(P[-1,T,:3]-site0[:3])@R0;other=np.vstack([g for i,g in enumerate(me) if i!=T]);tree=cKDTree(other[:,:2]);limits=np.asarray(w.arm_limits());cand=[];selected=None
m={k:m0[k] for k in ('seed','split','split_group','target_part','target_index','pile','coverage','accepted_record','accepted_list_sha256','pile_sha256','snapshot_sha256','native_sha256','wheel_sha256','robot_sha256')};m.update(id=row.name,command='place',place_grade_rule=PLACE_GRADE_RULE,status='generating',actual_images=False,trainer_load_tested=False,secure_grasp_prefix=row0.name,prefix_sha256=m0['recording_sha256'],prefix_ticks=n,secure_grasps_tried=1,driver='shard_c_grasp_first.py',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),env=env,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save(row/'manifest.json',m)
from shard_e_secure import qualified as secure_audit
secure=secure_audit(row0);m['terminal_secure_source_pass']=secure['physical_hold_check_pass'];save(row/'manifest.json',m)
if not secure['physical_hold_check_pass']:
 m.update(status='generation_failed',failure_reason='terminal_named_contact_or_nonrobot_support_clearance_unproven',physics_ticks=0);save(row/'manifest.json',m);sys.exit(0)
# Prefer a nearby, clear, reachable patch; never change the goal after reset starts.
for pan in (10,-10,14,-14,18,-18,28,-28,38,-38,50,-50,65,-65,80,-80):
 qpan=held.copy();qpan[0]+=np.deg2rad(pan);qpan[5]=rr.CLOSE
 if not limits[0,0]<qpan[0]<limits[0,1]:continue
 sp=np.array(robot.site_pose(w,'grasp',qpan.tolist()));rot=p.quat_rot(sp[3:]);foot=rel@rot.T+sp[:3];pred=bodyrel@rot.T+sp[:3];clear=float(tree.query(foot[:,:2])[0].min());off=max(0.,foot[:,2].min()-p.TABLE_Z-.0005);zgoal=sp[2]-off;info=dict(pan_deg=pan,clearance_mm=clear*1000,goal_xy_m=pred[:2].tolist(),release_site_xyz=[*sp[:2],zgoal]);cand.append(info)
 if clear<.008:info['status']='occupied';continue
 # Fixed measured wrist orientation, unchanged closed gripper, descending vertically. Reachable by true native IK all the way.
 seed=qpan;path=[];head=math.radians(old['heading_deg'])+np.deg2rad(pan)
 for z in np.linspace(sp[2],zgoal,max(2,int(np.ceil(off/.002))+1))[1:]:
  q,err,_,ok=robot.ik(w,'grasp',[*sp[:2],z],head,seed=seed.tolist(),desired_rot=rot.tolist());
  if not ok:break
  seed=np.r_[q[:5],rr.CLOSE];path.append(seed)
 else:
  # The frozen target point is derived from the native FK release pose, not the landed position.
  release_site=np.array(robot.site_pose(w,'grasp',seed.tolist()));g=(bodyrel@p.quat_rot(release_site[3:]).T+release_site[:3])[:2];info.update(status='selected',goal_xy_m=g.tolist(),descent_steps=len(path));selected=(qpan,path,g,info);break
 info['status']='descent_ik_failed'
save(row/'held_landing_plan.json',dict(secure_grasp=row0.name,secure_before_suffix=True,source_end_s=float(times[-1]),prior_attempts=cand,goal_found=bool(selected),source_sha256=m0['recording_sha256'],original_reset=True,full_prefix_retained=True));m['goals_found']=int(bool(selected))
if selected is None:m.update(status='generation_failed',plan_rc=0,failure_reason='held_grasp_no_clear_reachable_landing');save(row/'manifest.json',m);sys.exit(0)
qpan,path,goal,info=selected
held_up=p.quat_rot(P[-1,T,3:])[2];face_axis=int(np.argmax(np.abs(held_up)));face_sign=int(np.sign(held_up[face_axis]));save(row/'frozen_face.json',dict(relative_frame='object_local',world_direction='up',axis_index=face_axis,axis_sign=face_sign,max_tilt_deg=5,source='measured terminal secure grasp, before carry and opening',object_quat_wxyz=P[-1,T,3:].tolist()))
goalstr=','.join(repr(float(x)) for x in goal);env['GOAL']=goalstr;os.environ['GOAL']=goalstr;m.update(goal_xy=goalstr,env=env,rigid_transform=m0['rigid_transform']);save(row/'manifest.json',m);save(row/'frozen_command_source.json',dict(command='place',target_index=T,target_part=m0['target_part'],goal_xy=goalstr,source_tick=0,chosen_from_prior_successful_grasp=row0.name,source_camera_parameters=(json.loads((row0/'frozen_command_source.json').read_text()).get('source_camera_parameters','0.245,0,0.015,0.49,240,-53') if (row0/'frozen_command_source.json').exists() else '0.245,0,0.015,0.49,240,-53'),bound_before_original_reset_actions=True,rigid_transform=m0['rigid_transform']));print('FROZEN',m['id'],info,flush=True)
# Independent cold-start playback: prove original prefix and actual held transform before issuing any new suffix control.
j=0
for k in range(n+1):
 if j<len(tk) and tk[j]==k:
  assert np.array_equal(w.poses(),P[j]) and np.array_equal(w.arm_poses(),L[j]) and np.array_equal(w.joints(),Q[j]);j+=1
 if k<n:p.control(w,commands[k]);w.step(1)
assert j==len(tk);save(row/'prefix_exact.json',dict(controls=n,observations=j,all_pose_joint_link_comparisons_exact=True));print('PREFIX EXACT',flush=True)
rec={k:list(d[k]) for k in ('t','bodies','q','links','phase','tick_phase')};touch=json.loads(str(d['touch']));acc=set();next_sample=len(times)/30;state='transport';start_phase=time.time();
rest_static_ns=[]
def sample():
 global next_sample
 if state=='rest':rest_static_ns.append(target_static_vertical_ns(w.impulse_ledger(body_id=T+1)['last_native_interval']['pairs'],T+1))
 rec['tick_phase'].append(state);acc.update((int(k),int(i)) for k,i,*_ in w.current_arm_contacts())
 if w.time>=next_sample-1e-9:
  rec['t'].append(w.time);rec['bodies'].append(w.poses());rec['q'].append(w.joints());rec['links'].append(w.arm_poses());rec['phase'].append(state);touch.append(sorted(acc));acc.clear();next_sample+=1/30
servo=rr.SmoothServo(w,q0=commands[-1],on_tick=sample);sec=lambda s:int(round(s/w.dt));servo.move(qpan,sec(2.));servo.hold(sec(.3));state='place';touched=lambda world:any(0 in (a,b) and T+1 in (a,b) and gap<=1e-5 for a,b,gap in world.current_contacts());stop=servo.path(path,sec(2),stop=touched);servo.hold(sec(.3))
# Bounded in-place descent from remaining measured gap; never adjust frozen XY.
import itertools
jawpoints=[];doc=json.loads(p.ROBOT.read_text())
for jlink in (4,5):
 parts=[]
 for geom in doc['description']['links'][jlink]:
  vp=np.array(geom['vertices']).reshape(-1,3) if geom['kind']=='mesh' else np.array(list(itertools.product([-1,1],repeat=3)))*geom['size'];parts.append(vp@p.quat_rot(geom['pose']['quat']).T+geom['pose']['xyz'])
 jawpoints.append(np.vstack(parts))
def jawclear(linkposes):return min(float((v@p.quat_rot(np.asarray(ll[3:7])).T+ll[:3])[:,2].min()-p.TABLE_Z) for v,ll in zip(jawpoints,linkposes[4:6]))
refine=[]
for jn in range(4):
 pose=np.array(w.poses()[T]);gap=float((loc[T]@p.quat_rot(pose[3:]).T+pose[:3])[:,2].min()-p.TABLE_Z);jc=jawclear(w.arm_poses());entry=dict(object_gap_mm=gap*1000,jaw_floor_clearance_mm=jc*1000,table_contact=bool(touched(w)));refine.append(entry)
 if entry['table_contact'] or gap<=.00025 or jc<.0007:break
 delta=min(.00125,gap-.0002,jc-.0005);spnom=np.asarray(robot.site_pose(w,'grasp',servo.cmd.tolist()));spnom[2]-=delta;qs,_,_,okik=robot.ik(w,'grasp',spnom[:3].tolist(),head,seed=servo.cmd.tolist(),desired_rot=rot.tolist());entry['ik_feasible']=bool(okik)
 if not okik:break
 qadj=np.r_[qs[:5],rr.CLOSE];entry['nominal_measured_hull_clearance_mm']=jawclear(w.arm_fk(qadj.tolist()))*1000
 if entry['nominal_measured_hull_clearance_mm']<.35:break
 servo.move(qadj,sec(.3),stop=touched);servo.hold(sec(.15));entry['down_command_mm']=delta*1000
save(row/'preopen_refinement.json',dict(samples=refine,frozen_goal_unchanged=True));state='release';before_open_q=float(w.joints()[5]);before_open_target=np.asarray(w.poses()[T][:3]);closed_links=np.asarray(w.arm_poses());closed_site=np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]);opened=limits[5,0]+.3*(limits[5,1]-limits[5,0]);servo.move(np.r_[servo.cmd[:5],opened],sec(.8));servo.hold(sec(.3));rc=dict(links_after_release=sorted({int(a) for a,b,*_ in w.current_arm_contacts() if b==T+1}));rc['outcome']='clear' if not rc['links_after_release'] else 'touching_after_open'
if rc['links_after_release']:
 import jaw_dir
 away=jaw_dir.fixed_finger_away(closed_links,np.asarray(w.arm_poses()),closed_site)
 def rel_ik(pos,seed):
  q,_,_,ok=robot.ik(w,'grasp',np.asarray(pos).tolist(),head,seed=np.asarray(seed).tolist(),desired_rot=rot.tolist());return q[:5] if ok else None
 detail,_=release_check.release_clear(w,T,lambda q,s:servo.move(q,sec(s)),rel_ik,lambda:np.array(robot.site_pose(w,'grasp',w.joints())[:3]),servo.cmd.copy(),float(limits[5,1]),away_dir=lambda:away,tries=1,shakes=1,seg_s=.4,lift_mm=5.)
 rc['recovery']=detail;rc['links_after_recovery']=sorted({int(a) for a,b,*_ in w.current_arm_contacts() if b==T+1});rc['outcome']='touching_after_recovery' if rc['links_after_recovery'] else 'clear';opened=float(servo.cmd[5])
measured_open=bool(w.joints()[5]>before_open_q);rc['measured_open']=measured_open
state='retract';servo.move(np.r_[qpan[:5],opened],sec(1.2));servo.move(np.r_[Q[0,:5],opened],sec(2.));withdrawn_site=np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]);measured_withdrawal=bool(np.linalg.norm(withdrawn_site-np.asarray(w.poses()[T][:3]))>np.linalg.norm(closed_site-before_open_target));w.configure_impulse_ledger(True);state='rest';rest_start=len(rec['bodies']);rest_first=np.asarray(w.poses()[T]).copy();servo.hold(sec(1.));final=np.asarray(w.poses());fp=final[T];R1=p.quat_rot(fp[3:]);s0=int(np.searchsorted(times,.5-1e-8));rinit=p.quat_rot(P[s0,T,3:]);bheight=float((loc[T]@R1.T+fp[:3])[:,2].min()-p.TABLE_Z);tilt=np.rad2deg(np.arccos(np.clip((rinit[2]@R1[2]),-1,1)));axis=int(np.argmax(abs(rinit[2])));face=np.rad2deg(np.arccos(np.clip(np.sign(rinit[2,axis])*R1[2,axis],-1,1)));err=float(np.linalg.norm(fp[:2]-goal)*1000);envr=dict(old['env'],GRASP_ONLY='0',GOAL=goalstr,CMD='place',FIXED_PLACE_GOAL='1');rrr=dict(command='place',target=T,part=m['target_part'],dt=w.dt,pile=m['pile'],robot_file=str(p.ROBOT),robot_sha256=sha(p.ROBOT),legophys_config=legophys.CONFIG,env=envr,picked=True,place_grade_rule=PLACE_GRADE_RULE,goal_xy_m=goal.tolist(),prefix_source=m0['id'],lift_mm=old['lift_mm'],final_xy_error_mm=err,final_tilt_deg=float(tilt),final_up_face_tilt_deg=float(face),pre_pick_up_face_tilt_deg=old['pre_pick_up_face_tilt_deg'],final_z_above_rest_mm=bheight*1000,final_speed_m_s=float(np.linalg.norm(w.velocities()[T][:3])),release_check=rc,place_contact_stop=stop is not None,wall_s=time.time()-start,suffix_wall_s=time.time()-start_phase,sim_s=w.time)
frozen_tilt=float(np.rad2deg(np.arccos(np.clip(face_sign*R1[2,face_axis],-1,1))));terminal_links=sorted({int(a) for a,b,*_ in w.current_arm_contacts() if b==T+1});restp=[rest_first,*[np.asarray(b)[T] for b in rec['bodies'][rest_start:]],fp];endpoint=assess(restp,err,bheight*1000,frozen_tilt,measured_open,measured_withdrawal,terminal_links,any({int(a),int(b)}=={0,T+1} for a,b,*_ in w.current_contacts()),rest_static_ns=rest_static_ns,expected_ticks=sec(1.));save(row/'original_rest_support.json',dict(target_index=T,dt_s=w.dt,rest_tick_static_vertical_Ns=rest_static_ns));ok=endpoint['passed'];save(row/'postwithdrawal_endpoint.json',endpoint);rrr.update(postwithdrawal_endpoint=endpoint,measured_open=measured_open,measured_withdrawal=measured_withdrawal);rrr.update(placed=ok,frozen_face_terminal_tilt_deg=frozen_tilt,frozen_face_axis=face_axis,frozen_face_sign=face_sign,terminal_xy_m=fp[:2].tolist(),terminal_angular_speed_rad_s=float(np.linalg.norm(w.velocities()[T][3:])))
allcmd=np.vstack([commands,np.array(servo.cmd_log)]);assert len(allcmd)==len(rec['tick_phase']);np.savez(row/'episode.npz',**{k:np.asarray(v) for k,v in rec.items()},touch=json.dumps(touch),texts=d['texts'],cmd=allcmd,target=T,goal=np.r_[goal,fp[2],fp[3:]],rim=d['rim'],result=json.dumps(rrr),version=d['version']);m.update(status='recorded',generation_rc=0,recording='episode.npz',recording_sha256=sha(row/'episode.npz'),original_behavior_pass=ok,controls=len(allcmd),frames=len(rec['t']),release_outcome=rc['outcome'],settled_xy_error_mm=err);save(row/'manifest.json',m);save(row/'suffix_result.json',rrr);print('DONE',ok,err,bheight*1000,tilt,flush=True)
