"""Select a clear, reachable XY from an already-recorded held configuration; freeze at reset, replay whole original GRASP prefix exactly, then carry/release/withdraw using measured SO101 controller. Same group/split as source."""
import os,sys,json,time,math,hashlib,traceback
from pathlib import Path
repo=Path(__file__).resolve().parents[2];tools=repo/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(tools));src=Path(sys.argv[1]);row=Path(sys.argv[2]);parent=json.loads((src.parent/'manifest.json').read_text());r=parent['result'];assert parent['command']=='grasp' and r['grasp_pass'];prepared=parent.get('private_acquisition_for');
if prepared:
 assert os.environ.get('DAY_I_CONTINUOUS')=='1' and row.name==prepared and src.parent==row/'acquisition' and not (row/'episode.npz').exists()
 reservation=json.loads((row/'manifest.json').read_text());assert reservation['status']=='generating' and reservation['stage']=='acquiring_hold' and reservation['collection_intent']==reservation['command']=='place' and reservation['attempt_id']==row.name
else:row.mkdir(exist_ok=False)
T=parent['target'];os.environ.update(parent['env']);orig_env={k:v for k,v in r['env'].items() if v is not None};os.environ.update(orig_env,CMD='place',GRASP_ONLY='0',TARGET=str(T));
from collect import save,now,sha
import numpy as np,pile_pick as p,pp_record as pp,legophys
from scipy.spatial import cKDTree
# collect sets shared engine defaults only; ensure exact transform was imported by pile_pick from parent env.
assert sha(src)==parent['recording_sha256'] and sha(p.ROBOT)==parent['robot_sha256'] and sha(legophys._native.__file__)==parent['native_sha256'] and legophys.CONFIG==r['legophys_config'];z=np.load(src,allow_pickle=False);oc=z['cmd'];orig_t=z['t'];orig_B=z['bodies'];orig_q=z['q'];orig_L=z['links'];assert int(round(orig_t[-1]/.002))==len(oc);ticks=np.rint(orig_t/.002).astype(int);m={k:parent[k] for k in ('seed','split','split_group','part','target','pile','source_base','accepted_list','accepted_sha256','accepted_record','pile_sha256','snapshot_sha256','wheel_sha256','native_sha256','robot_sha256')};m.update(attempt_id=row.name,command='place',env=parent['env']|{'CMD':'place','GRASP_ONLY':'0'},started=now(),status='planning_held',driver='overnight/G/held_place.py',source_camera_policy=parent['source_camera_policy'],generation_log=row.name+'.log',prefix_source=str(src),prefix_sha256=sha(src),prefix_ticks=len(oc),prefix_from_prior_grasp=True,actual_images=False,trainer_load_test=False,input_ready=False)
if prepared:m.update(collection_intent='place',mix_decision=reservation['mix_decision'],acquisition_manifest='acquisition/manifest.json',started=reservation['started'],prefix_from_prior_grasp=False,prefix_from_private_acquisition=True)
save(row/'manifest.json',m)
def main():
 assert sys.argv[3:] in ([],['--preflight-only']);preview=bool(sys.argv[3:]);assert not preview or (row.parent.name=='checkpoints' and os.environ.get('DAY_I_CONTINUOUS')=='1' and not os.environ.get('DAY_I_PAIRED_REFERENCE'))
 from hold_support import audit
 support=audit(src.parent,parent);m['source_hold_support']=support
 if not support['passes']:
  # A nonpositive vertical AABB lower bound is inconclusive, not proof of contact.
  # Require independent full native exact evidence rather than relaxing that geometric check.
  proof_path=src.parent/'native_hold_support.json';proof=json.loads(proof_path.read_text()) if proof_path.is_file() else {};ok=proof.get('passes') and proof.get('source_sha256')==sha(src) and proof.get('target_index')==T and proof.get('exact_replay') and support['minimum_height_gain_all_hold_observations_mm']>0
  if not ok:m.update(status='held_no_landing',held_outcome='unproven_named_off_support_grasp',generation_ended=now());save(row/'manifest.json',m);return
  m['secondary_native_proof']={'path':str(proof_path),'sha256':sha(proof_path),'terminal_jaw_links':proof['terminal_jaw_links'],'jaw_vertical_weight_fraction':proof['jaw_vertical_support_fraction_of_weight'],'first_tick':proof['first_tick'],'last_tick':proof['last_tick']};save(row/'manifest.json',m)
 w,robot,pile,texts,rim=p.build();assert w.dt==.002;loc=[p.shape_points(tx) for tx in texts];qheld=orig_q[-1];ph=orig_B[-1];body=ph[T];site=np.array(robot.site_pose(w,'grasp',qheld.tolist())[:3]);offset=site[:2]-body[:2];heading=math.radians(r['heading_deg']);pp._CO_REF=math.atan2(site[1],site[0]);pp._TEXTS=texts;pts=p.world_points(ph,loc);foot=pts[T][:,:2]-body[:2];zsite=p.TABLE_Z-.0005-(pts[T][:,2].min()-site[2]);others=np.vstack([g for i,g in enumerate(pts) if i!=T]);others=others[others[:,2]>p.TABLE_Z+.001];tree=cKDTree(others[:,:2]);qseed=np.r_[qheld[:5],pp.CLOSE];lim=np.asarray(w.arm_limits());opened=lim[5,0]+.3*(lim[5,1]-lim[5,0]);
 face_ik=None
 def ik(pos,h,seed):
  if face_ik is not None and face_ik.local is not None and state['phase'] in ('transport','place'):
   return face_ik.solve(np.asarray(pos),np.array([0.,0.,1.]),seed)
  a=math.atan2(pos[1],pos[0])-pp._CO_REF;kw={}
  if prepared and orig_env.get('TILT_JSON'):
   # Preserve the measured held orientation until leveling; do not snap a
   # deliberately oblique pickup back to vertical on the first carry command.
   R0=p.quat_rot(robot.site_pose(w,'grasp',qheld.tolist())[3:]);ca,sa=math.cos(a),math.sin(a);kw['desired_rot']=(np.array([[ca,-sa,0],[sa,ca,0],[0,0,1]])@R0).tolist()
  qq,err,_,ok=robot.ik(w,'grasp',list(map(float,pos)),h+a,seed=list(map(float,seed)),**kw);return (np.asarray(qq[:5]) if ok else None),err
 from source_table import measure as source_measure
 source_receipt,source_visible=source_measure(src,parent['source_camera_policy']);save(row/'source_visibility_preplan.json',source_receipt)
 if not source_receipt['object_visible_pixels']:m.update(status='held_no_landing',held_outcome='no_visible_source_object',generation_ended=now());save(row/'manifest.json',m);return
 from level_face import FaceIK,face_angle
 Rs0=p.quat_rot(orig_B[np.argmin(abs(orig_t-.5)),T,3:]);axis0=int(np.argmax(np.abs(Rs0[2])));sg0=int(np.sign(Rs0[2,axis0]));level_planner=FaceIK(w,robot,T,(axis0,sg0),p.quat_rot) if os.environ.get('DAY_I_CONTINUOUS')=='1' and not os.environ.get('DAY_I_PAIRED_REFERENCE') and face_angle(p.quat_rot(body[3:]),axis0,sg0)>4.5 else None
 from level_contract import RULE,ORDINARY_RULE,footprint,declaration,stable_face_options,ordinary_grade
 controlled=os.environ.get('DAY_I_LEVEL_CONTRACT')==RULE;ordinary=os.environ.get('DAY_I_CONTINUOUS')=='1' and not controlled and not os.environ.get('DAY_I_PAIRED_REFERENCE');stable=None;fixed_goal=None;chosen_proof=None
 if ordinary:
  m['ordinary_orientation_rule_id']=ORDINARY_RULE;m['driver']='day/I/held_place.py';m['ordinary_driver_commit']=__import__('subprocess').check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();save(row/'manifest.json',m)
  faces=stable_face_options(loc[T],w.body_mass_properties()[T]['center_of_mass_m'],p.quat_rot(body[3:]));save(row/'stable_face_candidates.json',[dict(angle_from_current_up_deg=a,axis=ax,sign=sg,support=s) for a,ax,sg,s in faces])
  if not faces:m.update(status='held_no_landing',held_outcome='preflight_no_stable_face',generation_ended=now());save(row/'manifest.json',m);return
 if controlled:
  assert os.environ.get('DAY_I_CONTINUOUS')=='1' and row.name.startswith('Icontrolled-');m['controlled_rule_id']=RULE
  stable=footprint(loc[T],w.body_mass_properties()[T]['center_of_mass_m'],axis0,sg0);save(row/'level_face_preflight.json',stable)
  if not stable['stable']:m.update(status='held_no_landing',held_outcome='preflight_unstable_footprint',generation_ended=now());save(row/'manifest.json',m);return
  level_planner=FaceIK(w,robot,T,(axis0,sg0),p.quat_rot);fixed_goal=np.asarray(json.loads(Path(os.environ['DAY_I_PAIRED_REFERENCE']).read_text())['declared_goal_xy_m'])
 from surface_trial import RULE as SURFACE_RULE,snapshot as surface_snapshot,position_for_open
 pilot=bool(ordinary and not preview and not os.environ.get('DAY_I_PAIRED_REFERENCE') and (row.parent/'checkpoints'/'surface-controller-enabled.json').is_file())
 if pilot:zsite+=.0005  # target the table plane, not below-table IK
 trials=[];chosen=None
 # Search near-first strictly before executing even the original grasp prefix. Conservative radius bounds around part origin.
 rad=float(np.linalg.norm(loc[T] if ordinary else foot,axis=1).max());base=math.atan2(body[1],body[0]);
 rings=(.012,.020,.030,.0375,.045,.0525,.060,.0675,.075,.0825,.09,.10,.11)
 # If no nearby landing exists, search the rest of the reachable table before
 # abandoning a verified hold. All original rim, visibility, IK and swept checks apply.
 if pilot:rings+=(.12,.13,.14,.15,.16,.17,.18,.19,.20,.21,.22)
 for length in rings:
  candidates=[]
  for ad in range(0,360,5):
   th=base+math.radians(ad);g=body[:2]+length*np.array([math.cos(th),math.sin(th)]);clear=float(tree.query(g)[0])-rad;rec=dict(shift_m=length,dir_deg=ad,xy_m=g.tolist(),radial_footprint_clearance_m=clear);trials.append(rec)
   if fixed_goal is not None and not np.array_equal(g,fixed_goal):continue
   if clear<.008:continue
   rr=np.linalg.norm(g); 
   if not .13<rr<.31:continue
   # Candidate must be on the measured table, not beyond an original transformed rim wall.
   raw,_=p.unplace(np.r_[g,p.TABLE_Z],[1,0,0,0]);boxes=pile['scene']['rim']['boxes'];xs=[cc[0] for cc,hh in boxes];ys=[cc[1] for cc,hh in boxes];
   if not (min(xs)+rad+.006<raw[0]<max(xs)-rad-.006 and min(ys)+rad+.006<raw[1]<max(ys)-rad-.006):continue
   vis=source_visible(g);rec['t0_destination_visibility']=vis
   if not vis['grounded']:continue
   candidates.append((-clear,g,rec))
  for _,g,rec in sorted(candidates,key=lambda x:x[0]):
   tp,dp,ff=pp.place_path(ik,site,offset,g,zsite,heading,qseed);rec['ik_feasible']=not bool(ff);rec['ik_failures']=ff
   if ff:continue
   # Full footprint swept at carried height from real held shape against non-target geometry.
   v=others[others[:,2]>=pts[T][:,2].min()-.002];sweep_clear=1. if not len(v) else min(float(cKDTree(v[:,:2]).query(x)[0])-rad for x in np.linspace(body[:2],g,15));rec['sweep_clearance_conservative_m']=sweep_clear
   if sweep_clear<-.001:continue
   if ordinary:
    for angle,ax,sg,s in faces:
     solver=FaceIK(w,robot,T,(ax,sg),p.quat_rot);ok,proof=solver.landing_preflight(qheld,body,loc[T],g,p.TABLE_Z,full_depth=True,end_height=0. if pilot else -.0005)
     if ok:
      axis0,sg0,stable,chosen_proof=ax,sg,s,proof;rec['levelled_body_descent']=proof;rec['chosen_signed_axis']=[ax,sg];break
    else:continue
   elif level_planner is not None:
    ok,proof=level_planner.landing_preflight(qheld,body,loc[T],g,p.TABLE_Z,full_depth=controlled);rec['levelled_body_descent']=proof;chosen_proof=proof
    if not ok:continue
   chosen=g;break
  if chosen is not None:break
 save(row/'landing_plan.json',dict(prefix_sha256=m['prefix_sha256'],source_held_q=qheld.tolist(),held_origin_m=body[:3].tolist(),site_m=site.tolist(),site_minus_part_xy_m=offset.tolist(),held_bottom_z_m=float(pts[T][:,2].min()),destination_xy_m=None if chosen is None else chosen.tolist(),candidates=trials,method='nearest clear on-table support with original measured held offset and 5mm Cartesian carry + 2mm release descent IK, chosen before any of the new episode actions'))
 if chosen is None:m.update(status='held_no_landing',generation_ended=now());save(row/'manifest.json',m);return
 Rstart=p.quat_rot(orig_B[np.argmin(abs(orig_t-.5)),T,3:]);axis=int(np.argmax(np.abs(Rstart[2])));m['declared_landing_face']={'local_up_axis':axis,'sign':int(np.sign(Rstart[2,axis])),'initial_rotation_wxyz':orig_B[np.argmin(abs(orig_t-.5)),T,3:].tolist(),'rule':'preserve pre-pick orientation within 5 deg or same original level up-face within 5 deg if initially under 10 deg'}
 if ordinary:
  axis=axis0;decl=declaration(m,(axis0,sg0),chosen,stable,chosen_proof);decl.update(orientation_rule_id=ORDINARY_RULE,declared_utc=now(),legacy_grader_unchanged=False,applies_only_to_new_episode=True,actor_phrase='place',face_selection_source='planner-selected stable resting face; not a user request to preserve the pile lean')
  if pilot:
   decl.update(release_controller=SURFACE_RULE,release_target_height_above_plane_m=0.,pre_open_force_minimum=None,force_share_and_other_force_limits_role='strict replay diagnostics, not release or task-success cutoffs',rest_support_rule='positive signed table impulse in contiguous withdrawn rest and its latter half; report other support separately');m['release_controller']=SURFACE_RULE
  save(row/'ordinary_place_command.json',decl);m['ordinary_place_command_sha256']=sha(row/'ordinary_place_command.json');m['declared_landing_face']=dict(local_up_axis=axis0,sign=sg0,desired_world_up=[0,0,1],rule=ORDINARY_RULE,face_level_tolerance_deg=5.,yaw='free')
 if os.environ.get('DAY_I_PAIRED_REFERENCE'):
  ref=Path(os.environ['DAY_I_PAIRED_REFERENCE']);prev=json.loads(ref.read_text());assert prev['prefix_sha256']==m['prefix_sha256'] and np.array_equal(prev['declared_goal_xy_m'],chosen) and prev['declared_landing_face']==m['declared_landing_face'],'paired inputs differ; do not score as same-goal comparison';m['paired_reference_manifest']=str(ref);m['paired_reference_sha256']=sha(ref)
 if controlled:
  # This is an additional prospective task, not a reinterpretation of the paired legacy command.
  decl=declaration(m,(axis0,sg0),chosen,stable,chosen_proof);decl['declared_utc']=now();save(row/'controlled_level_command.json',decl);m['controlled_level_command_sha256']=sha(row/'controlled_level_command.json')
 if sys.argv[3:]==['--preflight-only']:
  assert ordinary and row.parent.name=='checkpoints' and abs(float(w.time))<1e-12;m.update(status='preflight_only',held_outcome='feasible_plan_only_no_controls_or_outcome',declared_goal_xy_m=chosen.tolist(),generation_ended=now(),no_dynamics_steps=True);save(row/'manifest.json',m);return
 g=chosen;gs=','.join(repr(float(x)) for x in g);pp.GOAL_XY=g.copy();os.environ['GOAL']=gs;m['env'].update(orig_env,CMD='place',GRASP_ONLY='0',GOAL=gs);m.update(status='generating',declared_goal_xy_m=g.tolist());save(row/'manifest.json',m);print('frozen',g,'prefix',len(oc),flush=True)
 j=0
 for i in range(len(oc)+1):
  if j<len(ticks) and i==ticks[j]:
   assert np.array_equal(w.poses(),orig_B[j]) and np.array_equal(w.joints(),orig_q[j]) and np.array_equal(w.arm_poses(),orig_L[j]),('prefix_mismatch',i,j);j+=1
  if i==len(oc):break
  p.control(w,oc[i]);w.step(1)
 assert j==len(ticks);endpoint_jaws=sorted({int(l) for l,b,*_ in w.current_arm_contacts() if int(b)==T+1 and int(l) in (4,5)});assert endpoint_jaws,'no named jaw in last native tick before carry';m['exact_prefix_endpoint_jaw_links']=endpoint_jaws;save(row/'prefix_replay.json',dict(bit_exact_all=True,ticks=len(oc),frames=j,prefix_sha256=m['prefix_sha256'],destination_frozen_from_reset=True));print('prefix exact',flush=True)
 from place_feedback import PlaceAbort,seat,center_over_goal
 feedback=os.environ.get('DAY_I_CONTINUOUS')=='1';lost_ticks=0;ref_link=np.asarray(w.arm_poses()[4]);rel0=p.quat_rot(ref_link[3:]).T@(np.asarray(w.poses()[T][:3])-ref_link[:3]);
 if feedback:w.configure_impulse_ledger(True)
 opening_trace=[];frames=[];phases=[];touch=[];acc=set();boundaries=[]
 def boundary(phase):
  pp0=np.asarray(w.poses())[T];vv=loc[T]@p.quat_rot(pp0[3:]).T+pp0[:3];table_contacts=[(int(a),int(b),float(gap)) for a,b,gap in w.current_contacts() if 0 in (a,b) and T+1 in (a,b)];jaw=[(int(l),int(b)) for l,b,*_ in w.current_arm_contacts() if b==T+1];boundaries.append(dict(entering=phase,t_s=float(w.time),target_origin_m=pp0[:3].tolist(),target_lowest_geometry_above_table_mm=float((vv[:,2].min()-p.TABLE_Z)*1000),target_static_contacts=table_contacts,jaw_contacts_of_target=jaw,target_linear_speed_m_s=float(np.linalg.norm(w.velocities()[T][:3]))));save(row/'landing_boundaries.json',dict(method='native contact query immediately before each new phase; geometry points as in pp_record.planner',rows=boundaries))
 class Recorder(dict):
  def __setitem__(self,k,v):
   if k=='phase':boundary(v)
   super().__setitem__(k,v)
 state=Recorder(phase='transport');next_t=len(ticks)/30
 def sample():
  nonlocal next_t,lost_ticks
  phases.append(state['phase']);acc.update((int(l),int(b)) for l,b,*_ in w.current_arm_contacts())
  if pilot and state['phase']=='release' and len(opening_trace)<round(.8/w.dt):
   opening_trace.append(observe()|{'command_jaw_rad':float(servo.cmd[5])})
  if w.time>=next_t-1e-9:
   frames.append((w.time,w.joints(),w.arm_poses(),w.poses(),state['phase']));touch.append(sorted(acc));acc.clear();next_t+=1/30
  if feedback and state['phase']=='transport':
   link=np.asarray(w.arm_poses()[4]);rel=p.quat_rot(link[3:]).T@(np.asarray(w.poses()[T][:3])-link[:3]);jaws=any(int(l) in (4,5) and int(b)==T+1 for l,b,*_ in w.current_arm_contacts());slip=float(np.linalg.norm(rel-rel0));lost_ticks=lost_ticks+1 if not jaws or slip>.004 else 0
   if lost_ticks>=10:raise PlaceAbort('lost_or_slipping_part_during_carry')
 servo=pp.SmoothServo(w,q0=oc[-1],on_tick=sample);sec=lambda t:round(t/w.dt);rep={}
 def fixed(ikfn,site0,off,zp,h,seed,P,texts,rr,key):
  _,_,fails=pp.place_path(ikfn,site0,off,g,zp,h,seed);rr[key]=dict(goal_mm=(g*1000).tolist(),fails=fails,retarget_forbidden=True);assert not fails,('held_release_unreachable',fails);return g
 if feedback:
  def abort(reason):raise PlaceAbort(reason)
  from level_face import FaceIK
  face_ik=FaceIK(w,robot,T,(axis,m['declared_landing_face']['sign']),p.quat_rot)
  def above():
   try:face_ik.level(servo,pp.CLOSE,rep)
   except PlaceAbort as exc:
    # Only the pre-motion fixed-site IK rejection. Never retry a slip, a bad
    # executed tilt, or a release. The goal and signed face remain immutable.
    if not ordinary or str(exc)!='declared_face_level_ik_unreachable':raise
    from hover_transition import recover
    rep['fixed_site_level_rejection']=str(exc)
    recover(face_ik,servo,pp.CLOSE,rep,g,loc,p.TABLE_Z)
   if (ordinary or controlled) and face_ik.local is None:face_ik.set_from_grip()
   center_over_goal(w,robot,servo,T,heading,ik,g,pp.CLOSE,rep)
  if pilot:
   servo.landing_offset_m=0.
   mg=float(w.body_mass_properties()[T]['mass_kg'])*9.81
   observe=lambda:surface_snapshot(w,T,loc[T],p.quat_rot,g,p.TABLE_Z,face_ik.measured,mg)
  def before_open():
   if pilot:
    position_for_open(w,robot,servo,heading,ik,g,T,pp.CLOSE,observe,rep);return
   seat(w,robot,servo,T,loc[T],heading,ik,g,p.TABLE_Z,p.quat_rot,pp.CLOSE,rep);angle=face_ik.measured();rep['pre_open_measured']['signed_face_from_vertical_deg']=angle
   if angle>5.:raise PlaceAbort('declared_face_not_level_before_open')
  servo.place_abort=abort;servo.before_place_descent=above;servo.before_place_release=before_open;rep['place_feedback_version']='named-grip-static-seat-v3-level'
 pp.reachable_goal=fixed
 try:pp._place(w,robot,servo,state,rep,loc,qheld[:5],heading,opened,orig_q[0],sec,ik)
 except PlaceAbort as exc:
  rep['place_guard_abort']=str(exc);rep['release_check']={'outcome':'not_opened','reason':str(exc)};print('guarded failure:',exc,flush=True)
 if pilot:
  rep['place_feedback_version']=SURFACE_RULE
  save(row/'opening_transfer.json',dict(controller=SURFACE_RULE,command_sha256=m['ordinary_place_command_sha256'],dt_s=w.dt,rows=opening_trace))
 state['phase']='rest';servo.hold(sec(1));boundary('terminal_after_rest');assert frames and np.array_equal(g,pp.GOAL_XY)
 arrays={k:np.concatenate([z[k],np.asarray([x[i] for x in frames])]) for i,k in enumerate(('t','q','links','bodies','phase'))};arrays.update(cmd=np.r_[oc,np.asarray(servo.cmd_log)],tick_phase=np.r_[z['tick_phase'],np.array(phases)],touch=json.dumps(json.loads(str(z['touch']))+touch));P=np.asarray(w.poses());fp=P[T];Rf=p.quat_rot(fp[3:]);R0=p.quat_rot(orig_B[np.argmin(abs(orig_t-.5)),T,3:]);tilt=math.degrees(math.acos(np.clip(R0[2]@Rf[2],-1,1)));up=int(np.argmax(abs(R0[2])));up_tilt=math.degrees(math.acos(np.clip(np.sign(R0[2,up])*Rf[2,up],-1,1)));rest_z=p.TABLE_Z-float((loc[T]@Rf.T)[:,2].min());dz=float((fp[2]-rest_z)*1e3);err=float(np.linalg.norm(fp[:2]-g)*1e3);speed=float(np.linalg.norm(w.velocities()[T][:3]));touch_end=any(int(b)==T+1 for _,b,*_ in w.current_arm_contacts());s0=np.argmin(abs(orig_t-.5));B=arrays['bodies'];other=np.arange(P.shape[0])!=T;ne=np.linalg.norm(B[:,:,0:3]-B[s0,None,:,0:3],axis=2)*1000
 if ordinary:
  up_tilt=face_angle(Rf,axis0,sg0);phases_out=arrays['phase'];beg=len(phases_out)-1
  while beg>0 and phases_out[beg-1]=='rest':beg-=1
  endposes=arrays['bodies'][beg:,T];path_mm=float(np.linalg.norm(np.diff(endposes[:,:3],axis=0),axis=1).sum()*1000);qr=endposes[:,3:];dots=(qr[:-1]*qr[1:]).sum(axis=1)/np.linalg.norm(qr[:-1],axis=1)/np.linalg.norm(qr[1:],axis=1);path_deg=float(np.rad2deg(2*np.arccos(np.clip(abs(dots),0,1))).sum());br={x['entering']:x for x in boundaries};cleared='retract' in br and not br['retract']['jaw_contacts_of_target'] and not touch_end;withdrawn='rest' in br and not br['rest']['jaw_contacts_of_target'] and 'terminal_after_rest' in br and 'retract' in br and br['terminal_after_rest']['t_s']-br['rest']['t_s']>=.5
  # The last camera-aligned body sample and the final native tick must both meet the command.
  from level_contract import recorded_endpoint
  obs=recorded_endpoint(decl,{'target':T,'phase':arrays['phase'],'goal':g,'bodies':arrays['bodies'],'t':arrays['t']});placed=ordinary_grade(xy=max(err,obs['observed_xy_error_mm']),face=max(up_tilt,obs['observed_face_error_deg']),height=dz,speed=speed,preopen=('release' in br and rep['release_check']['outcome']!='not_opened' if pilot else rep.get('verified_load_before_open',False)),cleared=cleared,withdrawn=withdrawn,rest_path=path_mm,rest_rot=path_deg,abort=rep.get('place_guard_abort'));rep.update(orientation_rule_id=ORDINARY_RULE,declared_face_error_deg=up_tilt,observed_rest_endpoint=obs,terminal_rest_path_mm=path_mm,terminal_rest_rotation_deg=path_deg)
 else:
  placed=bool(not rep.get('place_guard_abort') and err<=10 and abs(dz)<=1 and (tilt<=5 or (r['pre_pick_up_face_tilt_deg']<10 and up_tilt<=5)) and not touch_end and rep['release_check']['outcome']!='stuck_on_finger')
 result=dict(command='place',target=T,part=m['part'],picked=True,placed=placed,lift_mm=r['lift_mm'],goal_xy_m=g.tolist(),final_xy_error_mm=err,final_tilt_deg=tilt,pre_pick_up_face_tilt_deg=r['pre_pick_up_face_tilt_deg'],final_up_face_tilt_deg=up_tilt,final_z_above_rest_mm=dz,final_speed_m_s=speed,terminal_contact_with_target=touch_end,source_prefix_ticks=len(oc),source_prefix_sha256=m['prefix_sha256'],dt=w.dt,sim_s=w.time,robot_file=r['robot_file'],robot_sha256=m['robot_sha256'],pile=r['pile'],legophys_config=r['legophys_config'],offset_m=r['offset_m'],env=r['env']|{'CMD':'place','GRASP_ONLY':'0','GOAL':gs},neighbours=dict(n_final_gt_1mm=int(np.sum(ne[-1,other]>1)),final_disp_mm_max=float(ne[-1,other].max()),transient_max_mm=float(ne[s0:,other].max())),**rep);assert len(arrays['cmd'])==len(arrays['tick_phase']);np.savez(row/'episode.npz',**arrays,goal=np.r_[g,rest_z,fp[3:]],result=json.dumps(result),**{k:z[k] for k in ('texts','target','rim','version')});m.update(result=result,status='recorded',recording_sha256=sha(row/'episode.npz'),generation_ended=now(),held_outcome='placed' if result['placed'] else ('lost_during_transport' if any(x['entering']=='place' and x['target_static_contacts'] and not x['jaw_contacts_of_target'] for x in boundaries) else 'release_or_rest_miss'));save(row/'manifest.json',m);print(m['held_outcome'],err,dz,tilt,speed,flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  m.update(status='held_place_error',generation_ended=now(),error=traceback.format_exc());save(row/'manifest.json',m);raise
