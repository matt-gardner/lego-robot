"""Independent bounded replay and observation lanes. No training, thresholds or solver changes."""
from collect import *
import shutil,tempfile,zipfile,io
from PIL import Image,ImageDraw
import imageio_ffmpeg
cut=datetime.datetime(2026,12,18,15,tzinfo=datetime.timezone.utc).timestamp()
def run(script,args,d,log,extra={}):
 with (d/log).open('ab') as out:return subprocess.run([sys.executable,'-u',str(tools/script),*map(str,args)],cwd=tools,env=os.environ|extra,stdout=out,stderr=subprocess.STDOUT).returncode
def export(m,d):
 src=d/'episode.npz';
 with np.load(src,allow_pickle=False) as rec:
  q,t,c,dt=rec['q'],rec['t'],rec['cmd'],m['result']['dt'];ticks=np.rint(t/dt).astype(int);assert ticks[-1]<=len(c) and np.all(np.diff(ticks)>0) and np.allclose(ticks*dt,t,rtol=0,atol=1e-10) and ticks[0]==0
  from label import render,render_sha
  assert sha(render)==render_sha
  np.savez_compressed(d/'aligned_controls.npz',obs_time_s=t,obs_completed_ticks=ticks,obs_joint_positions_rad=q,action_target_rad=c,action_start_s=np.arange(len(c))*dt,action_end_s=(np.arange(len(c))+1)*dt)
  cal=dict(renderer='pp_render.py @21e85bd (C cached identical pose arrays)',renderer_sha256=render_sha,model_fixture=str((tools/'../../fasttests/fixtures/stack_place_3003_press.json').resolve().relative_to(repo)),model_fixture_sha256=sha(tools/'../../fasttests/fixtures/stack_place_3003_press.json'),mesh_assets=str(base/'lego-canonical/piles/assets/robot-model/assets'),mj_version=__import__('mujoco').__version__,width=256,height=192,external=m['source_camera_policy']['camera'],wrist='wrist_cam (MJCF calibrated pinhole, kinematics + camlight per observation)',raw_visualization='catalog geometry colors, fixed external and wrist cameras; no target tint, markers, masks, or text',frame_time_reference='aligned_controls.npz:obs_time_s',alignment='observation row j is after ticks[:j] as counted by obs_completed_ticks[j]; next target row = obs_completed_ticks[j], except terminal observation (no next target). Actions are original desired pre-FF joint targets; Rust replay applies original gravity FF.',frame_count=len(t),control_count=len(c),target_index=m['target'],target=m['part'],command=m['command'],goal=m['result'].get('goal_xy_m'),declared_goal_env=m['result']['env'].get('GOAL'),source_sha256=sha(src),trainer_load_test=False)
  cal['meshes_sha256']={p.name:sha(p) for p in sorted(Path(cal['mesh_assets']).glob('*.stl'))};save(d/'camera.json',cal)
  if shutil.disk_usage(root).free<15_000_000_000:raise RuntimeError('insufficient shared disk for images')
  with tempfile.TemporaryDirectory() as td0:
   td=Path(td0);W,H=256,192
   for cam in ('external','wrist'):
    raw=td/cam;rc=run(str(render),[src,raw,'--size',f'{W}x{H}','--cam',','.join(map(str,[*cal['external']['lookat'],cal['external']['distance'],cal['external']['azimuth'],cal['external']['elevation']]))],d,'images.log',{'WRIST':str(int(cam=='wrist')),'NO_BOX':'1','TINT':'','LP_NUM_THREADS':'1'});assert rc==0,(cam,rc)
    rgb=raw/'frames.rgb';assert rgb.stat().st_size==len(t)*W*H*3
    with zipfile.ZipFile(d/f'{cam}.png.zip.tmp','w',compression=zipfile.ZIP_STORED) as z,rgb.open('rb') as f:
     for k in range(len(t)):
      im=Image.frombytes('RGB',(W,H),f.read(W*H*3));bb=io.BytesIO();im.save(bb,'PNG',compress_level=2);z.writestr(f'{k:06d}.png',bb.getvalue())
    with zipfile.ZipFile(d/f'{cam}.png.zip.tmp') as z:assert len(z.namelist())==len(t) and z.testzip() is None
    (d/f'{cam}.png.zip.tmp').replace(d/f'{cam}.png.zip')
   enc=imageio_ffmpeg.write_frames(str(d/'episode.mp4'),(512,216),fps=10,codec='libx264',output_params=['-threads','1'],macro_block_size=1);enc.send(None)
   fs=[(td/c/'frames.rgb').open('rb') for c in ('external','wrist')];p=rec['phase'];sz=W*H*3
   for k in np.unique(np.r_[np.arange(0,len(t),3),len(t)-1]):
    img=Image.new('RGB',(512,216));
    for i,f in enumerate(fs):f.seek(int(k)*sz);img.paste(Image.frombytes('RGB',(W,H),f.read(sz)),(i*W,24))
    ImageDraw.Draw(img).text((4,4),f's{m["seed"]} {m["command"]} {m["part"]} [{m["target"]}]   {str(p[k])}   {t[k]:.2f}s   external | wrist',fill='white');enc.send(img.tobytes())
   enc.close();[f.close() for f in fs];assert (d/'episode.mp4').stat().st_size>1000
  label_rc=run(str(Path(__file__).with_name('label.py').resolve()),[d],d,'label.log');return dict(actual_images=True,source_inputs=True,visual_command=not label_rc,load_test='NPZ aligned and both lossless PNG archives decode/CRC validated; trainer not exercised',frames=len(t),assets={p.name:sha(p) for p in [d/'camera.json',d/'aligned_controls.npz',d/'external.png.zip',d/'wrist.png.zip',d/'episode.mp4']})
def verify(m,d):
 src=d/'episode.npz';motion=run('s1750_motion.py',[src],d,'motion.log');cmd=m['command'];r=m['result'];behavior=bool(r.get('pass') if cmd in ('view','push') else (r.get('grasp_pass') if cmd=='grasp' else r.get('picked') and r.get('placed') and r.get('release_check',{}).get('outcome')!='stuck_on_finger'))
 if cmd=='view' and behavior:behavior=not run('s1750_test_view_end.py',[src],d,'terminal.log')
 if cmd=='push' and behavior:behavior=int(r.get('arm_target_contact_ticks',0))>0 and not motion and len(json.loads((d/'episode.motion.json').read_text())['unique_gripper_commands_rad'])==1
 if cmd=='grasp' and behavior:behavior=not motion and json.loads((d/'episode.motion.json').read_text())['from_hold_onset_through_last_observation']['jaw_frame_max_mm']<=2
 if cmd=='place' and r.get('place_guard_abort'):
  behavior=False;save(d/'release_withdraw_rest.json',dict(guard_abort=r['place_guard_abort'],release_not_executed=True))
 if cmd=='place' and not r.get('place_guard_abort'):
  b={x['entering']:x for x in json.loads((d/'landing_boundaries.json').read_text())['rows']};p=json.loads((d/'prefix_replay.json').read_text());g=np.array(m['declared_goal_xy_m']); rel=b['release'];end=b['terminal_after_rest'];pre=b['place'];held=lambda x:any(c[0] in (4,5) for c in x['jaw_contacts_of_target']);rest=json.loads((d/'episode.motion.json').read_text())['phase']['rest'];checks=dict(prefix_exact=p['bit_exact_all'],frozen_goal=np.array_equal(g,r['goal_xy_m']),face_declared='declared_landing_face' in m,held_through_carry=held(pre) and not pre['target_static_contacts'],at_release=held(rel) and np.linalg.norm(np.array(rel['target_origin_m'][:2])-g)<=.01,cleared=not b['retract']['jaw_contacts_of_target'],table_support=bool(end['target_static_contacts']),rest_without_arm=not end['jaw_contacts_of_target'],rest_settled=__import__('terminal_rest').measure(d)['terminal_path_mm']<=1. and __import__('terminal_rest').measure(d)['terminal_rotation_path_deg']<=1. and end['target_linear_speed_m_s']<=.001);checks={k:bool(v) for k,v in checks.items()};save(d/'release_withdraw_rest.json',checks);behavior=behavior and all(checks.values())
 save(d/'behavior.json',dict(behavior_success=behavior,motion_checked=not motion,view_terminal_test=(d/'terminal.log').exists()))
 rc=run(str(Path(__file__).with_name('replay.py').resolve()),[src],d,'verify.log');assert rc==0,rc
 j=json.loads((d/'episode.verify.json').read_text());e=j['energy_whole'];reasons=[]
 for k in ('static_ok','part_part_ok','system_ok'):
  if not e[k]:reasons.append(k+'=false')
 if j['flagged_100ms_gt_1uJ']:reasons.append('100ms excess >1uJ')
 if any(x>1 for x in j['phase_excess_uJ'].values()):reasons.append('phase excess >1uJ')
 if e['W_proj_max_uJ']>0:reasons.append('positive projection work')
 if not j['bit_exact_all']:reasons.append('replay mismatch')
 if cmd=='grasp' and behavior:
  from hold_support import audit
  ep=json.loads((d/'native_endpoint.json').read_text()) if (d/'native_endpoint.json').is_file() else {};behavior=bool(audit(d,m)['passes'] and ep.get('jaw_links') and not ep['other_body_contacts'])
 if cmd=='place' and behavior:
  from support_suffix import measure
  support=measure(d) if (d/'target_release_support_ledger.json').is_file() else {};behavior=bool(support.get('ticks_with_upward_static_impulse',0)>0 and support.get('mean_static_fraction_of_weight',0)>.95 and support.get('max_abs_nonstatic_force_N',1)<.001)
 save(d/'behavior.json',dict(behavior_success=bool(behavior),motion_checked=not motion,view_terminal_test=(d/'terminal.log').exists(),verified_native_endpoint=(d/'native_endpoint.json').is_file(),finalized=True));tiny=reasons==['static_ok=false'] and e['worst_static_work_uJ']<1 and e['system_excess_uJ']<=0
 return dict(replay_energy_checked=True,bit_exact=j['bit_exact_all'],behavior_success=behavior,review_only=bool(reasons),reasons=reasons,energy_category='sub_microjoule_static_only_system_nonpositive' if tiny else 'original_flags_present' if reasons else 'original_gates_clear',worst_static_work_uJ=e['worst_static_work_uJ'],system_excess_uJ=e['system_excess_uJ'])
def worker(kind):
 # A lane already inside verify/export drains; don't pick up more backlog past cutoff.
 while time.time()<cut:
  queue=[];active=False
  for f in sorted(root.glob('D*/manifest.json')):
   m=json.loads(f.read_text());d=f.parent;active|=m['status']=='generating'
   if m['status']=='recorded' and not (d/f'{kind}.json').exists():queue.append((m,d))
  if not queue:
   if time.time()>cut+30 and not active:break
   time.sleep(5);continue
  # Shorter successful clips first; keep original failures and verify too.
  def order(pair):
   m,d=pair;r=m['result'];success=r.get('pass') or r.get('grasp_pass') or (r.get('picked') and r.get('placed'));return (not success,m['attempt_id'])
  m,d=min(queue,key=order);print(kind,d.name,flush=True)
  try:rc=(export if kind=='images' else verify)(m,d)
  except Exception:rc={'error':traceback.format_exc()}
  save(d/f'{kind}.json',rc|{'finished':now()})
def progress():
 while True:
  rows=[];by={}
  for f in sorted(root.glob('D*/manifest.json')):
   m=json.loads(f.read_text());d=f.parent;e={}
   for name in ('images','behavior','check'):
    p=d/(name+'.json')
    if p.exists():e.update(json.loads(p.read_text()))
   if (d/'pre_action_joints.npz').exists() and not (d/'proprio_layout.json').exists():
    with np.load(d/'pre_action_joints.npz') as z:
     n=len(z['q_rad']);last=int(z['obs_completed_ticks'][-1]);terminal=(d/'terminal_measured_state.npz').exists()
     save(d/'proprio_layout.json',dict(pre_action_state_count=n,pre_action_tick_range_inclusive=[0,n-1],last_camera_completed_tick=last,terminal_post_state_measured=terminal,last_observation_qdot_available=(last<n or terminal),missing_policy='No padding or estimated velocities. Exclude history requiring missing qdot; a terminal post-state, if saved, has no next action.',nominal='episode.npz:cmd',applied_after_ff='pre_action_joints.npz:servo_setpoint_after_ff_rad'))
   if m['status']=='recorded' and m['command']=='place':
    fp=d/'frozen_goal_check.json'
    if not fp.exists():
     with np.load(d/'episode.npz') as z:
      declared=np.fromstring(m['result']['env']['GOAL'],sep=',');executed=z['goal'][:2];final=z['bodies'][-1,m['target'],:2];err=float(np.linalg.norm(final-declared)*1000);shift=float(np.linalg.norm(executed-declared)*1000)
     save(fp,dict(declared_xy_m=declared.tolist(),executed_xy_m=executed.tolist(),last_observed_xy_m=final.tolist(),last_observed_frozen_goal_error_mm=err,declared_goal_shift_mm=shift,original_placed=m['result'].get('placed',False),unchanged_goal=shift<=1e-8,goal_achievement_within_original_10mm=err<=10))
    gc=json.loads(fp.read_text());e['frozen_goal_check']='frozen_goal_check.json'
    if not gc['unchanged_goal'] or not gc['goal_achievement_within_original_10mm']:
     e['behavior_success']=False;e.setdefault('reasons',[]).append('planner retargeted' if not gc['unchanged_goal'] else 'missed original declared goal')
   keys=('seed','attempt_id','part','target','command','status');row={k:m[k] for k in keys};row.update(e);row.update(input_ready=False,trainer_load_test=False,manifest=str(f.relative_to(root)));rows.append(row);c=by.setdefault(m['command'],dict(attempts=0,seeds=set(),recorded=0,behavior_success=0,replay_energy_checked=0,review_only=0,actual_images=0,input_ready=0));c['attempts']+=1;c['seeds'].add(m['seed']);c['recorded']+=m['status']=='recorded'
   for k in ('behavior_success','replay_energy_checked','review_only','actual_images'):c[k]+=bool(e.get(k))
   details=dict(**row,files=sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.endswith('.tmp') and p.name!='evidence.json'),exact_pre_action_q_qdot=(d/'pre_action_joints.npz').exists(),public_command=(d/'public_command.json').exists(),generation_manifest='manifest.json',diagnostic_outcomes='episode.verify.json / episode.motion.json',command_and_control='public_command.json / aligned_controls.npz / pre_action_joints.npz',actual_rgb='external.png.zip / wrist.png.zip' if e.get('actual_images') else None)
   dst=d/'evidence.json'
   if not dst.exists() or json.loads(dst.read_text())!=details:save(dst,details)
  for c in by.values():c['seeds']=sorted(c['seeds']);c['distinct_seeds']=len(c['seeds'])
  save(root/'progress.json',dict(updated=now(),by_command=by,attempts=rows,input_ready_definition='actual trainer loader + valid behavior + exact replay + no unexplained energy flags; parent owns consumer proof',free_disk_gb=round(shutil.disk_usage(root).free/1e9,1)))
  if time.time()>cut and all(x['status']!='generating' and (x['status']!='recorded' or ((root/x['attempt_id']/'images.json').exists() and (root/x['attempt_id']/'check.json').exists())) for x in rows):break
  time.sleep(15)
if __name__=='__main__':raise SystemExit('Use G/lane.py {check,images,progress}; inherited D queue functions are not G workers.')
