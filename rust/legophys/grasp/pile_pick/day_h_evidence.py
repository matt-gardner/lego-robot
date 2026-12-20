"""One no-render replay/evidence worker. The original never changes. Finite per invocation."""
from datetime import datetime, timezone
from pathlib import Path
import collections, json, os, shutil, sys, time
import numpy as np
import shard_c_collect as c
from shard_c_goal import audit as goal_audit
from shard_e_secure import qualified
from shard_c_jaw_audit import audit as jaw_audit
read=lambda f:json.loads(f.read_text())

def prepare(d,m):
 import fcntl
 with (d/'.prepare.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if (d/'prepared.json').exists():return
  _prepare(d,m);c.save(d/'prepared.json',dict(recording_sha256=m['recording_sha256']))

def _prepare(d,m):
 src=d/'episode.npz';assert c.sha(src)==m['recording_sha256'];cad=c.D/'lego-canonical/pieces/source/ldraw/parts'
 with np.load(src) as z:
  tick=np.rint(z['t']/.002).astype(int);ph=z['tick_phase'];bounds=np.r_[0,np.flatnonzero(ph[:-1]!=ph[1:])+1,len(ph)];T=m['target_index'];p=Path(m['pile']);pj=read(p/'pile.json');pieces={}
  for r in pj['plan']:
   part=r['part_id'];f=cad/(part+'.dat');pieces[part]=dict(file=str(f),sha256=c.sha(f)) if f.exists() else None
  assert len(z['cmd'])==len(ph) and tick[-1]<=len(ph) and len(z['bodies'])==len(tick)
  tm=dict(dt_s=.002,recording_sha256=m['recording_sha256'],observation_times_s=z['t'].tolist(),observation_native_ticks=tick.tolist(),phase_spans=[dict(phase=str(ph[b]),first_tick=int(b),end_tick_exclusive=int(e),first_s=b*.002,end_s=e*.002) for b,e in zip(bounds[:-1],bounds[1:])],note='Original full native actions retained, including all settle/hold/rest evidence. Phase spans are metadata, not permission to drop proof.')
  c.save(d/'phase_time.json',tm);c.save(d/'render_refs.json',dict(recording_sha256=m['recording_sha256'],ground_truth_only=True,camera=read(d/'frozen_command_source.json'),accepted_list_sha256=m['accepted_list_sha256'],pile_file=str(p/'pile.json'),plan_order=[r['part_id'] for r in pj['plan']],cad_by_original_id=pieces,source_body_poses='episode.npz:bodies[0]',source_target_xyz_wxyz=z['bodies'][0,T].tolist(),terminal_target_xyz_wxyz=z['bodies'][-1,T].tolist(),source_joint_q='episode.npz:q[0]',target_index=T,target_part=m['target_part'],source_image_available=False,visibility_verified=False))
 if m['command'] in ('grasp','place'):jaw_audit(d)
 if m['command']=='grasp' and m['original_behavior_pass']:qualified(d)
 if m['command']=='place':goal_audit(d,m)

def index():
 keys=['attempts','recordings','original_behavior_success','behavior_success','replay_energy_checked','bit_exact','review_only','input_ready','trainer_load_tested'];counts={k:dict(**dict.fromkeys(keys,0),distinct_seeds=[],behavior_success_seeds=[],reasons={}) for k in ('view','grasp','place','push')};rows=[]
 for f in sorted(c.OUT.glob('J-placeonly-*/manifest.json')):
  d=f.parent;m=read(f);cmd=m['command'];x=counts[cmd];x['attempts']+=1;x['distinct_seeds'].append(m['seed']);orig=bool(m.get('original_behavior_pass'));x['recordings']+=int(bool(m.get('recording')));x['original_behavior_success']+=int(orig);reasons=[];good=False;v=d/'episode.verify.json';energy=None
  if not m.get('recording'):reasons.append(m.get('preflight_refusal',m.get('failure_reason',m['status'])))
  else:
   if not orig:reasons.append('original_negative')
   elif cmd=='view':
    g=d/'held_view_geometry_id.json'
    if g.exists():
     check=read(g);assert check['recording_sha256']==m['recording_sha256'];good=bool(check['passed'] and v.exists())
     if not check['passed']:reasons.append('held_wrist_target_pixel_gate_failed')
    else:reasons.append('awaiting_named_target_wrist_image_validation')
   elif cmd=='grasp' and (d/'secure_hold_check.json').exists():good=qualified(d)['physical_hold_check_pass']
   elif cmd=='place' and (d/'frozen_goal_check.json').exists():
    g=read(d/'frozen_goal_check.json');sr=read(d/'suffix_result.json');v3=sr.get('place_grade_rule') in ('H-place-v3-postwithdrawal-stable-support','H-place-v4-postwithdrawal-signed-support');release_ok=(sr['postwithdrawal_endpoint']['passed'] if v3 else sr['release_check']['outcome']=='clear');good=g['check_pass'] and sr['frozen_face_terminal_tilt_deg']<=5 and release_ok and read(d/'prefix_exact.json')['all_pose_joint_link_comparisons_exact'] and qualified(c.OUT/m['secure_grasp_prefix'])['physical_hold_check_pass']
   elif cmd=='push' and (d/'push_rule_comparison.json').exists():good=read(d/'push_rule_comparison.json')['common_outcome_with_confirmed_named_contact_no_grasp']
   if orig and not good and cmd!='view':reasons.append('pending_or_failed_physical_proof')
   if v.exists():
    rr=read(v);e=rr['energy_whole'];energy={k:e[k] for k in ('system_ok','static_ok','part_part_ok','system_excess_uJ','worst_static_work_uJ')};energy.update(positive_windows=len(rr['flagged_100ms_gt_1uJ']),max_window=rr['max_window']);x['replay_energy_checked']+=1;x['bit_exact']+=int(rr['bit_exact_all']);
    if not rr['bit_exact_all']:reasons.append('replay_mismatch');good=False
    if not all(e[k] for k in ('system_ok','static_ok','part_part_ok')) or energy['positive_windows']:reasons.append('review_energy_separately')
   else:reasons.append('awaiting_exact_replay_energy');good=False
   if good and cmd in ('grasp','place'):
    srcrow=d if cmd=='grasp' else c.OUT/m['secure_grasp_prefix'];nd=srcrow/'native_diagnostics.json'
    held=read(nd) if nd.exists() else {};ep=held.get('terminal',{});held_ok=held.get('bit_exact') and ep.get('jaw_links') and not ep['other_part_or_static_contacts']
    if not held_ok:good=False;reasons.append('pending_or_failed_exact_terminal_held_contact')
    if cmd=='place':
     diag=d/'native_diagnostics.json';support=read(diag) if diag.exists() else {};ok=(sr['postwithdrawal_endpoint']['passed'] if v3 else support.get('bit_exact') and not support['terminal']['jaw_links'] and (support.get('mean_upward_static_weight_fraction') or 0)>0)
     if not ok:good=False;reasons.append('pending_or_failed_post_withdrawal_support')
   if good:x['behavior_success']+=1;x['behavior_success_seeds'].append(m['seed'])
   x['review_only']+=int(bool(reasons))
  for r in reasons:x['reasons'][r]=x['reasons'].get(r,0)+1
  rows.append(dict(id=m['id'],seed=m['seed'],command=cmd,target_index=m['target_index'],target_part=m['target_part'],manifest=str(f.relative_to(c.OUT)),recording_sha256=m.get('recording_sha256'),original_behavior_pass=m.get('original_behavior_pass'),behavior_success=good,replay_energy_checked=v.exists(),energy=energy,reasons=reasons))
 for x in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):x[k]=sorted(set(x[k]))
 c.save(c.OUT/'progress.json',dict(updated=datetime.now(timezone.utc).isoformat(),counts=counts,attempt_manifests=[r['manifest'] for r in rows],rows=rows,disk_free_GiB=round(shutil.disk_usage(c.OUT).free/2**30,1),note='Energy flags never erase original command behavior; physical qualification and trainer admission are separate. No rendering, no trainer testing.'))

def process(d,m):
 prepare(d,m);env=dict(os.environ,**m['env']);src=d/'episode.npz';index()
 def run(script,arg,stage):
  log=d/(stage+'.log');rc=c.calls([script,arg],env,log,5400);assert rc==0,(script,rc,log)
 # The operator stopped the old 1962 verifier mid-pass. Resume only this pinned
 # partial record, without rewriting finished motion/applied artifacts or its log.
 interrupted=(d.name=='H-c001-1962-push' and m['recording_sha256']=='c023842b6816e830e40de16b8752c1e122f58b971fa3a66a7e42e4ee3fbd9e55' and (d/'verify.log').exists() and not (d/'episode.verify.json').exists())
 if interrupted:
  assert c.sha(src)==read(d/'prepared.json')['recording_sha256']==m['recording_sha256'] and read(d/'motion.done.json')['motion']==0 and (d/'episode.motion.json').is_file()
  with np.load(d/'episode.applied.npz') as prev:assert prev['applied_joint_setpoints_rad'].shape==(m['controls'],6) and np.isfinite(prev['applied_joint_setpoints_rad']).all()
  run('shard_b_verify.py',src,'verify-resume-001')
 else:
  run('s1750_motion.py',src,'motion');c.save(d/'motion.done.json',dict(motion=0));run('shard_c_applied.py',d,'applied');run('shard_b_verify.py',src,'verify')
 if m['command']=='push':run('shard_b_push_audit.py',d,'push_audit')
 if read(d/'episode.verify.json')['bit_exact_all']:
  with np.load(d/'episode.proprio.npz') as p,np.load(d/'episode.applied.npz') as a:
   q=p['joint_q_rad'];dq=p['joint_qdot_rad_s'];prev=p['previous_control_index'];ap=a['applied_joint_setpoints_rad'];assert np.array_equal(prev,np.arange(len(q))-1) and len(q)==len(ap)+1 and np.isfinite(dq).all();np.savez_compressed(d/'native_causal.npz',joint_q_rad=q,joint_qdot_rad_s=dq,previous_applied_joint_setpoints_rad=np.vstack([np.zeros((1,6)),ap]),has_previous_applied=prev>=0,previous_control_index=prev,obs_to_tick=p['obs_to_tick'],dt_s=p['dt_s'])
 c.save(d/'evidence.done.json',dict(recording_sha256=m['recording_sha256'],exact=read(d/'episode.verify.json')['bit_exact_all'],trainer_tested=False));index()

if __name__=='__main__':
 if sys.argv[1]=='index':index();sys.exit()
 if sys.argv[1]=='watch':
  while time.time()<c.cutoff:
   for f in c.OUT.glob('H-*/manifest.json'):
    m=read(f);d=f.parent
    if m.get('recording') and not (d/'render_refs.json').exists():prepare(d,m)
    if m.get('recording') and m['command']=='view' and m.get('original_behavior_pass') and not (d/'held_view_geometry_id.json').exists() and not (d/'held_view_audit.log').exists():
     # Bounded ID-only CPU endpoint audit independent of replay or energy. A failed subprocess leaves a log; never silently rerun it.
     env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',LP_NUM_THREADS='1',NO_BOX='1',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',EGL_PLATFORM='surfaceless');rc=c.calls(['day_h_view_mask.py',d.name],env,d/'held_view_audit.log',150);c.save(d/'held_view_audit_exit.json',dict(returncode=rc))
   index();time.sleep(30)
  sys.exit()
 limit=int(sys.argv[1]);done=0
 while time.time()<c.cutoff and done<limit:
  index();todo=[]
  ledger=c.OUT/'validation_forward_ledger.json';prospective={x['id'] for x in read(ledger)['packets']} if ledger.is_file() else set()
  central=c.OUT.parents[1]/'validation-next20-20261218/manifest.json';cohort=read(central) if central.is_file() else {};selected={r['recording_sha256'] for r in cohort.get('entries',[])}
  if cohort.get('complete'):prospective.clear()  # No preference for unselected packets from retired intake.
  # Private PLACE acquisitions receive exact evidence but are outside the H-* quota index.
  for f in [*c.OUT.glob('J-placeonly-*/manifest.json'),*c.OUT.glob('Jprep-place-*/manifest.json')]:
   m=read(f);d=f.parent
   if m.get('recording') and not (d/'evidence.done.json').exists():todo.append((m['recording_sha256'] not in selected,d.name not in prospective,not m['original_behavior_pass'],m['started_utc'],d,m))
  if not todo:time.sleep(10);continue
  *_,d,m=min(todo);print(d.name,flush=True);process(d,m);done+=1
