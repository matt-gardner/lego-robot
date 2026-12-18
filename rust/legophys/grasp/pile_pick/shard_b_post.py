"""Independent B stage lanes. No trainer and no policy access to private measurements."""
import collections,datetime,os,json,sys,time,traceback,shutil
import numpy as np
import shard_c_collect as c
assert c.OUT.name=='E'
from shard_c_post import stage
from shard_c_jaw_audit import audit as jaw_audit
from shard_c_goal import audit as goal_audit
O=c.OUT

def read(f,default=None):return json.loads(f.read_text()) if f.exists() else default

def causal(d):
 p=np.load(d/'episode.proprio.npz');a=np.load(d/'episode.applied.npz');t=p['obs_to_tick'];prev=a['previous_applied_control_index'][t];valid=prev>=0;assert np.array_equal(prev,t-1) and not valid[0] and valid[1:].all();hist=np.zeros((len(t),6));hist[valid]=a['applied_joint_setpoints_rad'][prev[valid]];dst=d/'causal_history.npz';np.savez_compressed(dst,q=p['joint_q_rad'][t],qdot=p['joint_qdot_rad_s'][t],previous_applied_setpoint=hist,previous_control_valid=valid,obs_to_tick=t)
 with np.load(dst) as x,np.load(d/'inputs.npz') as y:assert np.array_equal(x['q'],y['joints_rad']) and np.isfinite(x['qdot']).all()

def status():
 keys=['attempts','failures','recordings','original_behavior_success','behavior_success','replay_energy_checked','bit_exact','review_only','input_exported','input_ready','trainer_load_tested'];counts={k:dict(**dict.fromkeys(keys,0),distinct_seeds=[],behavior_success_seeds=[],reasons={}) for k in ('view','grasp','place','push')};paths=[]
 for f in sorted(O.glob('E-*/manifest.json')):
  m=read(f);d=f.parent;cmd=m['command'];x=counts[cmd];x['attempts']+=1;x['distinct_seeds'].append(m['seed']);paths.append(str(f.relative_to(O)));orig=m.get('original_behavior_pass',False);rec=bool(m.get('recording'));x['recordings']+=int(rec);x['original_behavior_success']+=int(orig);reasons=[]
  if not rec:
   reason='generating' if m['status']=='generating' else m.get('failure_reason') or m.get('preflight_refusal') or 'no_recording'; x['failures']+=int(m['status']=='generation_failed');reasons.append(reason)
  else:
   v=read(d/'episode.verify.json');inputs=read(d/'inputs.done.json',{});ref=read(d/'public_command.json',{});rr=read(d/'inputs.receipt.json',{});motion=read(d/'episode.motion.json',{});export=bool(rr.get('aligned_load_verified'));behavior=orig;review=not orig;checked={};
   if not orig:reasons.append('original_negative');x['failures']+=1
   if cmd=='view':behavior=orig and inputs.get('viewtest')==0
   if cmd in ('grasp','place') and orig:
    from shard_e_secure import qualified as secure_check
    source=d if cmd=='grasp' else O/m['secure_grasp_prefix'];held=secure_check(source);behavior=bool(held['physical_hold_check_pass'] and (motion.get('from_hold_onset_through_last_observation') if cmd=='grasp' else goal_audit(d,m)['check_pass']));
    if not held['physical_hold_check_pass']:reasons.append('terminal_named_jaw_or_off_support_unproven')
   if cmd=='push':
    auditfile=d/'push_rule_comparison.json';pa=read(auditfile,{});
    if motion and (d/'motion.done.json').exists() and (not pa or (v and pa.get('exact_replay_contact_summary') is None)):
     import subprocess
     subprocess.run([sys.executable,str(c.HERE/'shard_b_push_audit.py'),str(d)],cwd=c.HERE,check=True);pa=read(auditfile,{})
    behavior=bool(orig and v and v['bit_exact_all'] and pa.get('common_outcome_with_confirmed_named_contact_no_grasp'));
   if orig and not behavior:reasons.append('pending_or_failed_physical_check');review=bool(v and inputs)
   if v:
    e=v['energy_whole'];checked=dict(bit_exact=v['bit_exact_all'],system_ok=e['system_ok'],static_ok=e['static_ok'],part_part_ok=e['part_part_ok'],positive_windows=len(v['flagged_100ms_gt_1uJ']));x['replay_energy_checked']+=1;x['bit_exact']+=int(checked['bit_exact']);
    for k in ('bit_exact','system_ok','static_ok','part_part_ok'):
     if not checked[k]:review=True;reasons.append(k+'_failed')
    if checked['positive_windows']:review=True;reasons.append('flagged_100ms')
   else:reasons.append('awaiting_exact_replay_energy')
   if not export:reasons.append('awaiting_visual_export')
   public=bool(ref.get('public_reference_available'))
   if not public:reasons.append('public_reference_missing_or_occluded')
   if export and (d/'episode.proprio.npz').exists() and (d/'episode.applied.npz').exists() and not (d/'causal_history.npz').exists():causal(d)
   hist=(d/'causal_history.npz').exists();ready=False;x['review_only']+=int(review);x['input_exported']+=int(export);x['input_ready']+=int(ready);x['behavior_success']+=int(behavior);
   if behavior:x['behavior_success_seeds'].append(m['seed'])
   post=dict(behavior_success=behavior,replay_energy_checked=bool(v),checks=checked,actual_images=export,public_reference_available=public,causal_history=hist,review_only=review,input_exported=export,input_ready=ready,trainer_load_tested=False,reasons=reasons,artifact_paths=[y.name for y in sorted(d.iterdir()) if y.is_file() and not y.name.endswith('.tmp')]);
   if post!=m.get('post'):m.update(post=post,actual_images=export);c.save(f,m)
  for r in reasons:x['reasons'][r]=x['reasons'].get(r,0)+1
 for x in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):x[k]=sorted(set(x[k]))
 c.save(O/'progress.json',dict(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),cutoff='2026-12-18T15:00:00Z',counts=counts,attempt_manifests=paths,disk_free_GiB=round(shutil.disk_usage(O).free/2**30,1),trainer_load_note='Production trainer not tested. No energy gate exceptions.'))

def run(kind):
 while time.time()<c.cutoff+(2700 if kind=='status' else 0):
  try:
   if kind=='status':status();time.sleep(20);continue
   todo=[];done=collections.Counter();
   for f in O.glob('E-*/manifest.json'):
    m=read(f);d=f.parent
    if not m.get('recording'):continue
    if (d/f'{kind}.done.json').exists():done[m['command']]+=1;continue
    todo.append((d,m))
   if not todo:time.sleep(6);continue
   todo.sort(key=lambda t:(not t[1]['original_behavior_pass'],done[t[1]['command']],t[0].name));d,m=todo[0];print(kind,d.name,flush=True)
   if kind=='verify':
    env=dict(os.environ,**m['env']);v=c.calls(['shard_b_verify.py',d/'episode.npz'],env,d/'verify.log',3600);c.save(d/'verify.done.json',dict(verify=v))
   elif kind=='motion':
    mo=c.calls(['s1750_motion.py',d/'episode.npz'],dict(os.environ,**m['env']),d/'motion.log',300);
    if m['command'] in ('grasp','place'):jaw_audit(d)
    c.save(d/'motion.done.json',dict(motion=mo))
   else:stage(d,m,kind)
  except Exception:traceback.print_exc();time.sleep(10)
if __name__=='__main__':run(sys.argv[1])
