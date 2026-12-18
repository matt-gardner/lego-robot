"""One observation lane, one exact checking lane; drain everything started before cutoff."""
from post import verify,export
from collect import *
def read(p):return json.loads(p.read_text()) if p.is_file() else {}
def done(m):return m['status'] in ('recorded','no_recording','probe_timeout','held_no_landing','held_place_error')
def orig(m):
 r=m.get('result',{});c=m['command'];return bool(r.get('pass') if c in ('push','view') else r.get('grasp_pass') if c=='grasp' else r.get('picked') and r.get('placed'))
def report(rows):
 allrows=[];counts={c:dict(attempts=0,recordings=0,original_behavior_success=0,behavior_success=0,replay_energy_checked=0,bit_exact=0,review_only=0,input_exported=0,grounded=0,input_ready=0,trainer_load_tested=0,distinct_seeds=[],behavior_success_seeds=[]) for c in ('view','grasp','place','push')}
 for d,m in rows:
  im=read(d/'images.json');ch=read(d/'check.json');b=read(d/'behavior.json');ground=(d/'public_command.json').is_file();reasons=[];c=counts[m['command']];success=b.get('behavior_success',False);reasons+=ch.get('reasons',[])
  if m['command']=='grasp' and success:
   from hold_support import audit
   support=audit(d,m)
   if not support['passes']:success=False;reasons+=['terminal_grasp_support_or_named_jaw_not_proven']
  if b and not success:reasons+=['behavior_not_confirmed']
  if im.get('actual_images') and not ground:reasons+=['no_grounded_public_command']
  for key,val in [('images',im),('check',ch)]:
   if 'error' in val:reasons.append(key+'_error')
  if done(m) and m['status']!='recorded':reasons.append(m['status'])
  if ch.get('bit_exact') and d.joinpath('pre_action_joints.npz').exists() and d.joinpath('terminal_measured_state.npz').exists() and not d.joinpath('causal_history.npz').exists():
   with np.load(d/'pre_action_joints.npz') as z,np.load(d/'terminal_measured_state.npz') as f:
    ticks=z['obs_completed_ticks'];q=np.r_[z['q_rad'],f['q_rad'][None]];v=np.r_[z['qdot_rad_s'],f['qdot_rad_s'][None]];applied=z['servo_setpoint_after_ff_rad'];prior=np.zeros((len(ticks),applied.shape[1]));ok=ticks>0;prior[ok]=applied[ticks[ok]-1];dst=d/'causal_history.tmp.npz';np.savez_compressed(dst,completed_ticks=ticks,measured_q_rad=q[ticks],measured_qdot_rad_s=v[ticks],prior_applied_mask=ok,prior_applied_servo_rad=prior,prior_applied_tick=ticks-1);dst.replace(d/'causal_history.npz')
  row=dict(id=d.name,manifest=str((d/'manifest.json').relative_to(root)),seed=m['seed'],command=m['command'],target=m['target'],part=m['part'],split_group=m['split_group'],status=m['status'],original_behavior_success=orig(m),behavior_success=success,replay_energy_checked=ch.get('replay_energy_checked',False),bit_exact=ch.get('bit_exact',False),input_exported=im.get('actual_images',False),grounded=ground,causal_history=(d/'causal_history.npz').exists(),review_only=bool(reasons),reasons=reasons,input_ready=False,trainer_load_tested=False,check_stage=ch.get('stage_status') or ('completed' if ch.get('finished') else 'running_or_waiting'),images_stage=im.get('stage_status') or ('completed' if im.get('finished') else 'running_or_waiting'),check_finished=ch.get('finished'),images_finished=im.get('finished'));allrows.append(row);c['attempts']+=1;c['recordings']+=m['status']=='recorded';c['distinct_seeds'].append(m['seed']);
  if success:c['behavior_success_seeds'].append(m['seed'])
  for k in ('original_behavior_success','behavior_success','replay_energy_checked','bit_exact','review_only','input_exported','grounded'):c[k]+=int(row[k])
 for c in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):c[k]=sorted(set(c[k]))
 pilot=[(d,m) for d,m in rows if d.name.startswith('Gcompact-')];secure=[m for d,m in pilot if m['command']=='grasp' and read(d/'terminal_hold_geometry_v2.json').get('passes') and read(d/'episode.motion.json').get('from_hold_onset_through_last_observation',{}).get('jaw_frame_max_mm',100)<=2 and m.get('result',{}).get('grasp_pass')];place=[(d,m) for d,m in pilot if m['command']=='place'];pilot_counts=dict(distinct_fresh_grasp_targets=sum(m['command']=='grasp' for _,m in pilot),secure_grasps=len(secure),place_attempts=len(place),landings_found=sum(bool(m.get('declared_goal_xy_m')) for _,m in place),lost_during_carry=sum(m.get('held_outcome')=='lost_during_transport' for _,m in place),release_or_rest_miss=sum(m.get('held_outcome')=='release_or_rest_miss' for _,m in place),original_placed=sum(bool(m.get('result',{}).get('placed')) for _,m in place),confirmed_placed=sum(bool(read(d/'behavior.json').get('behavior_success')) for d,m in place),ids=[m['attempt_id'] for _,m in pilot]);save(root/'progress.json',dict(updated=now(),supplemental_behavior=read(root/'supplemental_behavior_index.json'),place_pilot=pilot_counts,cutoff='2026-12-18T15:00:00Z',counts=counts,attempt_manifests=allrows,disk_free_GiB=round(shutil.disk_usage(root).free/2**30,1),trainer_admission='not tested; do not infer from behavior, RGB or replay'))
def main(kind):
 while True:
  rows=[(f.parent,read(f)) for f in sorted(root.glob('G*/manifest.json'))];active=any(not done(m) for _,m in rows);jobs=[(d,m) for d,m in rows if m['status']=='recorded' and not (d/f'{kind}.json').exists()] if kind!='progress' else [];finish=time.time()>cut+40 and not active
  if kind=='progress':
   report(rows)
   if finish and all((d/'images.json').exists() and (d/'check.json').exists() for d,m in rows if m['status']=='recorded'):break
  elif jobs:
   d,m=min(jobs,key=lambda p:(not orig(p[1]),p[0].name));print(kind,d.name,flush=True)
   try:ret=(verify if kind=='check' else export)(m,d)
   except Exception:ret={'error':traceback.format_exc()};print(ret,flush=True)
   save(d/f'{kind}.json',ret|{'finished':now()});continue
  elif finish:break
  time.sleep(8)
if __name__=='__main__':main(sys.argv[1])
