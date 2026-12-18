"""One owned worker per stage; report is the only post-generation manifest writer."""
import collections,datetime,json,os,sys,shutil,time,traceback
from pathlib import Path
from shard_c_collect import OUT,HERE,save,sha,calls,cutoff

def stage(row,m,kind):
 src=row/'episode.npz'; env=dict(os.environ,**m['env']); marker=row/f'{kind}.done.json'
 if marker.exists():return False
 cmds=([('verify','s1750_verify.py',src),('motion','s1750_motion.py',src)] if kind=='verify' else [('inputs','shard_c_inputs.py',row)]+([('viewtest','s1750_test_view_end.py',src)] if m['command']=='view' and m['original_behavior_pass'] else [])); ret={}
 if kind=='reference':cmds=[('reference','shard_c_reference.py',row)]
 for key,script,arg in cmds:
  # Interrupted workers leave logs, never replace an old outcome.
  log=row/f'{key}.log'; i=0
  while log.exists():i+=1;log=row/f'{key}.retry{i}.log'
  ret[key]=calls([script,arg],env,log,2700)
 save(marker,ret);return True

def status():
 counts={}; allrows=[]
 for cmd in ('view','grasp','place','push'):
  counts[cmd]=dict(attempts=0,recordings=0,original_behavior_success=0,behavior_success=0,replay_energy_checked=0,bit_exact=0,review_only=0,input_exported=0,input_ready=0,trainer_load_tested=0,distinct_seeds=[],behavior_success_seeds=[],reasons={})
 for f in sorted(OUT.glob('F-*/manifest.json')):
  m=json.loads(f.read_text());row=f.parent;c=counts[m['command']];c['attempts']+=1;c['distinct_seeds'].append(m['seed']);orig=m.get('original_behavior_pass',False);c['original_behavior_success']+=int(orig);c['recordings']+=int(bool(m.get('recording'))); reasons=[]
  if m['status']=='generation_failed':
   log=row/'generation.log';rc=m.get('generation_rc',m.get('plan_rc'));why='generation_timeout' if rc==124 else 'planner_no_recording' if rc==0 else 'generation_process_error';detail=None
   if log.exists():
    lines=log.read_text(errors='replace').splitlines()
    for ln in reversed(lines):
     if ln.startswith('{'):
      try:detail=json.loads(ln).get('status')
      except ValueError:pass
      break
   reason=m.get('preflight_refusal') or (str(detail) if detail else why);reasons+=[reason]
   if m.get('failure_reason')!=reason:m['failure_reason']=reason;save(f,m)
  elif m['status']=='generating':reasons+=['in_flight']
  else:
   v=row/'episode.verify.json'; inp=row/'inputs.receipt.json'; im=row/'inputs.done.json';vis=json.loads(im.read_text()).get('viewtest') if im.exists() else None
   verified=v.exists();export=inp.exists();behavior=orig and (m['command']!='view' or vis==0);review=False
   if m['command']=='grasp' and orig:
    from shard_f_terminal import audit as terminal_audit
    if not terminal_audit(row)['physical_terminal_hold']:behavior=False;review=True;reasons+=['target_not_held_at_terminal_observation']
   if m['command']=='place':
    from shard_c_goal import audit
    frozen=audit(row,m)
    if not frozen['check_pass']:behavior=False;review=True;reasons+=['frozen_destination_place_failed']
    if frozen['internal_retarget']:reasons+=['internal_destination_retarget']
   if not orig:reasons+=['original_negative'];review=True
   if m['command']=='view' and orig and not behavior:reasons+=['awaiting_held_wrist_visibility' if vis is None else 'held_wrist_visibility_gate_failed'];review=vis not in (0,None)
   if not verified:reasons+=['awaiting_replay_or_replay_error']
   else:
    r=json.loads(v.read_text());e=r['energy_whole']; checked=dict(bit_exact=r['bit_exact_all'],system_ok=e['system_ok'],static_ok=e['static_ok'],part_part_ok=e['part_part_ok'],positive_windows=len(r['flagged_100ms_gt_1uJ']));c['replay_energy_checked']+=1;c['bit_exact']+=int(checked['bit_exact']);
    for k in ('bit_exact','system_ok','static_ok','part_part_ok'):
     if not checked[k]:reasons.append(k+'_failed');review=True
    if checked['positive_windows']:reasons+=['flagged_100ms'];review=True
   if not export:reasons+=['awaiting_visual_or_export_error']
   pp=(row/'episode.proprio.npz').exists(); pf=row/'public_command.json'; public=pf.exists() and json.loads(pf.read_text()).get('public_reference_available',False)
   if not pp:reasons+=['awaiting_exact_tick_qdot']
   if not public:reasons+=['public_source_reference_missing_or_occluded']
   ready=export and pp and public and behavior and verified and not review
   assert not (behavior and not orig); c['behavior_success']+=int(behavior); c['input_exported']+=int(export);c['review_only']+=int(review);c['input_ready']+=int(ready)
   if behavior:c['behavior_success_seeds'].append(m['seed'])
   more=dict(actual_images=export,trainer_load_tested=False,behavior_success=behavior,review_only=review,reasons=reasons,artifact_paths=[x.name for x in sorted(row.iterdir()) if x.is_file() and not x.name.endswith('.tmp')],measured_tick_proprio=pp,public_reference_available=public,input_ready=ready)
   if verified:more['checks']=checked
   if m.get('post')!=more:m['post']=more;m['actual_images']=export;save(f,m)
  for r in reasons:c['reasons'][r]=c['reasons'].get(r,0)+1
  allrows.append(str(f.relative_to(OUT)))
 for c in counts.values():
  for k in ('distinct_seeds','behavior_success_seeds'):c[k]=sorted(set(c[k]))
 save(OUT/'progress.json',dict(updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),cutoff='2026-12-18T15:00:00Z',counts=counts,attempt_manifests=allrows,input_ready_definition='input export round-trip plus successful behavior, exact replay and no unresolved energy flags; distinct from trainer acceptance',trainer_load_note='Production trainer not tested. See inputs and supervision NPZ schema.',disk_free_GiB=round(shutil.disk_usage(OUT).free/2**30,1)))
if __name__=='__main__':
 kind=sys.argv[1]; print('stage',kind,flush=True)
 while True:
  try:
   if kind=='status':status();time.sleep(20)
   else:
    if time.time()>=cutoff:break # after cutoff only allow already-issued checks to finish
    jobs=[]
    for f in sorted(OUT.glob('F-*/manifest.json')):
     m=json.loads(f.read_text());d=f.parent
     if kind=='verify' and (d/'priority-verify.log').exists() and not (d/'priority-verify.done.json').exists():continue
     if m.get('recording') and not (d/f'{kind}.done.json').exists():jobs.append((d,m))
    # Favor first coverage across commands, then successes, FIFO; retain all negatives.
    done=collections.Counter(json.loads((x.parent/'manifest.json').read_text())['command'] for x in OUT.glob(f'F-*/{kind}.done.json'));jobs.sort(key=lambda j:(min(done[j[1]['command']],2),not j[1]['original_behavior_pass'],j[0].name));
    if jobs:
     d,m=jobs[0];print(d.name,flush=True);stage(d,m,kind)
    else:
     if time.time()>cutoff+1200:break
     time.sleep(8)
  except Exception:traceback.print_exc();time.sleep(6)
