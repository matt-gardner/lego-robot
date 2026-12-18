"""Freeze an immutable cutoff index with exact per-check evidence; no generation, checking or admission."""
import collections,datetime,json,os,sys,time
from pathlib import Path
from shard_c_collect import OUT,cutoff,sha

def utc(t):return datetime.datetime.fromtimestamp(t,datetime.timezone.utc).isoformat()
def capture(limit,fn):
 observed=time.time();counts=collections.defaultdict(collections.Counter);rows=[];live=collections.defaultdict(set)
 for exe in Path('/proc').glob('[0-9]*/cmdline'):
  try:args=[x.decode(errors='replace') for x in exe.read_bytes().split(b'\0') if x]
  except OSError:continue
  if not args:continue
  stage=next((k for k,s in [('replay','s1750_verify.py'),('images','shard_c_inputs.py'),('public_reference','shard_c_reference.py'),('wrist_view_test','s1750_test_view_end.py'),('generation','dense_run.py'),('generation','shard_c_grasp_first.py')] if any(Path(x).name==s for x in args)),None)
  if stage:
   ro=[x for x in args if x.startswith(str(OUT)+'/F-')];
   if ro:live[Path(ro[-1]).relative_to(OUT).parts[0]].add(stage)
 for path in sorted(OUT.glob('F-*/manifest.json')):
  row=path.parent;m=json.loads(path.read_text());sid=m['id'];cmd=m['command'];c=counts[cmd];c['attempts']+=1
  if datetime.datetime.fromisoformat(m['started_utc']).timestamp()>limit:raise RuntimeError('postcutoff attempt '+sid)
  def present(name):
   f=row/name;return f.exists() and f.stat().st_mtime<=limit
  def read(name):return json.loads((row/name).read_text()) if present(name) else None
  recorded=bool(m.get('recording') and present('episode.npz'));orig=m.get('original_behavior_pass') if recorded else None;vr=read('episode.verify.json');im=read('inputs.receipt.json');pub=read('public_command.json');ind=read('inputs.done.json') or {};state='not_applicable_no_recording' if not recorded else 'pending'
  def stag(ch,success,file,done=None,fail_key=None):
   if success:return 'completed'
   if done and read(done) and read(done).get(fail_key,0)!=0:return 'failed'
   return 'running' if ch in live[sid] else state
  re=stag('replay',vr is not None,'episode.verify.json','verify.done.json','verify');image=stag('images',im is not None,'inputs.receipt.json','inputs.done.json','inputs');ground=stag('public_reference',pub is not None,'public_command.json','reference.done.json','reference');endpoint=None
  if orig:
   if cmd=='view':endpoint=ind.get('viewtest')==0
   elif cmd=='grasp':endpoint=(read('terminal_grasp_v3.json') or {}).get('physical_terminal_hold',False)
   elif cmd=='place':endpoint=(read('frozen_goal_check.json') or {}).get('check_pass',False)
   else:endpoint=True
  elif orig is False:endpoint=False
  checks=None
  if vr:
   e=vr['energy_whole'];checks=dict(bit_exact=vr['bit_exact_all'],system_ok=e['system_ok'],static_ok=e['static_ok'],part_part_ok=e['part_part_ok'],flagged_100ms=len(vr['flagged_100ms_gt_1uJ']))
  clean=bool(checks and all(checks[k] for k in ('bit_exact','system_ok','static_ok','part_part_ok')) and not checks['flagged_100ms']);ready=bool(endpoint and clean and im and pub and pub.get('public_reference_available') and present('episode.proprio.npz') and present('episode.applied.npz'))
  c['recordings']+=int(recorded);c['original_behavior_pass']+=int(bool(orig));c['behavior_success']+=int(bool(endpoint));c['replay_energy_checked']+=int(bool(vr));c['images_exported']+=int(bool(im));c['input_ready']+=int(ready)
  reason=m.get('preflight_refusal') or m.get('failure_reason');px=m.get('physics_ticks');source=m.get('secure_grasp_prefix')
  if not recorded and source and px==0 and m.get('secure_grasps_tried')==0:
   srep=OUT/source/'terminal_grasp_v3.json'
   if srep.exists() and not json.loads(srep.read_text()).get('physical_terminal_hold'):reason='source_not_certified_off_support_before_suffix'
  if not recorded and present('edge_plan.json') and m['status']=='generation_failed' and m.get('generation_rc')==0:px=0
  rows.append(dict(id=sid,physics_ticks_if_known=px,seed=m['seed'],command=cmd,target=m.get('target_part'),target_instance=m.get('target_index'),split=m.get('split'),split_group=m['split_group'],started_utc=m['started_utc'],manifest_rel=str(path.relative_to(OUT)),generation='recorded' if recorded else ('running' if 'generation' in live[sid] else m['status']),failure_reason=reason,original_behavior_pass=orig,confirmed_behavior=endpoint,recording=str((row/'episode.npz').relative_to(OUT)) if recorded else None,recording_sha256=m.get('recording_sha256') if recorded else None,prefix=m.get('secure_grasp_prefix'),prefix_sha256=m.get('prefix_sha256'),checks=dict(exact_replay=re,energy=re,wrist_images=image,public_reference=ground,view_endpoint_test=('completed' if ind.get('viewtest')==0 else 'failed' if ind.get('viewtest') is not None else 'running' if 'wrist_view_test' in live[sid] else state) if cmd=='view' and orig else 'not_applicable'),results=checks,grounded=pub.get('public_reference_available') if pub else None,input_ready=ready))
 data=dict(schema='f-cutoff-checkpoint-v1',as_of_utc=utc(limit),captured_utc=utc(observed),generation_cutoff_utc=utc(cutoff),source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),runtime_identity_sha256=sha(OUT/'runtime_identity.json'),counts=counts,attempts=rows,training_admitted=0,note='Receipt timestamps are bounded by as_of_utc. Running marks a matching active worker, pending denotes work without a completion receipt; unstarted postcutoff work is not dispatched. Candidate screens excluded. No C pickup reused.')
 dest=OUT/fn;tmp=dest.with_suffix('.tmp');assert not dest.exists();tmp.write_text(json.dumps(data,indent=2)+'\n');os.link(tmp,dest);tmp.unlink();print(fn,len(rows),data['as_of_utc'],flush=True)
if __name__=='__main__':
 if '--at-cutoff' in sys.argv:
  while time.time()<cutoff:time.sleep(min(20,max(0.,cutoff-time.time())))
  capture(cutoff,'cutoff_snapshot_150000Z.json')
 else:
  n=time.time();capture(n,'checkpoint_'+datetime.datetime.fromtimestamp(n,datetime.timezone.utc).strftime('%H%M%SZ')+'.json')
