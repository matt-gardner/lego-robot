"""Freeze a compact consumer/physics index. Do not copy simulator diagnostics into actor inputs."""
from collect import *
import collections
allow=lambda p: json.loads(p.read_text()) if p.is_file() else {}
def freeze():
 tag=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');dest=root/'checkpoints'/tag;dest.mkdir(parents=True,exist_ok=False);rows=[];counts=collections.Counter();verify='--verify' in sys.argv
 for f in sorted(root.glob('D*/manifest.json')):
  m=allow(f);d=f.parent;v=allow(d/'episode.verify.json');ee=v.get('energy_whole',{});c=allow(d/'check.json');im=allow(d/'images.json');b=allow(d/'behavior.json');gc=allow(d/'frozen_goal_check.json');r=m.get('result',{});cmd=m['command'];orig=bool(r.get('grasp_pass') if cmd=='grasp' else r.get('picked') and r.get('placed') if cmd=='place' else r.get('pass')) if r else None;bs=b.get('behavior_success');
  if gc and (not gc['unchanged_goal'] or not gc['goal_achievement_within_original_10mm']):bs=False
  available=sorted(p.name for p in d.iterdir() if p.is_file() and not p.name.endswith('.tmp'));paths={k:str((d/k).relative_to(root)) for k in ('manifest.json','episode.npz','landing_plan.json','landing_boundaries.json','prefix_replay.json','named_motion.json','idle_counterfactual.json','camera.json','aligned_controls.npz','pre_action_joints.npz','terminal_measured_state.npz','proprio_layout.json','external.png.zip','wrist.png.zip','public_command.json','label_receipt.json','images.json','episode.mp4','episode.verify.json','episode.motion.json','behavior.json','frozen_goal_check.json','component_windows.json','check.json') if k in available};hashes={p:h for p,h in im.get('assets',{}).items()};
  if m.get('recording_sha256'):hashes['episode.npz']=m['recording_sha256']
  for k in ('manifest.json','episode.verify.json','public_command.json','pre_action_joints.npz','terminal_measured_state.npz','component_windows.json'):
   if k in paths:hashes[k]=sha(d/k)
  if verify:
   for k,h in hashes.items():assert sha(d/k)==h,(d.name,k,h)
  flags=list(c.get('reasons',[]));row=dict(id=d.name,seed=m['seed'],command=cmd,target=m['target'],part=m['part'],split=m['split'],split_group=m['split_group'],status=m['status'],held_outcome=m.get('held_outcome'),prefix_source_sha256=m.get('prefix_sha256'),prefix_ticks=m.get('prefix_ticks'),original_behavior_pass=orig,behavior_success=bs,declared_goal=r.get('env',{}).get('GOAL'),executed_goal_shift_mm=gc.get('declared_goal_shift_mm'),frozen_goal_error_mm=gc.get('last_observed_frozen_goal_error_mm'),bit_exact=v.get('bit_exact_all'),energy_checked=c.get('replay_energy_checked',False),system_excess_uJ=ee.get('system_excess_uJ'),flags=flags,review_only=c.get('review_only'),real_rgb_both=im.get('actual_images',False),visual_command=im.get('visual_command',False),sensor_q_qdot='pre_action_joints.npz' in paths,source_reference=allow(d/'label_receipt.json').get('source'),trainer_load_test=False,input_ready=False,paths=paths,hashes=hashes,root=str(root))
  for k,x in dict(attempts=True,recorded=bool(r),original_behavior_pass=orig,behavior_success=bs,replay_energy_checked=row['energy_checked'],review_only=row['review_only'],rgb_both=row['real_rgb_both'],trainer_load_test=False,input_ready=False).items():counts[(cmd,k)]+=bool(x)
  rows.append(row)
 index=dest/'index.jsonl';index.write_text(''.join(json.dumps(a,separators=(',',':'),allow_nan=False)+'\n' for a in rows));receipt=dict(timestamp=tag,root=str(root),rows=len(rows),index_sha256=sha(index),sources_rehashed=verify,branch_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),counts={cmd:{k:n for (c,k),n in counts.items() if c==cmd} for cmd in ('view','grasp','place','push')},notes='Immutable as-of index. Per-run replay/energy/consumer/load are distinct; pending or failed stages are not ready. Existing shard artifacts remain at the recorded paths. No split reassignment.')
 save(dest/'receipt.json',receipt);print(str(dest),json.dumps(receipt['counts']),flush=True)
if __name__=='__main__':freeze()
