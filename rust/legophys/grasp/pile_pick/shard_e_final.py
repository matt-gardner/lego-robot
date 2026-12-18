"""Final handoff integrity validation/reproducible inventory. Does not launch any physics or renderer."""
import collections,datetime,json,subprocess,sys,time
from shard_c_collect import OUT,HERE,save,sha,cutoff
from shard_e_index import index
from shard_e_secure import qualified
from shard_c_goal import audit as goal_audit
final='--final' in sys.argv
if final:assert time.time()>=cutoff
index();ledger=json.loads((OUT/'handoff_manifest.json').read_text());per=collections.defaultdict(collections.Counter);errors=[];recordings=set();missing=[];unref=[];inflight=[]
for row in ledger['rows']:
 d=OUT/row['id'];m=json.loads((d/'manifest.json').read_text());k=m['command'];c=per[k];c['attempts']+=1
 if m['status']=='generating':inflight.append(m['id']);continue
 if not row['recording_sha256']:continue
 h=sha(d/'episode.npz');assert h==row['recording_sha256'] and h not in recordings;recordings.add(h);c['recordings']+=1
 if row['checks']:
  v=json.loads((d/'episode.verify.json').read_text());assert v['sha256']==h and len(v['flagged_100ms_gt_1uJ'])==row['checks']['positive_windows'];c['replay_energy_checked']+=1;c['exact_replays']+=int(v['bit_exact_all'])
 else:missing.append(m['id'])
 if row['sample_reader_passed']:
  rr=json.loads((d/'sample_reader.receipt.json').read_text());assert rr['source_sha256']==h and not rr['trainer_load_tested'];assert rr['source_binding']['rgb_sha256']==sha(d/'public/public_source.png');c['sample_reader_passed_including_negatives']+=1
 if row['behavior_success']:
  assert m['original_behavior_pass'];c['behavior_success']+=1;c['behavior_with_public_sample']+=int(row['sample_reader_passed']);c['behavior_without_public_sample']+=int(not row['sample_reader_passed']);
  if not row['public_reference_available']:unref.append(m['id'])
  if k in ('place','grasp'):
   source=d if k=='grasp' else OUT/m['secure_grasp_prefix'];assert qualified(source)['physical_hold_check_pass']
   if k=='place':
    g=goal_audit(d,m);r=json.loads((d/'suffix_result.json').read_text());pf=json.loads((d/'prefix_exact.json').read_text());assert g['check_pass'] and not g['internal_retarget'] and r['release_check']['outcome']=='clear' and r['frozen_face_terminal_tilt_deg']<=5 and pf['all_pose_joint_link_comparisons_exact'];assert m['prefix_sha256']==sha(source/'episode.npz')
 if not m.get('original_behavior_pass'):c['original_recorded_negative']+=1
assert len(recordings)==ledger['unique_recordings']
if final:assert not inflight
summary=dict(final=final,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_branch='helper/overnight/shard-e',commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),attempts=len(ledger['rows']),unique_immutable_recordings=len(recordings),distinct_original_seeds=len(ledger['groups']),counts={k:dict(per[k]) for k in ('view','grasp','place','push')},recordings_without_full_replay_receipt=missing,successes_without_visible_public_command=unref,inflight=inflight,trainer_load_tested_locally=False,input_ready=0,all_rows='handoff_manifest.json',canonical_recording_and_public_source_hashes_checked=True,public_reader_note='B sample reader proof is not production-loader proof. Negative/review-only examples remain separate from admission. Keep each original pile indivisible across splits. No old shard packets included.')
save(OUT/('final_receipt.json' if final else 'checkpoint_receipt.json'),summary);print(json.dumps(summary,indent=2))
