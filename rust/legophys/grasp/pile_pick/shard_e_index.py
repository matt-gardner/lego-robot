"""Checkpoint grouped, nonduplicated E attempts and original-source packets. Counts never grant admission."""
from collections import Counter,defaultdict
import datetime as dt,json,sys,subprocess
from shard_c_collect import OUT,HERE,save

def index():
 rows=[];groups=defaultdict(list);counts=Counter();recordings=set();
 for f in sorted(OUT.glob('E-*/manifest.json')):
  m=json.loads(f.read_text());d=f.parent;post=m.get('post',{});h=m.get('recording_sha256');group=m['split_group'];assert group==f"list26:seed_{m['seed']:05d}";groups[group].append(m['id']);
  if h:assert h not in recordings;recordings.add(h)
  kind='in_flight' if m['status']=='generating' else 'preflight_without_target' if m.get('preflight_refusal') else 'generation_no_recording' if not h else 'original_negative' if not m.get('original_behavior_pass') else 'behavior_confirmed' if post.get('behavior_success') else 'original_positive_physical_gate_pending_or_failed';counts[kind]+=1
  sample=(d/'sample_reader.receipt.json').is_file();counts['sample_reader_passed']+=int(sample)
  names=['manifest.json','generation.log','episode.npz','episode.verify.json','episode.motion.json','public','supervision.npz','inputs.receipt.json','reference_receipt.json','sample_reader.receipt.json','wrist.mp4','prefix_exact.json','secure_hold_check.json','secure_leaf_separation.json','frozen_face.json','frozen_command_source.json','frozen_goal_check.json','release_height_audit.json','suffix_result.json','place_continuation.log'];paths={x:str((d/x).relative_to(OUT)) for x in names if (d/x).exists()};rows.append(dict(id=m['id'],seed=m['seed'],command=m['command'],target_part=m['target_part'],target_index=m['target_index'],group=group,split=m['split'],status=kind,original_behavior_pass=m.get('original_behavior_pass'),behavior_success=post.get('behavior_success'),recording_sha256=h,shared_prefix_id=m.get('secure_grasp_prefix'),shared_prefix_sha256=m.get('prefix_sha256'),checks=post.get('checks'),review_only=post.get('review_only'),public_reference_available=post.get('public_reference_available'),sample_reader_passed=sample,production_trainer_tested=False,input_ready=False,paths=paths))
 save(OUT/'handoff_manifest.json',dict(schema='overnight-E-seed-grouped-v1',snapshot_utc=dt.datetime.now(dt.timezone.utc).isoformat(),complete='--final' in sys.argv,branch='helper/overnight/shard-e',commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),runtime='runtime_identity.json',counts=dict(counts),unique_recordings=len(recordings),groups=dict(groups),rows=rows,policy_packet='only public/ whitelist; original unannotated source, typed command, strictly causal .at(k) inputs; all supervision, ground-truth, energy and outcomes outside actor path',note='held PLACE is a separately commanded complete episode with original GRASP prefix; do not treat prefix as independent evidence and never separate original pile or retries between splits. No old rows counted.'))
if __name__=='__main__':index()
