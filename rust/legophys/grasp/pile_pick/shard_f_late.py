"""Append-only index of evidence first present after issue cutoff; never backdate it or re-score the frozen checkpoint."""
import datetime,json,time
from shard_c_collect import OUT,sha,cutoff
cut=OUT/'cutoff_snapshot_150000Z.json';assert cut.is_file() and time.time()>=cutoff
snapshot=json.loads(cut.read_text());entries=[];now=datetime.datetime.now(datetime.timezone.utc)
for r in snapshot['attempts']:
 d=OUT/r['id'];m=json.loads((d/'manifest.json').read_text());updates=[]
 for name in ('episode.npz','prefix_exact.json','post_withdrawal_rest.json','inputs.receipt.json','inputs.done.json','public_command.json','reference.done.json','episode.verify.json','component_windows.json','verify.done.json','preverify.done.json','episode.motion.json','causal_readback.json','postwithdrawal_support_ledger.json','hold_support_ledger.json'):
  f=d/name
  if f.is_file() and f.stat().st_mtime>cutoff:
   t=datetime.datetime.fromtimestamp(f.stat().st_mtime,datetime.timezone.utc);updates.append(dict(artifact=str(f.relative_to(OUT)),published_utc=t.isoformat(),sha256=sha(f)))
 if updates:entries.append(dict(id=r['id'],split_group=r['split_group'],cutoff_state=r['generation'],current_generation=m['status'],current_original_behavior_pass=m.get('original_behavior_pass'),late_artifacts=updates))
fn=OUT/('postcutoff_receipts_'+now.strftime('%H%M%SZ')+'.json');assert not fn.exists();fn.write_text(json.dumps(dict(schema='f-append-only-late-receipts-v1',snapshot=cut.name,cutoff_snapshot_sha256=sha(cut),observed_utc=now.isoformat(),late_rows=entries,notes='Does not change the immutable cutoff counts. No backlog verification or training launched by this readback.'),indent=2)+'\n');print(fn.name,len(entries))
