"""Prospective I validation feed. No selection, replacement, publishing to training, or outcome filtering."""
from collect import *
cutoff='2026-12-18T20:53:23+00:00'  # first local observation after the coordinator directive; H+I selection is central
folder=root/'validation-intake';baseline=folder/'baseline.json';ledger=folder/'all-new.json';blocks=folder/'family-exclusions.json'
def read(f):return json.loads(f.read_text()) if f.is_file() else {}
def parse(s):return datetime.datetime.fromisoformat(s.replace('Z','+00:00'))
def grade(m):
 c=m['command'];r=m.get('result',{});return bool(r.get('pass') if c in ('push','view') else r.get('grasp_pass') if c=='grasp' else r.get('picked') and r.get('placed'))
def refresh():
 folder.mkdir(exist_ok=True);start=parse(cutoff);rows=[];before=[];inflight=[];pending=[];families=set();progress={r['id']:r for r in read(root/'progress.json').get('attempt_manifests',[])}
 for f in sorted(root.glob('I*/manifest.json')):
  m=read(f);d=f.parent;s=parse(m['started']);end=m.get('generation_ended');group=f"list26:seed_{m['seed']:05d}";source=d/'episode.npz'
  if end and parse(end)<start:before.append(d.name);continue
  families.add(group)
  if s<start:inflight.append(d.name)
  info=dict(id=d.name,command=m['command'],seed=m['seed'],family=group,started_utc=m['started'],completed_utc=end,started_before_cutover=s<start,source=str(source),manifest=str(f),target=m['target'],part=m['part'],prefix_source=m.get('prefix_source'),prefix_sha256=m.get('prefix_sha256'),status=m['status'],train_excluded=True,selected_by_I=False)
  if not end or m['status']!='recorded':pending.append(info);continue
  assert source.is_file() and len(m['recording_sha256'])==64;pr=progress.get(d.name,{});ch=read(d/'check.json');im=read(d/'images.json');row=info|dict(source_sha256=m['recording_sha256'],original_grade=grade(m),accepted_sha256=m['accepted_sha256'],source_pile_sha256=m['pile_sha256'],original_result=str(f)+'#result',physics_checks_complete=bool(ch.get('replay_energy_checked')),source_export_complete=bool(im.get('actual_images')),physical_check=ch,behavior_confirmed=pr.get('behavior_success') if ch else None,grounded=pr.get('grounded') if im else None,public_command=str(d/'public_command.json') if (d/'public_command.json').is_file() else None,complete_packet=bool(ch.get('replay_energy_checked') and im.get('actual_images') and (d/'label_receipt.json').is_file() and (d/'causal_history.npz').is_file()),grounding_receipt=str(d/'label_receipt.json'),signed_support_receipt=str(d/'signed_rest_behavior.json') if (d/'signed_rest_behavior.json').is_file() else None)
  rows.append(row)
 if not baseline.exists():save(baseline,dict(stream='day-I',local_observed_cutover_utc=cutoff,created_at=now(),before_cutover_ids=before,inflight_at_cutover=inflight,primary_order='native generation completion UTC; central coordinator decides inclusion and any boundary cases. Retain all original results.'))
 old=set(read(blocks).get('families',[]));save(blocks,dict(updated=now(),families=sorted(old|families),exclude_from_training='entire original accepted pile and all earlier/later prefixes/retries/commands regardless of recording grade',scope='I local reservation only; coordinator enforces combined H+I exclusion centrally'))
 rows.sort(key=lambda r:(parse(r['completed_utc']),r['id']));save(ledger,dict(observed_utc=now(),cutoff_utc=cutoff,scope='prospective intake, not a selection or quota verdict',all_recorded=rows,not_recorded_or_pending=pending));print(now(),len(rows),'new recordings;',len(families),'pending/complete families',flush=True)
if __name__=='__main__':refresh()
