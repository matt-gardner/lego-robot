"""Prospective H potential-validation receipts. No selection, resimulation, rendering, or trainer access."""
from datetime import datetime,timezone
import json,sys,time
from shard_c_collect import OUT,sha,save,cutoff
BOUNDARY=datetime.fromisoformat('2026-12-18T20:53:23.780759+00:00')
# Numeric original pile families already in training, per coordinator. Retain all
# new recordings from these families as ordinary collection, never holdout candidates.
TRAINING_SEEDS=frozenset({1713,1730,1733,1736,1739})
TRAINING_FAMILIES={f'list26:seed_{s:05d}' for s in TRAINING_SEEDS}
def stamp(sec):return datetime.fromtimestamp(sec,timezone.utc).isoformat(timespec='microseconds')
def scan():
 p=OUT/'validation_forward_ledger.json';old=json.loads(p.read_text()) if p.is_file() else {};known={x['id']:x for x in old.get('packets',[])+old.get('ordinary_postboundary_training_family_packets',[])};rows=[];before=[];inflight=[];families=set();read=lambda f:json.loads(f.read_text())
 for f in OUT.glob('H-*/manifest.json'):
  m=read(f);d=f.parent;src=d/'episode.npz';started=m.get('started_utc');status=m['status'];seed=int(m['seed']);family=f'list26:seed_{seed:05d}'
  if status=='generating' or (started and datetime.fromisoformat(started)>=BOUNDARY):families.add(family)
  if status=='generating':inflight.append(dict(id=m['id'],family=family,command=m['command'],start=started));continue
  if not m.get('recording_sha256'):continue
  ts=src.stat().st_mtime_ns
  if ts/1e9<BOUNDARY.timestamp():before.append(m['id']);continue
  h=m['recording_sha256'];families.add(family)
  if m['id'] not in known:assert sha(src)==h
  else:assert h==known[m['id']]['source_sha256']
  packet=dict(id=m['id'],command=m['command'],seed=seed,family=family,started_utc=started,source_sha256=h,completion_utc=stamp(ts/1e9),completion_time_source='episode.npz last-write UTC, recorded manifest verified',original_grade=bool(m['original_behavior_pass']),target_index=m['target_index'],target_part=m['target_part'],manifest=str(f),episode=str(src),frozen_command=str(d/'frozen_command_source.json'),accepted_list_sha256=m['accepted_list_sha256'],prefix_id=m.get('secure_grasp_prefix'),prefix_sha256=m.get('prefix_sha256'),started_before_local_boundary=bool(started and datetime.fromisoformat(started)<BOUNDARY),select_for_validation=None,trainer_admitted=False)
  for key,filename in [('physical_replay','episode.verify.json'),('native_support_energy','native_diagnostics.json'),('grounding_refs','render_refs.json'),('causal_history','native_causal.npz'),('view_endpoint','held_view_geometry_id.json')]:packet[key]=str(d/filename) if (d/filename).is_file() else None
  rows.append(packet)
 # Preserve all previously seen held-out families, even after an unrecorded attempt concludes.
 families.update(old.get('withhold_entire_families',[]));families-=TRAINING_FAMILIES
 for x in rows+inflight:
  x['validation_disposition']='ordinary_collection_training_family' if x['family'] in TRAINING_FAMILIES else 'pending_central_selection'
  if x['family']=='list26:seed_01740':
   x.update(prior_evaluation_family_use='run C held-out VIEW, per coordinator',new_independent_evaluation_pile=False,distinct_recording_eligibility='Central selection by arrival may count distinct recordings, not a new independent pile.')
  if x['family'] in TRAINING_FAMILIES:x['select_for_validation']=False
 ordinary=[x for x in rows if x['family'] in TRAINING_FAMILIES];rows=[x for x in rows if x['family'] not in TRAINING_FAMILIES]
 out=dict(reused_evaluation_families={'list26:seed_01740':{'prior_use':'run C held-out VIEW, per coordinator','new_independent_evaluation_pile':False}},excluded_training_seeds=sorted(TRAINING_SEEDS),ordinary_postboundary_training_family_packets=ordinary,schema='prospective-H-family-quarantine-v1',local_observed_boundary_utc=BOUNDARY.isoformat(),updated_utc=datetime.now(timezone.utc).isoformat(),scope='All new completed H packets, original positives and negatives. The central coordinator owns the authoritative boundary and selection of five per command across H+I; no local admission. Withhold listed numeric seed families including source grasps, siblings and retries, not only listed packet hashes.',completed_preboundary_not_candidates=sorted(before),withhold_entire_families=sorted(families),in_flight=inflight,packets=sorted(rows,key=lambda x:(x['completion_utc'],x['id'])));save(p,out);return out
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='watch':
  while time.time()<cutoff:scan();time.sleep(20)
 else:
  d=scan();print('preboundary',len(d['completed_preboundary_not_candidates']),'packets',len(d['packets']),'in flight',d['in_flight'])
