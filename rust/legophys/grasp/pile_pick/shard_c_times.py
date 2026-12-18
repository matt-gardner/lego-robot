"""Stage durations; never count enqueue-to-finish latency as actual verification/render time."""
import collections,datetime,json
import numpy as np
from shard_c_collect import OUT,save
raw=collections.defaultdict(list);by=collections.defaultdict(lambda:collections.defaultdict(list));items={}
for f in OUT.glob('C-*/manifest.json'):
 m=json.loads(f.read_text());d=f.parent;item={};gen=d/'episode.npz';v=d/'episode.verify.json';i=d/'inputs.receipt.json';plan=d/'place_preflight.json'
 if gen.exists() and m.get('recording'):
  with np.load(gen) as a:
   r=json.loads(str(a['result']));item['generation_native_and_action_planning_s']=r['wall_s']
  # Separate end-to-end attempt wall including no-step screen; never combine queue/replay with generation time.
  item['generation_attempt_wall_s']=max(0.,gen.stat().st_mtime-datetime.datetime.fromisoformat(m['started_utc']).timestamp())
 if plan.exists():item['no_step_preflight_s']=json.loads(plan.read_text())['wall_seconds']
 if v.exists():
  rr=json.loads(v.read_text());lock=d/'episode.verify.lock'
  if 'exact_replay_energy_wall_s' in rr:item['exact_replay_energy_s']=rr['exact_replay_energy_wall_s']
  elif lock.exists() and 0<v.stat().st_mtime-lock.stat().st_mtime<2700:item['legacy_replay_lock_to_json_s']=v.stat().st_mtime-lock.stat().st_mtime
 if i.exists():
  ir=json.loads(i.read_text());
  if 'visual_export_wall_s' in ir:item['visual_export_incl_zip_and_clip_s']=ir['visual_export_wall_s']
 for k,x in item.items():raw[k].append(x);by[m['command']][k].append(x)
 items[m['id']]=item
stats=lambda aa:{k:dict(n=len(v),median_s=round(float(np.median(v)),2),range_s=[round(min(v),2),round(max(v),2)]) for k,v in aa.items()}
out=dict(measured=stats(raw),per_command={c:stats(aa) for c,aa in by.items()},attempts=items,note='Exact durable stage timers on future exports/replays. Legacy replay lock start to JSON is reported as an estimate; earlier export duration unavailable. Original generation runs include dense recording/planning. Timeouts and 0-tick refusals omitted from completed physics metrics but retained in per-attempt manifests.');save(OUT/'stage_times.json',out);print(json.dumps(out['measured']))
