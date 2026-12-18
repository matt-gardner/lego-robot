"""Read-only validation of all H recorded examples and exact causal/phase data for confirmed rows."""
from datetime import datetime,timezone
from pathlib import Path
import collections, json,subprocess
import numpy as np
from shard_c_collect import OUT,HERE,sha,save
read=lambda f:json.loads(f.read_text())

def check():
 p=read(OUT/'progress.json');rows=[];seen=set();groups=collections.defaultdict(list);counts=collections.Counter();phase_coverage=0
 for row in p['rows']:
  if not row['recording_sha256']:continue
  d=OUT/row['id'];m=read(d/'manifest.json');h=sha(d/'episode.npz');assert h==row['recording_sha256']==m['recording_sha256'] and h not in seen;seen.add(h);seed=int(m['seed']);groups[seed].append(row['id'])
  x=dict(id=row['id'],seed=seed,command=m['command'],sha256=h,original_behavior_pass=m['original_behavior_pass'],behavior_confirmed=row['behavior_success'],manifest=str(d/'manifest.json'))
  if x['behavior_confirmed']:
   assert m['original_behavior_pass'];v=read(d/'episode.verify.json');assert v['bit_exact_all'] and v['sha256']==h
   for fn in ('phase_time.json','render_refs.json','native_diagnostics.json','evidence.done.json'):assert read(d/fn)['recording_sha256']==h
   with np.load(d/'episode.npz') as z,np.load(d/'native_causal.npz') as c,np.load(d/'episode.applied.npz') as a,np.load(d/'episode.proprio.npz') as q:
    n=len(z['cmd']);dt=float(c['dt_s']);obs=c['obs_to_tick'];prev=c['previous_control_index'];ph=z['tick_phase'];spans=read(d/'phase_time.json')['phase_spans'];assert len(ph)==n and len(prev)==n+1 and np.array_equal(prev,np.arange(n+1)-1) and np.array_equal(c['has_previous_applied'],prev>=0) and np.array_equal(c['previous_applied_joint_setpoints_rad'][1:],a['applied_joint_setpoints_rad']);assert np.array_equal(c['joint_qdot_rad_s'],q['joint_qdot_rad_s']) and np.isfinite(c['joint_qdot_rad_s']).all() and np.array_equal(c['joint_q_rad'][obs],z['q']) and np.array_equal(obs,np.rint(z['t']/dt).astype(int));end=0
    for s in spans:
     b,e=s['first_tick'],s['end_tick_exclusive'];assert b==end and e>b and np.all(ph[b:e]==s['phase']);end=e
    assert end==n;phase_coverage+=n;x.update(native_ticks=n,observation_frames=len(obs),phase_count=len(spans),previous_applied_alignment='full native array verified',source_target=read(d/'render_refs.json')['target_part'],source_target_index=m['target_index']);counts[m['command']]+=1
   if m['command']=='place':
    g=OUT/m['secure_grasp_prefix'];assert read(g/'manifest.json')['recording_sha256']==m['prefix_sha256']==sha(g/'episode.npz') and read(g/'manifest.json')['seed']==seed;x.update(shared_grasp_id=g.name,shared_grasp_sha256=m['prefix_sha256'],prefix_ticks=m['prefix_ticks'])
  rows.append(x)
 out=dict(snapshot_source_updated=p['updated'],verified_utc=datetime.now(timezone.utc).isoformat(),audit_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,text=True).strip(),recordings=len(rows),confirmed_counts={k:counts[k] for k in ('view','grasp','place','push')},total_confirmed_native_ticks_including_grasp_prefixes=phase_coverage,split_groups_by_numeric_original_seed=dict(groups),rows=rows,note='Snapshot of completed manifested originals; no splits assigned, no RGB or trainer admission. Full prefix repetitions in a linked PLACE are not independent samples. Energy diagnostics separate.');assert sum(counts.values())==sum(x['behavior_success'] for x in p['counts'].values());save(OUT/'confirmed_packet_audit.json',out);print(out['recordings'],out['confirmed_counts'],phase_coverage)
if __name__=='__main__':check()
