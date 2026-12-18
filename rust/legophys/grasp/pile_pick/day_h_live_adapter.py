"""Atomically stage central-selection H artifacts for the host's live-validation-geometry-v1 consumer.
No stored RGB, inferred clicks, invented reader receipts, renders, or admission to training.
"""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,tempfile,os
import numpy as np
from shard_c_collect import OUT,sha,save
from day_h_adapter import materialize
read=lambda f:json.loads(f.read_text())

def check_native(source,ep,ap,prop):
 with np.load(source) as c,np.load(ep) as z,np.load(ap) as a,np.load(prop) as p:
  n=len(z['cmd']);ticks=c['obs_to_tick'];prev=c['previous_control_index'];assert ticks[0]==0 and ticks[-1]==n and np.all(np.diff(ticks)>0);assert np.array_equal(ticks,np.rint(z['t']/.002).astype(int)) and float(c['dt_s'])==.002;assert np.array_equal(prev,np.arange(n+1)-1) and np.array_equal(c['has_previous_applied'],prev>=0) and np.array_equal(c['previous_applied_joint_setpoints_rad'][1:],a['applied_joint_setpoints_rad']) and np.array_equal(c['joint_q_rad'][ticks],z['q']) and np.array_equal(c['joint_q_rad'],p['joint_q_rad']) and np.array_equal(c['joint_qdot_rad_s'],p['joint_qdot_rad_s']) and np.isfinite(c['joint_qdot_rad_s']).all();assert c['joint_q_rad'].shape==c['joint_qdot_rad_s'].shape==c['previous_applied_joint_setpoints_rad'].shape==(n+1,6)

def run():
 central=OUT.parents[1]/'validation-next20-20261218';snapshot=(central/'manifest.json').read_bytes();selected=json.loads(snapshot);root=OUT/'validation-prepared';root.mkdir(exist_ok=True);summary=[]
 for x in selected['entries']:
  d=OUT.parents[1]/x['source_packet']
  if d.parent!=OUT:continue
  h=x['recording_sha256'];ep=d/'episode.npz';mf=d/'manifest.json';vf=d/'episode.verify.json';cf=d/'frozen_command_source.json';nf=d/'native_causal.npz';dst=root/h;m=read(mf);f=read(cf);assert m['recording_sha256']==h and x['command']==m['command']==f['command'] and x['seed']==m['seed'] and m['target_index']==f['target_index'] and m['target_part']==f['target_part'] and f['source_tick']==0;cam=list(map(float,f['source_camera_parameters'].split(',')));assert len(cam)==6 and np.isfinite(cam).all() and cam[3]>0
  if x['command'] in ('push','place'):
   assert np.array_equal(np.fromstring(f['goal_xy'],sep=','),np.fromstring(m['goal_xy'],sep=',')) and len(np.fromstring(f['goal_xy'],sep=','))==2
  missing=[f.name for f in (vf,nf,d/'episode.applied.npz',d/'episode.proprio.npz') if not f.exists()];r=dict(id=m['id'],seed=m['seed'],command=m['command'],original_behavior_pass=m['original_behavior_pass'],recording_sha256=h,missing=missing)
  if missing:r['state']='awaiting_native_replay';summary.append(r);continue
  v=read(vf)
  if not v['bit_exact_all']:r['state']='replay_mismatch';summary.append(r);continue
  assert v['sha256']==h and v['command_outcome']['target']==f['target_index'] and v['command_outcome']['part']==f['target_part'];assert sha(ep)==h==sha(central/x['recording']);paths={k:str(q) for k,q in dict(episode=ep,native_causal=nf,frozen_source=cf,original_manifest=mf,original_verify=vf,central_validation_recording=central/x['recording']).items()};receipt=dict(schema='live-validation-geometry-v1',recording_sha256=h,native_causal_sha256=sha(nf),frozen_source_sha256=sha(cf),original_manifest_sha256=sha(mf),original_verify_sha256=sha(vf),original_paths=paths,recording_path=str(ep),native_causal_path=str(nf),frozen_source_path=str(cf),original_manifest_path=str(mf),original_verify_path=str(vf),original_behavior_pass=m['original_behavior_pass'],source_packet_id=m['id'],split_group=x['split_group'],source_prefix_sha256=x.get('prefix_sha256'),validation_only=True,training_allowed=False)
  if not dst.exists():
   check_native(nf,ep,d/'episode.applied.npz',d/'episode.proprio.npz');
   with tempfile.TemporaryDirectory(dir=root,prefix='.build-') as td:
    tmp=Path(td)/h;tmp.mkdir();(tmp/'public').mkdir();materialize(ep,tmp/'episode.npz');materialize(nf,tmp/'public/native_causal.npz');materialize(cf,tmp/cf.name);save(tmp/'geometry_validation.json',receipt);tmp.rename(dst)
  assert read(dst/'geometry_validation.json')==receipt and sha(dst/'episode.npz')==h and sha(dst/'public/native_causal.npz')==receipt['native_causal_sha256'] and sha(dst/cf.name)==receipt['frozen_source_sha256'];r.update(state='geometry_staged_host_validation_pending',staged_dir=str(dst));summary.append(r)
 save(root/'status.json',dict(schema='H-live-validation-staging-status-v1',updated_utc=datetime.now(timezone.utc).isoformat(),central_selection_snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),selected=len(summary),staged=sum('staged_dir' in r for r in summary),rows=summary));print([(r['id'],r['state']) for r in summary],flush=True)
if __name__=='__main__':run()
