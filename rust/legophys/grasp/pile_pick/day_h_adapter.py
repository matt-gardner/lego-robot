"""Stage no-render SHA-keyed H partials for entries actually in the central validation selection.
No writes outside H. No synthetic reference or reader receipts for missing real image inputs.
"""
from pathlib import Path
import hashlib,json,os,shutil
import numpy as np
from shard_c_collect import OUT,sha,save
from s1750_public_reader import CausalPublicExample
read=lambda f:json.loads(f.read_text())

def materialize(src,dst):
 h=sha(src)
 if not dst.exists():
  tmp=dst.with_suffix(dst.suffix+'.tmp');shutil.copyfile(src,tmp);assert sha(tmp)==h;tmp.replace(dst)
 assert sha(dst)==h;return h

def run():
 central=OUT.parents[1]/'validation-next20-20261218';manifest=central/'manifest.json';snapshot=manifest.read_bytes();selection=json.loads(snapshot);root=OUT/'validation_adapter_staging';root.mkdir(exist_ok=True);summary=[]
 for x in selection['entries']:
  d=OUT.parents[1]/x['source_packet']
  if d.parent!=OUT:continue
  h=x['recording_sha256'];assert len(h)==64 and h==sha(d/'episode.npz')==sha(central/x['recording']);m=read(d/'manifest.json');assert m['recording_sha256']==h and m['seed']==x['seed'] and m['command']==x['command'] and m['split_group']==x['split_group'];dest=root/h;dest.mkdir(exist_ok=True);pub=dest/'public';pub.mkdir(exist_ok=True)
  ch=materialize(d/'frozen_command_source.json',dest/'frozen_command_source.json');ref=read(d/'render_refs.json');assert ref['recording_sha256']==h and ref['target_index']==m['target_index'];materialize(d/'render_refs.json',dest/'private_render_refs.json');vp=d/'episode.verify.json';source=d/'native_causal.npz';native_sha=None
  if source.exists() and vp.exists() and read(vp)['bit_exact_all']:
   assert read(vp)['sha256']==h
   with np.load(source) as c,np.load(d/'episode.npz') as z,np.load(d/'episode.applied.npz') as a,np.load(d/'episode.proprio.npz') as p:
    ticks=c['obs_to_tick'];n=len(z['cmd']);prev=c['previous_control_index'];assert set(c.files)=={'joint_q_rad','joint_qdot_rad_s','previous_applied_joint_setpoints_rad','has_previous_applied','previous_control_index','obs_to_tick','dt_s'};assert np.array_equal(prev,np.arange(n+1)-1) and np.array_equal(c['has_previous_applied'],prev>=0) and np.array_equal(c['previous_applied_joint_setpoints_rad'][1:],a['applied_joint_setpoints_rad']) and np.array_equal(c['joint_q_rad'][ticks],z['q']) and np.array_equal(c['joint_qdot_rad_s'],p['joint_qdot_rad_s']) and np.isfinite(c['joint_qdot_rad_s']).all()
   native_sha=materialize(source,pub/'native_causal.npz')
  original=dict(id=m['id'],recording_sha256=h,original=str(d/'episode.npz'),central_validation_copy=str(central/x['recording']),source_manifest=str(d/'manifest.json'),original_behavior_pass=m['original_behavior_pass'],command=m['command'],seed=m['seed'],family=m['split_group'],source_prefix_sha256=m.get('prefix_sha256'),source_prefix_id=m.get('secure_grasp_prefix'),frozen_command_sha256=ch,validation_only=True,training_allowed=False)
  save(dest/'original_pointer.json',original);missing=[f for f in ('inputs.npz','public_command.json','public_source.png','source_binding.json','native_causal.npz') if not (pub/f).exists()];err=None
  try:CausalPublicExample(pub)
  except (FileNotFoundError,AssertionError,ValueError) as e:err=f'{type(e).__name__}: {e}'
  assert err and missing # fail closed until authoritative source assets/contract become available
  report=dict(id=m['id'],source_sha256=h,original_grade=m['original_behavior_pass'],native_causal_sha256=native_sha,verified_native_causal=native_sha is not None,missing_public_files=missing,sample_reader_loaded=False,reader_error=err,reference_receipt_issued=False,sample_reader_receipt_issued=False,source_binding_issued=False,private_sources_not_public_pixels=True,validation_only=True,training_allowed=False);save(dest/'adapter_gaps.json',report);summary.append(report)
 save(root/'status.json',dict(central_manifest_sha256=hashlib.sha256(snapshot).hexdigest(),selected=len(summary),verified_native_causal=sum(r['verified_native_causal'] for r in summary),full_E_reader_ready=0,rows=summary));print(len(summary),'selected;',sum(r['verified_native_causal'] for r in summary),'native; 0 full E reader packets')
if __name__=='__main__':run()
