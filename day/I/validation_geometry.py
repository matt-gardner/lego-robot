"""Prepare selected I rows only: live-validation-geometry-v1. No RGB/clicks, rendering, inferred controls or trainer run."""
from pathlib import Path
import os,sys,json,shutil,tempfile,hashlib
import numpy as np
ROOT=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/I')
CENTRAL=ROOT.parents[1]/'validation-next20-20261218/manifest.json'
OUT=ROOT/'validation-prepared'
def read(p):return json.loads(p.read_bytes())
def save(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
KEYS={'obs_to_tick','joint_q_rad','joint_qdot_rad_s','previous_applied_joint_setpoints_rad','has_previous_applied','previous_control_index'}
def copy_recording(src,dest):
 try:os.link(src,dest)
 except OSError:shutil.copyfile(src,dest)
def check(p,d,m,vh):
 g=read(p/'geometry_validation.json');assert g['schema']=='live-validation-geometry-v1' and g['recording_sha256']==sha(p/'episode.npz')==m['recording_sha256'] and g['original_manifest_sha256']==sha(d/'manifest.json') and g['original_verify_sha256']==vh and sha(p/'frozen_command_source.json')==g['frozen_source_sha256'] and sha(p/'public/native_causal.npz')==g['native_causal_sha256'];assert sorted(x.name for x in (p/'public').iterdir())==['native_causal.npz'];fr=read(p/'frozen_command_source.json');assert fr['command']==m['command'] and fr['source_tick']==0 and fr['target_index']==m['target'] and fr['target_part']==m['part']
 with np.load(p/'episode.npz',allow_pickle=False) as z,np.load(p/'public/native_causal.npz',allow_pickle=False) as a,np.load(d/'pre_action_joints.npz',allow_pickle=False) as b,np.load(d/'terminal_measured_state.npz',allow_pickle=False) as f:
  assert set(a.files)==KEYS;N=len(z['cmd']);ticks=a['obs_to_tick'];q=a['joint_q_rad'];dq=a['joint_qdot_rad_s'];prev=a['previous_applied_joint_setpoints_rad'];assert q.shape==dq.shape==prev.shape==(N+1,6) and np.isfinite(q).all() and np.isfinite(dq).all() and np.isfinite(prev).all();assert np.array_equal(q[:-1],b['q_rad']) and np.array_equal(dq[:-1],b['qdot_rad_s']) and np.array_equal(q[-1],f['q_rad']) and np.array_equal(dq[-1],f['qdot_rad_s']);assert int(f['completed_tick'])==N and np.array_equal(prev[1:],b['servo_setpoint_after_ff_rad']) and np.all(prev[0]==0);assert np.array_equal(a['has_previous_applied'],np.arange(N+1)>0) and np.array_equal(a['previous_control_index'],np.arange(N+1)-1);assert ticks[0]==0 and ticks[-1]<=N and np.all(np.diff(ticks)>0) and np.array_equal(ticks,b['obs_completed_ticks']) and np.allclose(ticks*m['result']['dt'],z['t'],rtol=0,atol=1e-10) and np.array_equal(q[ticks],z['q']);assert int(z['target'])==m['target'];assert np.array_equal(np.fromstring(fr['goal_xy'],sep=','),z['goal'][:2]) if m['command'] in ('push','place') else fr['goal_xy'] is None
 return g
def prepare(e):
 identity=e['recording_sha256'];d=ROOT/Path(e['source_packet']).name;assert e['source_packet']=='day-20261218/I/'+d.name;dest=OUT/identity;manifest=d/'manifest.json';source=d/'episode.npz';vf=d/'episode.verify.json';m=read(manifest);assert m['status']=='recorded' and identity==m['recording_sha256'] and e['seed']==m['seed'] and e['command']==m['command'] and e['pile_sha256']==m['pile_sha256'];required=(vf,d/'pre_action_joints.npz',d/'terminal_measured_state.npz');missing=[p.name for p in required if not p.is_file()];
 if missing:return d.name,'pending '+','.join(missing)
 v=read(vf);assert v['sha256']==identity and v['bit_exact_all'];vh=sha(vf)
 if dest.exists():check(dest,d,m,vh);return d.name,'verified existing '+str(dest)
 assert sha(source)==identity;policy=m['source_camera_policy'];cam=policy['camera'];assert policy['source_frame']==0 and policy['source_time_s']==0;par=[*cam['lookat'],cam['distance'],cam['azimuth'],cam['elevation']];assert len(par)==6;goal=m['result']['env'].get('GOAL') if m['command'] in ('place','push') else None
 if goal is not None:assert np.fromstring(goal,sep=',').shape==(2,) and np.isfinite(np.fromstring(goal,sep=',')).all()
 with tempfile.TemporaryDirectory(dir=OUT,prefix='.stage-') as tmp:
  st=Path(tmp)/identity;st.mkdir();(st/'public').mkdir();copy_recording(source,st/'episode.npz');native=st/'public/native_causal.npz';frozen=st/'frozen_command_source.json'
  with np.load(d/'pre_action_joints.npz') as b,np.load(d/'terminal_measured_state.npz') as f:
   ap=b['servo_setpoint_after_ff_rad'];N=len(ap);np.savez_compressed(native,obs_to_tick=b['obs_completed_ticks'],joint_q_rad=np.r_[b['q_rad'],f['q_rad'][None]],joint_qdot_rad_s=np.r_[b['qdot_rad_s'],f['qdot_rad_s'][None]],previous_applied_joint_setpoints_rad=np.vstack([np.zeros((1,6),dtype=ap.dtype),ap]),has_previous_applied=np.arange(N+1)>0,previous_control_index=np.arange(N+1)-1)
  fmt=lambda v:format(v,'.15g');save(frozen,dict(command=m['command'],target_index=m['target'],target_part=m['part'],source_tick=0,source_camera_parameters=','.join(fmt(x) for x in par),goal_xy=goal,goal_xy_m=None if goal is None else np.fromstring(goal,sep=',').tolist(),source_camera=cam,rigid_transform={k:m['result']['env'].get(k) for k in ('OFFX','OFFY','PILE_YAW_DEG')},declared_landing_face=m.get('declared_landing_face'),original_command_id=m['attempt_id'],original_manifest=str(manifest)))
  c=m['command'];r=m['result'];grade=bool(r.get('pass') if c in ('view','push') else r.get('grasp_pass') if c=='grasp' else r.get('picked') and r.get('placed'));g=dict(schema='live-validation-geometry-v1',recording_sha256=identity,native_causal_sha256=sha(native),frozen_source_sha256=sha(frozen),original_manifest_sha256=sha(manifest),original_verify_sha256=vh,recording_path=str(source),original_manifest_path=str(manifest),original_verify_path=str(vf),original_pre_action_state_path=str(d/'pre_action_joints.npz'),original_terminal_state_path=str(d/'terminal_measured_state.npz'),original_packet_path=str(d),original_grade=grade,original_check_path=str(d/'check.json'),original_grounding_receipt_path=str(d/'label_receipt.json'),original_physical_result_path=str(manifest)+'#result',seed=m['seed'],command=c,family=f"list26:seed_{m['seed']:05d}",validation_only=True,local_selection=False,selection_manifest=str(CENTRAL),contains_stored_rgb=False,contains_source_click=False,trainer_load_tested=False);save(st/'geometry_validation.json',g);check(st,d,m,vh);st.rename(dest)
 return d.name,'prepared '+str(dest)
def run():
 OUT.mkdir(exist_ok=True);selection=read(CENTRAL);rows=[e for e in selection['entries'] if e['source_packet'].startswith('day-20261218/I/')];assert len({e['recording_sha256'] for e in rows})==len(rows)
 for e in rows:
  print(*prepare(e),flush=True)
if __name__=='__main__':run()
