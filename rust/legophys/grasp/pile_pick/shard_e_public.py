"""Package the actor whitelist only and exercise old B's actual sample reader, never trainer admission."""
import json,os,runpy,sys,time,traceback
from pathlib import Path
import numpy as np
from s1750_public_reader import CausalPublicExample
from shard_c_collect import OUT,HERE,save,sha,cutoff

def export(d):
 c=json.loads((d/'public_command.json').read_text());m=json.loads((d/'manifest.json').read_text());assert c['public_reference_available'];v=json.loads((d/'episode.verify.json').read_text());assert v['bit_exact_all'];pub=d/'public';pub.mkdir(exist_ok=True)
 for src,dst in [('inputs.npz','inputs.npz'),('public_base_command.json','public_command.json'),('public_source.png','public_source.png')]:
  if not (pub/dst).exists():os.link(d/src,pub/dst)
  assert (pub/dst).samefile(d/src)
 binding=dict(command_schema='BaseCommand',camera=c['source_camera'],source_tick=0,source_time_s=0.,rgb_file='public_source.png',rgb_sha256=c['source_rgb_sha256'],dimensions_wh=c['dimensions_wh'],target_click_xy=c['target_click_xy'],destination_click_xy=c['destination_click_xy'],pixel_convention=c['pixel_convention']);save(pub/'source_binding.json',binding)
 with np.load(d/'episode.proprio.npz') as p,np.load(d/'episode.applied.npz') as a:
  applied=a['applied_joint_setpoints_rad'];N=len(applied);assert np.array_equal(p['previous_control_index'],np.arange(N+1)-1);prev=np.vstack([np.zeros((1,6)),applied]);ticks=p['obs_to_tick'];q=p['joint_q_rad'];dq=p['joint_qdot_rad_s'];np.savez_compressed(pub/'native_causal.npz',joint_q_rad=q,joint_qdot_rad_s=dq,previous_applied_joint_setpoints_rad=prev,has_previous_applied=np.arange(N+1)>0,previous_control_index=np.arange(N+1)-1,obs_to_tick=ticks,dt_s=p['dt_s']);assert np.isfinite(dq).all()
 with np.load(d/'supervision.npz') as s:
  assert np.array_equal(s['action_tick_start'],ticks) and np.array_equal(s['action_tick_end_exclusive'],np.r_[ticks[1:],N]);assert s['absolute_joint_targets_rad'].shape==(N,6)
 assert sorted(z.name for z in pub.iterdir())==sorted(['inputs.npz','public_command.json','public_source.png','source_binding.json','native_causal.npz'])
 a=CausalPublicExample(pub);typed=runpy.run_path(str(HERE.parents[3]/'src/so101/control_model/command.py'))['BaseCommand'].from_dict(a.command);assert typed.source_timestamp==0. and typed.source_camera==binding['camera'] and binding['rgb_sha256']==sha(pub/'public_source.png')
 ix=sorted({0,1,N-1,N,*[int(j) for tick in ticks[[1,len(ticks)//2,-1]] for j in (tick-1,tick,tick+1) if 0<=j<=N]});assert np.array_equal(a.prev[1:],applied) and not a.present[0] and a.present[1:].all()
 for k in ix:
  r=a.at(k);j=np.searchsorted(ticks,k,'right')-1;assert r['wrist_time_s']<=r['state_time_s']+1e-8 and np.array_equal(r['wrist_rgb'],a.rgb[j]) and np.array_equal(r['joint_q_rad'],q[k]) and np.array_equal(r['joint_qdot_rad_s'],dq[k]);assert r['previous_applied_joint_setpoint_rad'] is None if k==0 else np.array_equal(r['previous_applied_joint_setpoint_rad'],applied[k-1])
 save(d/'sample_reader.receipt.json',dict(sample_reader='e7076e06c65e326cc2bafc2634a4bad830002bd0:s1750_public_reader.CausalPublicExample.at',source_sha256=m['recording_sha256'],public_dir='public',supervision='supervision.npz',samples=ix,frames=len(ticks),ticks=N,terminal_observation_tick=int(ticks[-1]),typed_BaseCommand_parse=True,public_reader_smoke_checked=True,trainer_load_tested=False,input_ready=False,actor_whitelist=sorted(z.name for z in pub.iterdir()),source_binding=binding,split_group=m['split_group']))

if __name__=='__main__':
 while time.time()<cutoff+3600:
  for f in OUT.glob('E-*/public_base_command.json'):
   d=f.parent
   if not (d/'causal_history.npz').exists() or (d/'sample_reader.receipt.json').exists() or (d/'sample_reader.error.json').exists():continue
   try:export(d);print('Sample reader passed',d.name,flush=True)
   except Exception:save(d/'sample_reader.error.json',dict(error=traceback.format_exc()));traceback.print_exc()
  time.sleep(10)
