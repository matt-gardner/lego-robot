"""Read back one F example: causal public observation + command, separate action labels. No trainer invocation."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from shard_c_collect import sha,save,OUT

def audit(row):
 c=json.loads((row/'public_command.json').read_text());m=json.loads((row/'manifest.json').read_text());rcpt=json.loads((row/'inputs.receipt.json').read_text());assert c['source_rgb_sha256']==sha(row/'public_source.png');assert rcpt['aligned_load_verified']; paths=['inputs.npz','supervision.npz','episode.proprio.npz','episode.applied.npz']
 with np.load(row/paths[0],allow_pickle=False) as x,np.load(row/paths[1],allow_pickle=False) as y,np.load(row/paths[2],allow_pickle=False) as q,np.load(row/paths[3],allow_pickle=False) as a:
  assert set(x.files)=={'rgb_wrist','joints_rad','obs_time_s'};ticks=q['obs_to_tick'];prev=q['previous_control_index'][ticks];assert np.array_equal(prev,a['previous_applied_control_index'][ticks]);assert ticks[0]==0 and prev[0]==-1 and np.all(prev[1:]==ticks[1:]-1);valid=prev>=0;hist=np.zeros((len(prev),6));hist[valid]=a['applied_joint_setpoints_rad'][prev[valid]]
  assert np.all(np.isfinite(hist)) and np.all(np.isfinite(q['joint_qdot_rad_s'][ticks])) and np.array_equal(q['joint_q_rad'][ticks],x['joints_rad']);assert np.array_equal(y['action_tick_start'],ticks) and np.array_equal(y['action_tick_end_exclusive'][:-1],ticks[1:]);assert y['action_tick_end_exclusive'][-1]==len(y['absolute_joint_targets_rad'])==len(a['applied_joint_setpoints_rad']); assert np.allclose(ticks*.002,x['obs_time_s'],atol=1e-8,rtol=0);assert x['rgb_wrist'].shape==(len(prev),192,256,3)
  save(row/'causal_readback.json',dict(schema='f-causal-audit-v1',source_click_grounded=c['public_reference_available'],immutable_recording_sha256=m['recording_sha256'],frames=len(ticks),prior_action_available_from_second_observation=True,first_observation_prior_action_masked=True,measured_q_and_qdot_observed=True,supervision_action_intervals_separate=True,model_inputs_exclude_simulation_diagnostics=True,roundtrip=True,trainer_tested=False,training_admitted=False))
if __name__=='__main__':
 for m in sorted(OUT.glob('F-*/manifest.json')):
  d=m.parent
  if not (d/'causal_readback.json').exists() and all((d/k).exists() for k in ('episode.proprio.npz','episode.applied.npz','inputs.receipt.json','public_command.json')):audit(d);print(d.name)
