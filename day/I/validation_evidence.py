"""Append-only private packet integrity for central validation. No training-grade filter or local quota choice."""
from validation_stream import folder,ledger,blocks,read,sha,save,now
from pathlib import Path
import sys,zipfile,hashlib,numpy as np

def run():
 packets=folder/'checked';packets.mkdir(exist_ok=True);families=set(read(blocks)['families']);stream=read(ledger);rows=[]
 for row in stream['all_recorded']:
  assert row['family'] in families and row['train_excluded'] and not row['selected_by_I'];d=Path(row['source']).parent;out=packets/(row['id']+'.json')
  if not row['complete_packet']:continue
  if out.exists():assert read(out)['source_sha256']==row['source_sha256'];continue
  m=read(d/'manifest.json');lr=read(d/'label_receipt.json');ch=read(d/'check.json');im=read(d/'images.json');cam=read(d/'camera.json');co=read(d/'public_command.json');assert sha(d/'episode.npz')==m['recording_sha256']==cam['source_sha256']==row['source_sha256']
  with np.load(d/'episode.npz') as z,np.load(d/'aligned_controls.npz') as a,np.load(d/'pre_action_joints.npz') as p,np.load(d/'causal_history.npz') as h,np.load(d/'terminal_measured_state.npz') as f:
   t=a['obs_completed_ticks'];dt=m['result']['dt'];assert len(t)==cam['frame_count'] and cam['control_count']==len(z['cmd']) and np.array_equal(t,h['completed_ticks']) and np.array_equal(t,p['obs_completed_ticks']) and np.array_equal(a['obs_time_s'],z['t']) and np.allclose(t*dt,z['t'],rtol=0,atol=1e-10) and np.array_equal(a['action_target_rad'],z['cmd']) and np.array_equal(h['measured_q_rad'],z['q']) and np.array_equal(h['measured_qdot_rad_s'],np.r_[p['qdot_rad_s'],f['qdot_rad_s'][None]][t]) and np.array_equal(h['prior_applied_mask'],t>0) and np.array_equal(h['prior_applied_tick'],t-1) and np.array_equal(h['prior_applied_servo_rad'][1:],p['servo_setpoint_after_ff_rad'][t[1:]-1]);assert len(z['tick_phase'])==len(z['cmd'])
  for c in ('external','wrist'):
   with zipfile.ZipFile(d/(c+'.png.zip')) as f:
    assert f.namelist()==[f'{k:06d}.png' for k in range(cam['frame_count'])] and f.testzip() is None
    if c=='external':assert hashlib.sha256(f.read('000000.png')).hexdigest()==lr['source_png_sha256']
  assert bool(co)==bool(row['grounded']);assert not co or (co['source_camera']=='external' and co['source_timestamp']==0 and co['command_id']==row['id']);files=['episode.npz','manifest.json','check.json','label_receipt.json','aligned_controls.npz','causal_history.npz','pre_action_joints.npz','camera.json','external.png.zip','wrist.png.zip','images.json','episode.verify.json','episode.motion.json'];files+=['public_command.json'] if co else [];files += [n for n in ('native_hold_support.json','signed_rest_behavior.json','secondary_behavior.json') if (d/n).is_file()];receipt={k:row[k] for k in ('id','family','seed','command','source','source_sha256','completed_utc','original_grade','behavior_confirmed','grounded','started_before_cutover')};save(out,receipt|dict(verified_utc=now(),validation_only=True,local_selection=False,all_original_grades_retained=True,bit_exact=ch['bit_exact'],original_energy_flags=ch['reasons'],energy_category=ch.get('energy_category'),images_finished=im['finished'],check_finished=ch['finished'],all_original_2ms_controls=True,observations_per_camera=cam['frame_count'],control_ticks=cam['control_count'],source_target_visible_pixels=lr.get('visible_pixels'),source_destination_visibility=lr.get('destination_visibility'),sha256={n:sha(d/n) for n in files}));rows.append((row['id'],sha(out)))
 print('New checked validation receipts:',rows)
if __name__=='__main__':run()
