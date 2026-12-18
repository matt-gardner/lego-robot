"""Tap the canonical verifier's pre-control hook; never synthesize velocities."""
from pathlib import Path
import sys,os,runpy,json
import numpy as np
src=Path(sys.argv[1]); tools=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(tools))
with np.load(src) as d:r=json.loads(str(d['result']));t=d['t'];q_obs=d['q'];cmd=d['cmd']
for k,v in r['env'].items():
 if v is None:os.environ.pop(k,None)
 else:os.environ[k]=v
os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file'])
import pile_pick as p
original=p.control;q=[];dq=[];actual=[] # at obs tick k, prior applied = actual[k-1], never actual[k]
def tap(w,c):
 q.append(w.joints());dq.append(w.joint_velocities());target=p.ff(w,c);actual.append(target);w.control(target)
p.control=tap
# Observe canonical per-tick ledger totals, not a second solver or altered projection path.
sys.path.insert(0,str(tools.parents[1]/'fasttests'))
from work_energy_window import WorkEnergy
from energy_bins import Bins
bins=Bins();post_orig=WorkEnergy.post
with np.load(src) as z:ph=z['tick_phase']
def post_observe(acc,w):
 post_orig(acc,w);bins.tap(acc,ph[acc.ticks-1])
WorkEnergy.post=post_observe
verified=runpy.run_path(str(tools/'s1750_verify.py'),run_name='__main__');p.control=original
WorkEnergy.post=post_orig;bins.tap(verified['acc'],ph[-1],True)
j=json.loads(src.with_suffix('.verify.json').read_text());assert len(bins.rows)==(len(ph)+49)//50 and abs(sum(b['system_excess_uJ'] for b in bins.rows)-j['energy_whole']['system_excess_uJ'])<1e-5
src.with_name('component_windows.json').write_text(json.dumps(dict(width_ticks=50,dt=r['dt'],semantics='deltas of unchanged canonical untagged ledger; diagnostic signs are not new acceptance thresholds',windows=bins.rows),separators=(',',':'))+'\n');q=np.asarray(q);dq=np.asarray(dq);ticks=np.rint(t/r['dt']).astype(int);assert q.shape==dq.shape==cmd.shape and np.isfinite(dq).all()
if j['bit_exact_all']:
 final_world=verified['w'];final_q=np.asarray(final_world.joints());final_dq=np.asarray(final_world.joint_velocities());observed=ticks<len(q);assert np.array_equal(q[ticks[observed]],q_obs[observed]);assert ticks[-1]!=len(q) or np.array_equal(final_q,q_obs[-1]);np.savez_compressed(src.parent/'terminal_measured_state.npz',q_rad=final_q,qdot_rad_s=final_dq,completed_tick=len(cmd),time_s=len(cmd)*r['dt']);np.savez_compressed(src.parent/'pre_action_joints.npz',q_rad=q,qdot_rad_s=dq,servo_setpoint_after_ff_rad=np.array(actual),pre_time_s=np.arange(len(q))*r['dt'],obs_completed_ticks=ticks)
