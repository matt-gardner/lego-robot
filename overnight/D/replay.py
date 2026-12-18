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
original=p.control;q=[];dq=[];actual=[]
def tap(w,c):
 q.append(w.joints());dq.append(w.joint_velocities());target=p.ff(w,c);actual.append(target);w.control(target)
p.control=tap
runpy.run_path(str(tools/'s1750_verify.py'),run_name='__main__');p.control=original
j=json.loads(src.with_suffix('.verify.json').read_text());q=np.asarray(q);dq=np.asarray(dq);ticks=np.rint(t/r['dt']).astype(int);assert q.shape==dq.shape==cmd.shape and np.isfinite(dq).all()
if j['bit_exact_all']:
 assert np.array_equal(q[ticks[:-1]],q_obs[:-1]);np.savez_compressed(src.parent/'pre_action_joints.npz',q_rad=q,qdot_rad_s=dq,servo_setpoint_after_ff_rad=np.array(actual),pre_time_s=np.arange(len(q))*r['dt'],obs_completed_ticks=ticks)
