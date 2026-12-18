"""Backfill initial readback stream on an independent full-pose-exact checked replay."""
import json,os,sys
from pathlib import Path
import numpy as np
row=Path(sys.argv[1]); d=np.load(row/'episode.npz');r=json.loads(str(d['result']));os.environ.update({k:v for k,v in r['env'].items() if v is not None});os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file']);import pile_pick as p
from shard_c_collect import ID,sha
import legophys
assert sha(legophys._native.__file__)==ID['native_sha256'] and legophys.CONFIG==r['legophys_config'];w,*_=p.build();assert w.dt==.002;cmd=d['cmd'];ticks=np.rint(d['t']/.002).astype('int64');q=np.empty((len(cmd)+1,6));dq=np.empty_like(q);j=0;qo=d['q'];bo=d['bodies'];lo=d['links']
for i in range(len(cmd)+1):
 q[i]=w.joints();dq[i]=w.joint_velocities()
 if j<len(ticks) and i==ticks[j]:
  assert np.array_equal(q[i],qo[j]) and np.array_equal(w.poses(),bo[j]) and np.array_equal(w.arm_poses(),lo[j]);j+=1
 if i<len(cmd):p.control(w,cmd[i]);w.step(1)
assert j==len(ticks) and np.isfinite(dq).all();dst=row/'episode.proprio.npz';assert not dst.exists();np.savez_compressed(dst,joint_q_rad=q,joint_qdot_rad_s=dq,obs_to_tick=ticks,previous_control_index=np.arange(len(cmd)+1,dtype=np.int64)-1,dt_s=w.dt)
