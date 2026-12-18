"""Applied hardware-space servo targets for public control history. No dynamics steps."""
import json,os,sys
from pathlib import Path
import numpy as np
row=Path(sys.argv[1]);d=np.load(row/'episode.npz');r=json.loads(str(d['result']));os.environ.update({k:v for k,v in r['env'].items() if v is not None});os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file']);import pile_pick as p
from shard_c_collect import ID,sha
import legophys
assert sha(legophys._native.__file__)==ID['native_sha256'] and legophys.CONFIG==r['legophys_config'];w,*_=p.build();assert w.dt==.002
# p.ff only depends on the nominal setpoint and model. This is exactly what p.control passes to w.control.
cmd=d['cmd'];applied=np.array([p.ff(w,q) for q in cmd]);assert applied.shape==cmd.shape and np.isfinite(applied).all();dst=row/'episode.applied.npz';assert not dst.exists();np.savez_compressed(dst,applied_joint_setpoints_rad=applied,previous_applied_control_index=np.arange(len(cmd)+1,dtype=np.int64)-1,dt_s=w.dt)
