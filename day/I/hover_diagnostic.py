"""Read-only FK check of a recorded pre-descent abort. No dynamics steps or regrading."""
import json, os, sys
from pathlib import Path
row=Path(sys.argv[1]); m=json.loads((row/'manifest.json').read_text()); os.environ.update(m['env'])
repo=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(repo/'rust/legophys/grasp/pile_pick'))
import numpy as np
import pile_pick as p
from level_face import FaceIK
from hover_transition import bridge_plan
import hashlib,legophys
assert hashlib.file_digest(open(legophys._native.__file__,'rb'),'sha256').hexdigest()==m['native_sha256']
w,robot,_,texts,_=p.build(); locs=[p.shape_points(tx) for tx in texts]
z=np.load(row/'episode.npz',allow_pickle=False); T=m['target']; cmd=json.loads((row/'ordinary_place_command.json').read_text()); goal=np.array(cmd['xy_goal_m']); axis,sg=cmd['signed_up_axis'],cmd['signed_up_sign']
# First rest sample follows the exception, before any opening; historical target and q, not a resimulation.
j=np.flatnonzero(z['phase']=='transport')[-1]; q=z['q'][j]; b=z['bodies'][j]; body=b[T]; tick=int(round(z['t'][j]/w.dt)); seed=z['cmd'][tick-1]; site=np.asarray(robot.site_pose(w,'grasp',q.tolist())); R=p.quat_rot(site[3:]); a=sg*p.quat_rot(body[3:])[:,axis]; angle=np.rad2deg(np.arccos(np.clip(a[2],-1,1))); ik=FaceIK(w,robot,T,(axis,sg),p.quat_rot); ik.local=R.T@a
steps=max(1,int(np.ceil(angle/4))); failed=None
for i,t in enumerate(np.linspace(0,1,steps+1)[1:],1):
    n=(1-t)*a+t*np.array([0.,0.,1.]); n/=np.linalg.norm(n); qq,e=ik.solve(site[:3],n,seed)
    if qq is None: failed=i; break
    seed=np.r_[qq,q[5]]
others=[pts@p.quat_rot(v[3:]).T+v[:3] for k,(pts,v) in enumerate(zip(locs,b)) if k!=T]
dest,trials=bridge_plan(ik,q,body,goal,locs[T],p.TABLE_Z,others)
print(json.dumps(dict(id=row.name,sample_s=float(z['t'][j]),declared_face_at_sample_deg=angle,xy_error_mm=float(np.linalg.norm(body[:2]-goal)*1000),peak_joint_tracking_error_deg=float(np.rad2deg(np.max(abs(z['cmd'][tick-1,:5]-q[:5])))),fixed_site_failed_step=failed,steps=steps,bridge_found=dest is not None,trials=trials),indent=2))
