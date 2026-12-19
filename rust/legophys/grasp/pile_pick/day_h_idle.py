"""Read-only mask of candidate quiet intervals, separate from immutable trajectories.
Not an action/observation splice or permission to skip physical replay.
"""
import json,sys
from pathlib import Path
import numpy as np
from shard_c_collect import OUT,sha,save
ALLOWED={'approach','descend','transport','retract'}

def runs(x):
 return np.flatnonzero(np.diff(np.r_[False,x,False])).reshape(-1,2)

def annotate(row,root=OUT):
 assert row.parent==root
 f=row/'candidate_idle.json'
 if f.is_file():return json.loads(f.read_text())
 with np.load(row/'episode.npz') as z,np.load(row/'episode.proprio.npz') as p,np.load(row/'episode.applied.npz') as a:
  m=json.loads((row/'manifest.json').read_text());v=json.loads((row/'episode.verify.json').read_text());assert v['bit_exact_all'] and m['recording_sha256']==v['sha256']==sha(row/'episode.npz');ph=z['tick_phase'];cmd=z['cmd'];b=z['bodies'];t=z['t'];idx=p['obs_to_tick'];q=p['joint_q_rad'];dq=p['joint_qdot_rad_s'];ap=a['applied_joint_setpoints_rad'];assert idx[0]==0 and np.array_equal(idx,np.rint(t/.002).astype(int)) and idx[-1]<=len(cmd) and np.all(np.diff(idx)>0);quiet=np.zeros(len(idx)-1,bool);mask=np.zeros(len(cmd),bool)
  for i,(l,h) in enumerate(zip(idx[:-1],idx[1:])):
   # Unknown phases, phase boundaries, contact/hold/settle/view/rest and all action changes are protected.
   if ph[l] not in ALLOWED or np.any(ph[max(l-1,0):min(h+1,len(ph))]!=ph[l]):continue
   if not np.all(cmd[max(0,l-1):h]==cmd[l]) or not np.all(ap[max(0,l-1):h]==ap[l]):continue
   if np.abs(dq[l:h+1]).max()>.005 or np.ptp(q[l:h+1],axis=0).max()>.0001:continue
   delta=b[i+1,:,:3]-b[i,:,:3];dots=abs((b[i+1,:,3:]*b[i,:,3:]).sum(axis=1));ang=2*np.arccos(dots.clip(0,1));quiet[i]=np.linalg.norm(delta,axis=1).max()<=.00005 and ang.max()<=np.deg2rad(.1)
  for l,h in runs(quiet):
   if h-l<12:continue
   # Bound excursion over the entire run, not only between individual frame pairs.
   poses=b[l:h+1];delta=poses[:,:,:3]-b[l,:,:3];rot=2*np.arccos(abs((poses[:,:,3:]*b[l,:,3:]).sum(axis=2)).clip(0,1));
   if np.linalg.norm(delta,axis=2).max()>.0001 or rot.max()>np.deg2rad(.2) or np.ptp(q[idx[l]:idx[h]+1],axis=0).max()>.0002:continue
   # Preserve three observation intervals of boundary context at both ends.
   mask[idx[l+3]:idx[h-3]]=True
  assert not mask[~np.isin(ph,sorted(ALLOWED))].any();out=dict(schema='H-conservative-observed-pause-v1',source_sha256=v['sha256'],native_ticks=len(cmd),dt_s=.002,intervals_native_tick_half_open=runs(mask).tolist(),candidate_ticks=int(mask.sum()),candidate_seconds=float(mask.sum()*.002),allowed_phases=sorted(ALLOWED),note='All unlisted ticks remain unmasked. No original data removed. Do not splice a control chunk across an interval, drop a command proof, or skip physics during replay. Real native measured q/qdot, applied setpoints and observed pile poses tested. No claim about sub-observation-time pile motion.');save(f,out);return out
if __name__=='__main__':
 out=[]
 for done in sorted(OUT.glob('H-*/evidence.done.json')):
  if json.loads(done.read_text())['exact']:out.append(annotate(done.parent))
 print(len(out),'rows',sum(x['native_ticks'] for x in out),'ticks,',sum(x['candidate_ticks'] for x in out),'candidate quiet ticks')
