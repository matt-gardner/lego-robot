"""Private interval contact diagnostics; observations accumulate contacts since preceding sample, not forces."""
from pathlib import Path
import sys,json
import numpy as np
from shard_c_collect import save

def audit(row):
 f=row/'jaw_contact_audit.json'
 if f.exists():return json.loads(f.read_text())
 with np.load(row/'episode.npz') as d:
  t=d['t'];q=d['q'];ph=d['phase'];obs=json.loads(str(d['touch']));b=d['bodies'];i=int(d['target']);assert len(obs)==len(t); result={}; ref=int(np.searchsorted(t,.5-1e-8));
  for phase in ('approach','descend','close','lift','hold','rest'):
   idx=np.flatnonzero(ph==phase)
   if not len(idx):continue
   both=0;named={4:0,5:0};other={4:{},5:{}}
   for k in idx:
    seen=set()
    for link,body in obs[k]:
     if link not in (4,5):continue
     if body==i+1:seen.add(link)
     elif body>0:other[link][body-1]=other[link].get(body-1,0)+1
    both+=int(seen=={4,5});
    for link in seen:named[link]+=1
   dz=(b[idx[-1],:,2]-b[ref,:,2])*1000;j=int(np.argmax(np.where(np.arange(len(dz))==i,-np.inf,dz)));result[phase]=dict(observations=len(idx),target_contact_intervals_per_jaw=named,both_named_jaws_in_interval=both,other_contacts_per_jaw=other,target_net_mm_vs_settled=float(np.linalg.norm(b[idx[-1],i,:3]-b[ref,i,:3])*1000),target_z_gain_mm_vs_settled=float(dz[i]),largest_other_z_gain_mm=float(dz[j]),largest_other_z_gain_index=j,terminal_phase_t=float(t[idx[-1]]))
 out=dict(target_index=i,phases=result,note='Intervals may span phase transitions; co-occurrence in the same 30 Hz interval is not proof of simultaneous pad force. Use exact phase-matched force replay for that claim.');save(f,out);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=1))
