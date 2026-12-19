"""Read existing private acquisition samples; phases are original, contacts interval unions."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def inspect(d):
 m=json.loads((d/'manifest.json').read_text());T=m['target'];assert m['private_acquisition_for']==d.parent.name
 with (d/'episode.npz').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==m['recording_sha256']
 with np.load(d/'episode.npz',allow_pickle=False) as z:
  t=z['t'];b=z['bodies'][:,T,:3];ph=z['phase'];touch=json.loads(str(z['touch']));ref=int(np.argmin(abs(t-.5)));rows=[]
  for phase in ('approach','descend','close','lift'):
   ii=np.flatnonzero(ph==phase)
   if not len(ii):continue
   groups={};other={}
   for j in ii:
    js=tuple(sorted({l for l,bid in touch[j] if bid==T+1 and l in (4,5)}));groups[str(js)]=groups.get(str(js),0)+1
    for bid in {bid for l,bid in touch[j] if bid!=T+1 and l in (4,5)}:other[bid]=other.get(bid,0)+1
   rows.append(dict(phase=phase,first_s=float(t[ii[0]]),last_s=float(t[ii[-1]]),end_target_delta_mm=((b[ii[-1]]-b[ref])*1000).tolist(),target_jaw_bins=groups,most_frequent_other_body_ids=sorted(other.items(),key=lambda x:-x[1])[:3]))
 return dict(recording=m['recording_sha256'],target=T,native_target_id=T+1,rows=rows)
if __name__=='__main__':print(json.dumps(inspect(Path(sys.argv[1])),indent=2))
