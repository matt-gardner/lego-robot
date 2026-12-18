"""Checkpoint the end of the edge lift for suffix planning. Requires bit-identical replay to held frame."""
import json, os, sys
from pathlib import Path
import numpy as np

src=Path(sys.argv[1]); d=np.load(src); result=json.loads(str(d['result'])); assert result['grasp_pass']; os.environ.update({k:v for k,v in result['env'].items() if v is not None}); os.environ['PILE']=result['pile']
import pile_pick as p
w,*_=p.build(); stop=np.flatnonzero(d['tick_phase']=='lift')[-1]+1; f=int(np.argmin(abs(d['t']-stop*w.dt))); assert abs(d['t'][f]-stop*w.dt)<1e-8
for i,c in enumerate(d['cmd'][:stop]):
    p.control(w,c);w.step(1)
    if i%1000==0:print(i,flush=True)
assert np.array_equal(w.poses(),d['bodies'][f]) and np.array_equal(w.joints(),d['q'][f]);src.with_suffix('.postlift.snapshot').write_bytes(bytes(w.save()));print('checkpoint after',stop, 'ticks',f,'frame')
