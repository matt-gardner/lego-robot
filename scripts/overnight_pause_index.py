"""Index real observation/action intervals; never splice training windows across a removed wait."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def make_index(recording, *, allow_short_unobserved_tail=False):
    with np.load(recording,allow_pickle=False) as a:
        t,q,b,cmd,ph=(a[k] for k in ('t','q','bodies','cmd','tick_phase'))
    ticks=np.rint(t/.002).astype(int); assert len(ticks)>=2 and ticks[0]==0 and np.all(np.diff(ticks)>0)
    tail=int(len(cmd)-ticks[-1]); assert tail==0 or (allow_short_unobserved_tail and 0<tail<17), 'missing or invalid terminal observation'
    # Never extend t/q/bodies or build an interval past ticks[-1]. The native
    # 30 Hz archive can omit its last fractional observation interval (<17 ticks).
    hold=np.zeros(len(t)-1,dtype=bool); reason=[]
    for i,(l,h) in enumerate(zip(ticks[:-1],ticks[1:])):
        # Do not call operating the jaw, waiting for contact to settle or observing a fall an idle wait.
        steady_cmd=np.max(np.ptp(cmd[max(0,l-1):h],axis=0))<1e-8
        dq=np.max(abs(q[i+1]-q[i])); dx=np.linalg.norm(b[i+1,:,:3]-b[i,:,:3],axis=1).max()
        dots=np.abs((b[i+1,:,3:]*b[i,:,3:]).sum(axis=1)).clip(0,1); angle=(2*np.arccos(dots)).max()
        hold[i]=steady_cmd and dq<.0005 and dx<.00005 and angle<np.deg2rad(.1)
    # Keep 0.1s context on either side. Require segment-wide stability so slow motion isn't trimmed.
    skip=np.zeros_like(hold); cuts=np.flatnonzero(np.diff(np.r_[False,hold,False]));
    for l,h in cuts.reshape(-1,2):
        if h-l<12:continue
        base=b[l]; excursion=np.linalg.norm(b[l:h+1,:,:3]-base[None,:,:3],axis=2).max(); rot=2*np.arccos(np.abs((b[l:h+1,:,3:]*base[None,:,3:]).sum(axis=2)).clip(0,1)).max()
        if excursion>.0004 or rot>np.deg2rad(.5) or abs(q[l:h+1]-q[l]).max()>.003:continue
        skip[l+3:h-3]=True;reason.append({'first_omitted_tick':int(ticks[l+3]),'end_exclusive_tick':int(ticks[h-3]),'phases':np.unique(ph[ticks[l+3]:ticks[h-3]]).tolist()})
    keep=np.flatnonzero(~skip); chunks=np.split(keep,np.flatnonzero(np.diff(keep)>1)+1); inds=np.unique(np.concatenate([np.r_[c,c[-1]+1] for c in chunks])); return inds,dict(source_sha256=hashlib.sha256(recording.read_bytes()).hexdigest(),source_frames=len(t),source_controls=len(cmd),**({'unobserved_tail_controls':tail} if tail else {}),kept_intervals=len(keep),omitted_seconds=float(np.sum(np.diff(t)[skip])),omissions=reason,segments=[[int(c[0]),int(c[-1]+1)] for c in chunks],semantics='inclusive observation indices per continuous segment; final observation has no next action; no history or target crosses a cut')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('recording',type=Path);a.add_argument('output',type=Path);v=a.parse_args();v.output.mkdir(parents=True,exist_ok=True); idx,meta=make_index(v.recording);np.save(v.output/'frames.npy',idx);(v.output/'timing.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta))
