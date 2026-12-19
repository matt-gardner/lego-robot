"""Read-only 1955 target body-origin motion at observations, plus signed-impulse joins when available."""
import hashlib,json
from pathlib import Path
import numpy as np
from h_push_transmission import RECORDING


def main():
    row=Path('/mnt/dockyard/lego-robot-data/outputs/day-20261218/H-continuous-001/H-c001-1955-push'); src=row/'episode.npz'
    with src.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==RECORDING
    with np.load(src,allow_pickle=False) as z:
        idx=int(z['target']); assert idx==68; xyz=z['bodies'][:,idx,:3]; ts=z['t']; phase=z['tick_phase'].astype(str); r=json.loads(str(z['result']))
    ticks=np.rint(ts/.002).astype(int); assert ticks[0]==0 and ticks[-1]==len(phase); dx=(xyz[-1]-xyz[0])*1000
    # Partition start-to-end movement by observed frame intervals. No interpolation or direct-contact inference.
    print('observed body-origin delta mm',dx.tolist(),'xy norm',float(np.linalg.norm(dx[:2])),'original tracked-point 3D net mm',r['target_disp_mm']); cut=np.r_[0,np.flatnonzero(phase[1:]!=phase[:-1])+1,len(phase)]
    for a,b in zip(cut[:-1],cut[1:]):
        obs=np.flatnonzero((ticks>=a)&(ticks<=b));
        if len(obs)>1: print(phase[a],int(ticks[obs[0]]),int(ticks[obs[-1]]),'body-origin delta mm',((xyz[obs[-1]]-xyz[obs[0]])*1000).round(3).tolist())
    p=row/'push_transmission_v1.npz'
    if not p.exists():print('Scheduled replay impulse evidence pending');return
    v=json.loads((row/'episode.verify.json').read_text()); assert v['bit_exact_all'] and v['sha256']==RECORDING
    with np.load(p,allow_pickle=False) as z:
        assert bool(z['bit_exact']) and int(z['target_index'])==idx and str(z['recording_sha256'])==RECORDING; rows=z['rows']
    for part in sorted(set(rows[rows[:,1]==0,2])&set(rows[rows[:,1]==1,2])):
        arm=rows[(rows[:,1]==0)&(rows[:,2]==part)]; tgt=rows[(rows[:,1]==1)&(rows[:,2]==part)]; shared=np.intersect1d(arm[:,0],tgt[:,0]);
        for k in sorted(set(phase)):
            t=shared[phase[shared.astype(int)-1]==k];
            if len(t): print('intermediary index',int(part),'phase',k,'simultaneous ticks',len(t),'first/last',int(t[0]),int(t[-1]),'net Jxy_Ns arm->part',arm[np.isin(arm[:,0],t),3:5].sum(0).tolist(),'part->target',tgt[np.isin(tgt[:,0],t),3:5].sum(0).tolist())

if __name__=='__main__':main()
