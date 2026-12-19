"""Read-only kinematic fixture discovery; no timing or rendering."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R


def relative(parent,child):
    p=R.from_quat(np.roll(parent[:,3:],-1,axis=1));c=R.from_quat(np.roll(child[:,3:],-1,axis=1));return p.inv().apply(child[:,:3]-parent[:,:3]),p.inv()*c


def delta(x,r):
    return np.linalg.norm(np.diff(x,axis=0),axis=-1)*1000,(r[:-1].inv()*r[1:]).magnitude()*180/np.pi


def run(row):
    with np.load(row/'episode.npz',allow_pickle=False) as a:
        links=a['links'];bodies=a['bodies'];target=int(a['target']);t=bodies[:,target];phases=a['phase'].astype(str)
    w=links[:,4];q=R.from_quat(np.roll(w[:,3:],-1,axis=1));cam=w[:,:3]+q.apply([-.00296,.05436,-.05310]);cw,ca=delta(cam,q)
    tw,ta=delta(t[:,:3],R.from_quat(np.roll(t[:,3:],-1,axis=1)));j,ja=delta(*relative(w,links[:,5]))
    bd=np.linalg.norm(np.diff(bodies[:,:,:3],axis=0),axis=2).max(axis=1)*1000
    stable=(cw<.05)&(ca<.03)
    def examples(mask,val):
        ii=np.flatnonzero(mask);ii=ii[np.argsort(-val[ii])[:4]]
        return [dict(f=int(i),phase=phases[i],cw_mm=cw[i],ca_deg=ca[i],target_mm=tw[i],target_deg=ta[i],jaw_deg=ja[i],pile_max_mm=bd[i]) for i in ii]
    return dict(row=row.name,jaw=examples(stable&(ja>.3),ja),target=examples(stable&((tw>.1)|(ta>.25)),tw+ta*.5),wrist=examples((bd<.01)&(ja<.02)&((cw>.4)|(ca>.2)),cw+ca))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('rows',nargs='+',type=Path);args=p.parse_args()
    for row in args.rows:print(json.dumps(run(row)),flush=True)
