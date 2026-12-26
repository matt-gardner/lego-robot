# How much of the wrist's turn in ordinary grasps follows from the direction to the piece alone.
import json,sys,numpy as np
from pathlib import Path
import place_error
from so101.trajectory_data import load_trajectory
E=Path('/mnt/data/lego-planner-takeover');place_error.begin(E/'data');D=place_error.DATA
F={Path(j['folder']).name:j['folder'] for j in json.loads((E/'work/audit/ordinary.json').read_text())}
R=[json.loads(l) for l in open(E/'work/audit/in-picture.jsonl')];R=[r for r in R if r['set'].startswith('ordinary')]
A,T,H=[],[],[]
for r in R:
    x=load_trajectory(Path(F[r['folder']]),piles=D/'piles',robots=D/'robot')
    b=int(np.flatnonzero(x['tick_phase']=='approach')[0]);k=int(np.searchsorted(x.observation_ticks,b,side='right'))-1
    p=x['body_poses_xyz_wxyz'][k][x.command['target_index']];A.append(np.arctan2(p[1],p[0]));T.append(r['total']);H.append(np.hypot(p[0],p[1]))
A,T,H=map(np.array,(A,T,H));print('azimuth deg pct',np.degrees(np.percentile(A,[0,10,50,90,100])).round(),'n',len(T))
X=np.c_[np.ones(len(A)),A,A**2,A**3,H,H*A]
rng=np.random.default_rng(0);P=np.zeros(len(T))
for f in np.array_split(rng.permutation(len(T)),10):
    m=np.ones(len(T),bool);m[f]=0;P[f]=X[f]@np.linalg.lstsq(X[m],T[m],rcond=None)[0]
N=np.array([np.mean(T[np.argsort(abs(A-a)+1e9*(np.arange(len(A))==i))[:15]]) for i,a in enumerate(A)])
print('corr turn/azimuth',np.corrcoef(A,T)[0,1].round(3))
for n,p in(('fit, 10 parts held out',P),('15 nearest directions',N)):print(n,'explained',round(1-((T-p)**2).sum()/((T-T.mean())**2).sum(),3),'miss deg 50/75/90',np.percentile(abs(T-p),[50,75,90]).round())
print('always the mean: miss',np.percentile(abs(T-T.mean()),[50,75,90]).round())
