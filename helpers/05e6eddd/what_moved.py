import json,sys,numpy as np
from pathlib import Path
p=next(Path('/mnt/data/lego-planner-takeover/loop/answered/trajectories').glob(sys.argv[1])); d=json.loads((p/'trajectory.json').read_text()); i=d['command']['target_index']
m=np.load(p/'motion.npz'); P=m['body_poses_xyz_wxyz'].astype(float); T=m['time_s']; k0=int(np.searchsorted(T,d['correction']['decision_tick']*.002))
far=np.linalg.norm(P[-1,:,:3]-P[k0,:,:3],axis=1)*1e3; far[i]=0
for j in np.argsort(-far)[:3]:
    z=P[k0:,j,2]*1e3; print('piece',j,'moved mm',far[j].round(1),'height start/max/end',z[0].round(),z.max().round(),z[-1].round(),'at s',(T[k0+z.argmax()]-T[k0]).round(1)); print('  path',[(round(float(T[k]-T[k0]),1),(np.linalg.norm(P[k,j,:3]-P[k0,j,:3])*1e3).round()) for k in range(k0,len(P),15)][:14])
j=int(np.argsort(-far)[0]); before=np.linalg.norm(P[:k0+1,j,:3]-P[0,j,:3],axis=1)*1e3; print('before the decision it had moved',before[-1].round(1),'mm; in the last 0.5 s',(np.linalg.norm(P[k0,j,:3]-P[max(0,k0-15),j,:3])*1e3).round(1))
for j in np.argsort(-far)[:3]:
    a=abs(float(P[k0,j,3:]@P[-1,j,3:])); print('piece',j,'turned deg',np.degrees(2*np.arccos(min(1,a))).round(1))
