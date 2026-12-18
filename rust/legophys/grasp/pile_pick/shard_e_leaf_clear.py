"""Certify noncontact from retained poses using conservative convex-leaf separating planes. No physics resimulation."""
import itertools,json
import numpy as np
import pile_pick as p
from shard_c_collect import save

CORN=np.array(list(itertools.product([-1,1],repeat=3)))
def leaves(text):
 out=[]
 for s in json.loads(text)['shapes']:
  kind=s['kind'];r=p.quat_rot(np.array(s['pose']['quat']));c=s['pose']['xyz']
  if kind=='box':x=CORN*np.array(s['half_extents_m'])
  elif kind=='convex_hull':x=np.array(s['vertices_m']).reshape(-1,3)
  elif kind in ('cylinder','annular_tube'):
   # CIRCUMSCRIBED regular 16-gon, covers outer disk including inter-vertex arcs and fills tube interior.
   radius=s.get('radius_m',s.get('outer_radius_m'))/np.cos(np.pi/16);x=np.array([[radius*np.cos(a),radius*np.sin(a),z] for a in np.arange(16)*2*np.pi/16 for z in (-s['half_length_m'],s['half_length_m'])])
  else:raise ValueError(kind)
  out.append(x@r.T+c)
 return out

def cert(z):
 T=int(z['target']);t=z['t'];b=z['bodies'];ph=z['phase'];ii=np.arange(np.flatnonzero(ph=='hold')[0],len(t));loc=[leaves(x) for x in json.loads(str(z['texts']))];pts=[np.concatenate(x) for x in loc];mins=[];pair=None
 for i in ii:
  rots=[p.quat_rot(v[3:]) for v in b[i]];w=[x@r.T+v[:3] for x,r,v in zip(pts,rots,b[i])];a=np.array([x.min(0) for x in w]);h=np.array([x.max(0) for x in w]);dd=np.linalg.norm(np.maximum(np.maximum(a-h[T],a[T]-h),0),axis=1);dd[T]=np.inf;tl=[x@rots[T].T+b[i,T,:3] for x in loc[T]]
  for n in np.where(dd<=.0001)[0]:
   nl=[x@rots[n].T+b[i,n,:3] for x in loc[n]];axes=np.vstack([np.eye(3),rots[T].T,rots[n].T]);minpair=np.inf
   for j,x in enumerate(tl):
    xx=x@axes.T;lo=xx.min(0);hi=xx.max(0)
    for k,y in enumerate(nl):
     yy=y@axes.T;dist=max(0.,np.max(np.maximum(yy.min(0)-hi,lo-yy.max(0))));minpair=min(minpair,dist)
     if dist<=.0001:pair=[int(i),int(n),j,k];break
    if pair:break
   dd[n]=minpair
   if pair:break
  mins.append(float(dd.min()*1000));
  if pair:break
 return dict(conservative_leaf_method='For overlapping whole-body boxes, test every target/neighbor convex-leaf pair using normalized world and both body axes. Cylinders include their circumscribed 16-gon. A positive signed projection gap certifies geometric separation; no inferred support or force.',observations_checked=len(mins),expected=len(ii),unresolved_pair=pair,min_certified_neighbor_separation_mm=min(mins),all_neighbor_separations_certified=pair is None and len(mins)==len(ii) and min(mins)>.1)

if __name__=='__main__':
 import sys
 from pathlib import Path
 d=Path(sys.argv[1]);
 with np.load(d/'episode.npz') as z:r=cert(z)
 save(d/'secure_leaf_separation.json',r);print(json.dumps(r,indent=2))
