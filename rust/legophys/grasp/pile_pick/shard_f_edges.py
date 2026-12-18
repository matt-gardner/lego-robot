"""Read-only raised-edge candidate census: bounded, fresh named instances, no world stepping."""
import itertools,json
import numpy as np
from scipy.spatial import cKDTree
from shard_c_collect import *
used={(m['seed'],m.get('target_index')) for area in (OUT.parent/'C',OUT) for f in area.glob('*/manifest.json') for m in [json.loads(f.read_text())]};cand=[]
for _,_,seed,pile,entry,h,_,_ in itertools.takewhile(lambda x:x[0]==0,jobs()):
 pj,P,texts=load(pile);loc=[p.shape_points(x) for x in texts];wp=p.world_points(P,loc);a=np.array([v.min(0) for v in wp]);b=np.array([v.max(0) for v in wp]);cent=(a+b)/2;rc=np.linalg.norm(cent[:,:2]-cent[:,:2].mean(0),axis=1);pct=rc.argsort().argsort()/(len(rc)-1)
 if len(P)>115:continue
 for i,s in enumerate(pj['plan']):
  ext=np.ptp(loc[i],axis=0);thin=int(ext.argmin());up=abs(float(p.quat_rot(P[i,3:])[2,thin]));raised=(b[i,2]-p.TABLE_Z)*1000
  if (seed,i) in used or not(.67<up<.996 and ext[thin]<=.009 and ext.max()>=.033 and raised>18):continue
  # Estimate clearance of the elevated tip itself, rather than disqualifying the loaded low end of the plate.
  tip=wp[i][wp[i][:,2]>b[i,2]-.003];other=np.vstack([g for k,g in enumerate(wp) if k!=i]);other=other[other[:,2]>b[i,2]-.009];free=float(cKDTree(other).query(tip)[0].min()*1000) if len(other) else 80.
  if free<3:continue
  score=.19*(len(P)-60)+12*abs(up-.88)+.06*abs(raised-36)-.24*min(free,35)+max(.4-pct[i],0)*4
  cand.append(dict(seed=seed,target=i,part=s['part_id'],count=len(P),score=score,edge_clearance_mm=free,raised_tip_height_mm=raised,thin_axis_abs_z=up,radial_percentile=float(pct[i]),accepted_list_sha256=h,mode='edge'))
cand.sort(key=lambda x:x['score']);select=[];seen=set()
for x in cand:
 if x['seed'] not in seen:seen.add(x['seed']);select.append(x)
save(OUT/'fresh_raised_edges.json',select);print('fresh edge candidates',len(cand),'unique piles',len(select),'first',select[:4])
