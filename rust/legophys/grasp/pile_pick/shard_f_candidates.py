"""Read-only preflight of fresh basic brick target geometry in accepted list26 F families. No dynamics, no replay, no admission."""
import itertools,json,re,time
import numpy as np
from scipy.spatial import cKDTree
from shard_c_collect import *
used=set();cand=[]
for area in (OUT.parent/'C',OUT):
 for f in area.glob('*/manifest.json'):
  m=json.loads(f.read_text());used.add((m['seed'],m.get('target_index')))
for _,_,seed,pile,entry,h,_,_ in itertools.takewhile(lambda x:x[0]==0,jobs()):
 pj,P,texts=load(pile);loc=[p.shape_points(x) for x in texts];wp=p.world_points(P,loc);lo=np.array([v.min(0) for v in wp]);hi=np.array([v.max(0) for v in wp]);ctr=(lo+hi)/2
 for i,s in enumerate(pj['plan']):
  pid=s['part_id'];basic=bool(re.match(r'^(300[1-9]|3010|3622|3065)(?:\D|$)',pid));zlocal=abs(p.quat_rot(P[i,3:])[2,2]);height=(hi[i,2]-lo[i,2])*1000
  if (seed,i) in used or not basic or zlocal<.996 or not 8<height<14:continue
  # Test clearance from actual exterior points at working jaw height, not a count of neighbours inside a proxy box.
  rest=np.vstack([g for k,g in enumerate(wp) if k!=i]);rwork=rest[rest[:,2]>lo[i,2]+.002];clear=min(.08,float(cKDTree(rwork[:,:2]).query(wp[i][:,:2])[0].min())) if len(rwork) else .08
  if clear<.003:continue
  size=np.sort(np.ptp(loc[i],axis=0)[:2]*1000);floor=(lo[i,2]-p.TABLE_Z)*1000
  score=abs(size[0]-8)*.26+abs(size[1]-24)*.09+abs(floor)*.27-max(0,min(clear*1000,25)-5)*.25+len(P)*.04+max(0,(1-zlocal)*1000)*1.8
  cand.append(dict(seed=seed,target=i,part=pid,count=len(P),score=score,clear_mm=clear*1000,floor_mm=floor,local_z_abs=zlocal,footprint_mm=size.tolist(),accepted_list_sha256=h))
cand.sort(key=lambda x:x['score']);save(OUT/'fresh_basic_candidates.json',cand);print('n',len(cand),'first',cand[:10])
