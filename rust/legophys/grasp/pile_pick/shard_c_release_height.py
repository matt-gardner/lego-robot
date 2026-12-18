"""Private observed (not planned) pre-open object and measured whole-jaw table clearance for a PLACE."""
import itertools,json,sys
from pathlib import Path
import numpy as np
import pile_pick as p
from shard_c_collect import ROB,save

def audit(row):
 f=row/'release_height_audit.json'
 if f.exists():return
 with np.load(row/'episode.npz') as d:
  ph=d['phase'];idx=np.flatnonzero(ph=='release');placed=np.flatnonzero(ph=='place')
  if not len(idx) or not len(placed):return
  # Last observed lower/hold state before the first sampled release; true event time has sub-observation uncertainty.
  k=int(placed[-1]);T=int(d['target']);t=d['t'];b=d['bodies'];L=d['links'];pts=p.shape_points(json.loads(str(d['texts']))[T]);floor=lambda j:float((pts@p.quat_rot(b[j,T,3:]).T+b[j,T,:3])[:,2].min()-p.TABLE_Z)*1000
  doc=json.loads(ROB.read_text());zs={}
  for li in (4,5):
   vs=[]
   for g in doc['description']['links'][li]:
    if g['kind']=='mesh':v=np.asarray(g['vertices']).reshape(-1,3)
    elif g['kind']=='box':v=np.array(list(itertools.product([-1,1],repeat=3)))*g['size']
    else:raise ValueError(g['kind'])
    vs.append(v@p.quat_rot(g['pose']['quat']).T+g['pose']['xyz'])
   vs=np.vstack(vs);z=(vs@p.quat_rot(L[k,li,3:7]).T+L[k,li,:3])[:,2].min();zs[str(li)]=float((z-p.TABLE_Z)*1000)
  save(f,dict(last_observed_place_s=float(t[k]),first_observed_release_s=float(t[idx[0]]),lowest_target_surface_above_table_mm_last_place=floor(k),lowest_target_surface_above_table_mm_first_release=floor(idx[0]),whole_jaw_collision_surface_above_table_mm_last_place=zs,note='Observed geometry, not an IK waypoint. The interval boundaries bracket opening at the 30 Hz observation cadence. May differ from exact physics-event values.'))
if __name__=='__main__':audit(Path(sys.argv[1]))
