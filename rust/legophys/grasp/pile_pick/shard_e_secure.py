"""Conservative offline test: named jaw in every retained final interval plus disjoint target from all nonrobot supports, independently of lift/drift."""
import sys,json
from pathlib import Path
import numpy as np
import pile_pick as p
from shard_c_collect import save

def audit(d):
 f=d/'secure_hold_check.json'
 if f.exists():return json.loads(f.read_text())
 with np.load(d/'episode.npz') as z:
  T=int(z['target']);t=z['t'];b=z['bodies'];ph=z['phase'];obs=json.loads(str(z['touch']));texts=json.loads(str(z['texts']));loc=[p.shape_points(x) for x in texts];pad=np.array([max([0.]+[s.get('radius_m',s.get('outer_radius_m',0.))*(1-np.cos(np.pi/12)) for s in json.loads(text)['shapes']]) for text in texts])[:,None];rim_top=max(c[2]+h[2] for c,h,_ in json.loads(str(z['rim'])));m=json.loads((d/'manifest.json').read_text());assert m['command']=='grasp' and m['original_behavior_pass'];ii=np.arange(np.flatnonzero(ph=='hold')[0],len(t));g=[];sep=[];seen=[];off=[]
  for i in ii:
   v=p.world_points(b[i],loc);a=np.array([x.min(0) for x in v])-pad;h=np.array([x.max(0) for x in v])+pad;floor=a[T,2]-p.TABLE_Z;gap=np.maximum(np.maximum(a-h[T],a[T]-h),0);dist=np.linalg.norm(gap,axis=1);dist[T]=np.inf;closest=int(dist.argmin());g.append(float(floor*1000));sep.append(float(dist[closest]*1000));off.append(closest);seen.append(sorted({int(k) for k,j in obs[i] if j==T+1 and k in (4,5)}))
  result=dict(recording_sha256=m['recording_sha256'],source_target=T,intervals=len(ii),times_s=[float(t[ii[0]]),float(t[ii[-1]])],phases=sorted(set(ph[ii].tolist())),named_jaw_intervals=sum(bool(v) for v in seen),two_named_jaws_in_interval=sum(len(v)==2 for v in seen),terminal_interval_named_jaws=seen[-1],min_table_gap_mm=min(g),terminal_table_gap_mm=g[-1],min_other_part_aabb_separation_mm=min(sep),terminal_other_part_aabb_separation_mm=sep[-1],minimum_separation_neighbor=off[int(np.argmin(sep))],all_named_jaw_intervals=all(seen),min_above_rim_top_mm=min(g)-(rim_top-p.TABLE_Z)*1000,off_support_certified=min(g)-(rim_top-p.TABLE_Z)*1000>0.1 and min(sep)>0.1,physical_hold_check_pass=bool(all(seen) and min(g)-(rim_top-p.TABLE_Z)*1000>0.1 and min(sep)>0.1),limitations='No simulator stepping. Named jaw observations are interval contacts, not measured force or guaranteed same-tick opposition. Positive AABB separation gives a lower bound on surface distance from all other parts; nonpositive is inconclusive, not proof of support.')
 save(f,result);return result
def qualified(d):
 basic=audit(d);ok=basic['physical_hold_check_pass'];f=d/'secure_leaf_separation.json'
 if not ok and basic['all_named_jaw_intervals'] and basic['min_table_gap_mm']>.1 and basic['min_above_rim_top_mm']>.1:
  if f.exists():leaf=json.loads(f.read_text())
  else:
   from shard_e_leaf_clear import cert
   with np.load(d/'episode.npz') as z:leaf=cert(z)
   save(f,leaf)
  ok=leaf['all_neighbor_separations_certified']
 return dict(basic,physical_hold_check_pass=bool(ok),independent_support_evidence='secure_leaf_separation.json' if f.exists() else 'secure_hold_check.json')
if __name__=='__main__':print(json.dumps(qualified(Path(sys.argv[1])),indent=2))
