"""Inspect accepted nearby targets; rank for visibility, not success."""
from pathlib import Path
import sys, json, numpy as np
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'rust/legophys/grasp/pile_pick'))
from pile_pick import world_points, shape_points
B=Path('/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749')
a=json.loads((B/'accepted.json').read_text()); allrows=[]
for rec in a['accepted']:
 p=B/rec['pile']; seed=int(p.parent.name.split('_')[1]);
 if not 1723<=seed<=1730: continue
 j=json.loads((p/'pile.json').read_text()); parts=[r['part_id'] for r in j['plan']]; texts=[(p.parent/'pieces'/f'{i}.json').read_text() for i in parts]; wp=world_points(np.array(j['final_poses_xyzwxyz']),[shape_points(t) for t in texts]);
 for i,(w,t) in enumerate(zip(wp,texts)):
  m=json.loads(t); name=m['provenance']['description'];
  if not any(k in name.lower() for k in ('slope','wheel','clip','hinge','bracket','wedge','axle','arch','modified','handle','wing','dish','technic','cone','windscreen','pin ','bar ','flag','door','panel','tail','fork','fence','tap','jet','rail','propeller','ladder','stair','engine','pipe','hook','antenna')): continue
  xy=w.mean(0)[:2]; other=np.vstack([o for k,o in enumerate(wp) if k!=i]); rad=np.linalg.norm(other[:,:2]-xy,axis=1); near=rad<.015; dz=1000*(w[:,2].max()-other[near,2].max()) if near.any() else 40.; crowd=(rad<.03).sum();
  allrows.append((round(min(dz,25),1),seed,i,parts[i],name,round(w[:,2].max()*1000,1),crowd))
for r in sorted(allrows,reverse=True)[:110]: print(*r,sep=' | ')
