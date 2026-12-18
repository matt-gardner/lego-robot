"""One fixed accepted pile: rank distinctive candidates actually supporting neighbours. Triage only, reconfirm after base placement."""
import os,sys,json,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as pp,legophys
assert 'profile=exact' in legophys.CONFIG and 'STICK_R1=1' in legophys.CONFIG
w,_,pile,texts,_=pp.build(); q=w.joints();lim=w.arm_limits()[5];q[5]=lim[0]+.3*(lim[1]-lim[0]);loads=collections.defaultdict(float)
for i in range(round(.5/w.dt)):
 if i==round(.4/w.dt): w.configure_impulse_ledger(True)
 pp.control(w,q);w.step(1)
 if i<round(.4/w.dt):continue
 for row in w.impulse_ledger()['last_native_interval']['pairs']:
  a,b=row['a'],row['b'];
  if a['kind']==b['kind']=='pile':loads[a['body_id']-1,b['body_id']-1]+=row['impulse_on_b_world_ns'][2]/.1
out=[]; poses=np.array(w.poses()); wp=pp.world_points(poses,[pp.shape_points(t) for t in texts]);
for (i,j),f in loads.items():
 if f<0:i,j,f=j,i,-f
 if f<.0005:continue
 mi,mj=json.loads(texts[i]),json.loads(texts[j]);name=mi['provenance']['description'];
 if os.environ.get('ALL_PAIRS')=='1' or i==23 or j==23 or any(s in name.lower().split(' with ')[0] for s in ('arch','bracket','panel','door','slope','handle','hinge','technic','windscreen','wing','tail','clip')):out.append(dict(index=i,part=mi['part_id'],name=name,on_index=j,on_part=mj['part_id'],upward_N=f,zmax_mm=wp[i][:,2].max()*1e3))
result=sorted(out,key=lambda a:-a['zmax_mm']); print(json.dumps(result,indent=1))
if len(sys.argv)>1: Path(sys.argv[1]).write_text(json.dumps(result,indent=1)+'\n')
