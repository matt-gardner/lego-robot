"""Finite geometry prefilter only on these already force-probed accepted piles. Evaluate a finite number of top-down paired pad lanes and straight retreats; no physics collection."""
from pathlib import Path
import sys,json,re,collections,numpy as np
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as p,pick_plan
from push_try import load
from scipy.spatial import cKDTree
O=Path('/mnt/dockyard/lego-robot-data/outputs/side1723');D=Path('/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749'); recorded={1725:{70,77},1726:{54},1727:{82,104},1728:{51,55},1729:set(),1730:{12,90}};counts=collections.Counter();best=[]
fresh=len(sys.argv)>1 and sys.argv[1]=='fresh_short';
for seed in ([1729,1726] if fresh else recorded):
 rows=json.loads((O/f's{seed}'/'loads.json').read_text());j,ps,texts=load(D/f'seed_0{seed}'/'pile_0001');L=[pick_plan.dense_points(t) for t in texts];W=p.world_points(ps,L);particles=np.vstack(W);idx=np.concatenate([np.full(len(w),i) for i,w in enumerate(W)]);tr=cKDTree(particles)
 for i in (range(len(ps)) if fresh else sorted({v['index'] for v in rows})):
  if i in recorded[seed]:continue
  rows_i=[v for v in rows if v['index']==i];name=json.loads(texts[i])['provenance']['description'];R=p.quat_rot(ps[i,3:]);up=np.argmax(np.abs(R[2]));tilt=np.rad2deg(np.arccos(np.clip(abs(R[2,up]),0,1)));counts['distinct_supports_examined']+=1
  if not re.match(r'^(Brick|Plate)\s+\d+\s*x\s*\d+(?:\s|$)' if fresh else r'^Brick\s+\d+\s*x\s*\d+(?:\s|$)',name) or tilt>5 or (fresh and (up!=2 or R[2,2]<0)):continue
  lo=L[i].min(0);hi=L[i].max(0);ex=hi-lo;axes=[a for a in range(3) if a!=up];ax=min(axes,key=lambda k:ex[k]);along=next(k for k in axes if k!=ax);summed=sum(v['upward_N'] for v in rows_i if np.mean(W[v['on_index']][:,2])>np.mean(W[i][:,2]));
  if (not fresh and summed<.002) or not (.006<=ex[ax]<=.020 and ex[up]>=(.003 if fresh else .006)) or (fresh and ex[along]>.05):continue
  counts['parallel_candidate']+=1;res=None;side=R[:,ax];z=R[:,up]*np.sign(R[2,up]);long=R[:,along]
  for pct in (.15,.35,.5,.65,.85):
   cc=(hi+lo)/2;cc[along]=lo[along]+pct*ex[along];cc[up]=(hi[up] if R[2,up]>0 else lo[up])-np.sign(R[2,up])*.003;pt=ps[i,:3]+R@cc;ind=np.asarray(tr.query_ball_point(pt,.055));ind=ind[idx[ind]!=i];rel=particles[ind]-pt;x=rel@side;y=rel@long;zz=rel@z;# conservative pad lanes on both sides, including 32 mm of descent
   hit=(abs(y)<.006)&(zz>-.004)&(zz<.035)&(abs(x)>ex[ax]/2-.0004)&(abs(x)<ex[ax]/2+.009);ob=sorted(set(idx[ind][hit].tolist()));k=(len(ob),int(hit.sum()));r=dict(seed=seed,target=i,part=j['plan'][i]['part_id'],name=name,tilt_deg=tilt,at_pct=pct,support_N=summed,load_ids=[v['on_index'] for v in rows_i],pad_lane_obstacles=ob,hit_samples=int(hit.sum()));
   if res is None or k<res[0]:res=(k,r)
  best.append(res[1]);counts['both_lanes_free']+=int(res[0][0]==0)
best.sort(key=lambda r:(len(r['pad_lane_obstacles']),r['hit_samples'],-r['support_N']));result=dict(counts=counts,candidates=best,scope='small regular bricks, actual precontact force to higher-centered load >2 mN; original pose within 5deg of a table-stable orientation; five local sections; coarse side-pad lanes, not proof of infeasibility');result['scope']=('fresh upright brick/short plate, 1726 and 1729, load optional' if fresh else result['scope']);(O/('unrecorded_parallel_2629.json' if fresh else 'unrecorded_parallel_screen.json')).write_text(json.dumps(result,indent=2)+'\n');print(counts);print(json.dumps(best[:6],indent=1))
