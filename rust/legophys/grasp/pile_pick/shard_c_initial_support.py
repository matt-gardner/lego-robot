"""Direct signed neighbor support in the frozen 0.4-0.5s settle at the actual robot placement; exact prefix cross-check."""
import collections,json,os,sys
from pathlib import Path
import numpy as np
row=Path(sys.argv[1]);d=np.load(row/'episode.npz');r=json.loads(str(d['result']));os.environ.update({k:v for k,v in r['env'].items() if v is not None});os.environ.update(PILE=r['pile'],ROBOT_FILE=r['robot_file']);import pile_pick as p,legophys
from shard_c_collect import sha,ID,save
assert sha(legophys._native.__file__)==ID['native_sha256'] and sha(p.ROBOT)==ID['robot_sha256'] and r['legophys_config']==legophys.CONFIG
w,*_=p.build();assert w.dt==.002;T=int(d['target']);t=d['t'];tick=np.rint(t/.002).astype(int);cmd=d['cmd'];b=d['bodies'];q=d['q'];links=d['links'];j=0;imp=collections.defaultdict(float);count=collections.Counter(); peak=collections.defaultdict(float)
for i in range(251):
 if i in tick[:j+1]:
  assert tick[j]==i and np.array_equal(b[j],w.poses()) and np.array_equal(q[j],w.joints()) and np.array_equal(links[j],w.arm_poses());j+=1
 if i==250:break
 if i==200:w.configure_impulse_ledger(True)
 p.control(w,cmd[i]);w.step(1)
 if i<200:continue
 sums=collections.defaultdict(float)
 for x in w.impulse_ledger()['last_native_interval']['pairs']:
  a,z=x['a'],x['b'];
  if a['kind']==z['kind']=='pile':
   ai,zi=a['body_id']-1,z['body_id']-1;dz=x['impulse_on_b_world_ns'][2]
   if ai==T:sums[zi]+=dz
   elif zi==T:sums[ai]-=dz
 for k,v in sums.items():imp[k]+=v;count[k]+=int(v>0);peak[k]=max(peak[k],v/.002)
assert j==np.count_nonzero(tick<=250);mp=w.body_mass_properties();pj=json.loads((p.PILE/'pile.json').read_text());out=dict(target_index=T,prefix_exact_observations=int(j),window_s=[.4,.5],ticks=50,semantics='positive force on neighbor from named target. Weight fraction uses neighbor whole weight, not claim of unique support.',neighbors={str(k):dict(part=pj['plan'][k]['part_id'],average_z_force_on_neighbor_N=v/.1,ticks_with_upward_impulse=count[k],peak_upward_force_N=peak[k],fraction_of_neighbor_weight=(v/.1)/(mp[k]['mass_kg']*9.81)) for k,v in imp.items()});save(row/'initial_support_audit.json',out);print(json.dumps(out,indent=2))
