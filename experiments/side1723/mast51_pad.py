"""1728 mast 51 only: align the measured fixed pad just under a real local mast section at closure depth. Check open and opposing-pad configurations rather than assuming site == jaw midpoint."""
import json,sys,os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import dense_tilt as dt,pile_pick as pp,pick_plan as pl,jaw_geom
from push_try import load
plan=json.loads(Path(sys.argv[1]).read_text()); T=int(plan['target']);assert (T,plan['part']) in ((51,'4168'),(82,'3334'));passengers=[58,65] if T==51 else [a['on_index'] for a in json.loads((Path(sys.argv[1]).parent/'loads.json').read_text()) if a['index']==82];t=json.loads(plan['TILT_JSON']);rot=np.array(t['rot']);ax=rot[:,0];n=rot[:,2];ctr=np.array(t['contact']);pj,pose,texts=load(os.environ['PILE']);yaw=np.deg2rad(float(plan['PILE_YAW_DEG']));off=np.array([float(plan['OFFX']),float(plan['OFFY'])]);pose=dt._place_P(pose,yaw,off);wp=pp.world_points(pose,[pl.dense_points(s) for s in texts]);sec=(wp[T]-ctr)@rot;ss=sec[(np.abs(sec[:,1])<.006)&(np.abs(sec[:,2]+.003)<.004)];assert len(ss)>10;lo,hi=ss[:,0].min(),ss[:,0].max();site=ctr+ax*(lo+.0079-.0007)+n*.003;t.update(contact=site.tolist(),jaw_clear_mm=.7);w,r=dt._robot();q0=np.array(w.joints());op=w.arm_limits()[5][0]+float(os.environ['OPEN_FRAC'])*np.ptp(w.arm_limits()[5]);doc=json.loads(pp.ROBOT.read_text());vol=pl.ArmVolumes(doc);ids=np.concatenate([np.full(len(x),i) for i,x in enumerate(wp)]);allpts=np.vstack(wp);tree=cKDTree(allpts);best=None
for offset_z in [0,.001,-.001,.002,-.002]:
 pos=site+ax*offset_z;q,ep,er,ok=r.ik(w,'grasp',pos.tolist(),0.,seed=q0.tolist(),desired_rot=rot.tolist());
 if not ok:continue
 at=np.array(q[:5]);checks=[]
 for gape in [op,-.13,-.145,-.155,-.165,-.1745]:
  L=w.arm_fk(np.r_[at,gape].tolist());ind=tree.query_ball_point(pos,.135);hit,li=vol.hits(L,allpts[ind]);who=ids[np.array(ind)[hit]];links=li[hit];checks.append(dict(q=gape,target_links=sorted(set(links[who==T].tolist())),passenger_points=int(np.isin(who,passengers).sum()),other_points=int((who!=T).sum())))
 both=any({4,5}.issubset(c['target_links']) for c in checks[1:]);score=(not both,checks[0]['passenger_points'],checks[0]['other_points'],abs(offset_z));
 if best is None or score<best[0]:best=(score,pos.tolist(),checks)
assert best;score,pos,checks=best;t['contact']=pos;plan.update(TILT_JSON=json.dumps(t),section_width_mm=float((hi-lo)*1000),pad_diagnostics=checks,opposed_links_on_target=not score[0],section_samples=len(ss));Path(sys.argv[2]).write_text(json.dumps(plan,indent=1)+'\n');print(json.dumps({k:plan[k] for k in ('section_width_mm','section_samples','opposed_links_on_target','pad_diagnostics')}))
