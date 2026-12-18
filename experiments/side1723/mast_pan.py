"""1728/51: predeclare pan/low-release joint path with native FK and check actual part, jaw, table and rim footprints. Dynamics start fresh from original pile."""
from pathlib import Path
import sys,os,json,math,numpy as np
from scipy.spatial import cKDTree
D=Path(sys.argv[1]);mode=sys.argv[2];plan=json.loads((D/'mast51.fitted.json').read_text());os.environ.update({k:plan[k] for k in ('TILT_JSON','PILE_YAW_DEG','OFFX','OFFY')});os.environ.update(TARGET='51',REORIENT='0',GRASP_ONLY='0',OPEN_FRAC='.12');P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import dense_tilt as dt,pile_pick as pp,jaw_geom
path=D/'mast51.pan_goal.json';
if mode=='plan':
 w,r=dt._robot();d=np.load(D/'mast51_grasp.npz');i=np.argmin(abs(d['t']-7.6));L=d['links'][i,4];lr=pp.quat_rot(L[3:]);b=d['bodies'][i,51];partloc=(b[:3]-L[:3])@lr;partrot=lr.T@pp.quat_rot(b[3:]);locs=[pp.shape_points(s) for s in json.loads(str(d['texts']))];local=locs[51];other=np.vstack([o for k,o in enumerate(pp.world_points(d['bodies'][i],locs)) if k!=51]);tree=cKDTree(other[:,:2]);rim=json.loads(str(d['rim']));q0=d['q'][i];cmd=d['cmd'][round(7.6/.002)-1];lim=np.array(w.arm_limits());doc=json.loads(pp.ROBOT.read_text());jaw={k:jaw_geom._verts(doc,k) for k in (4,5)}
 def predict(q):
  links=w.arm_fk(q.tolist());l=links[4];R=pp.quat_rot(l[3:]);c=l[:3]+R@partloc;rp=R@partrot;v=c+local@rp.T;low=min((np.array(links[k][:3])+jaw[k]@pp.quat_rot(links[k][3:]).T)[:,2].min() for k in jaw);return c,v,low,rp
 best=None
 for pan in np.deg2rad([-35,35,-48,48]):
  up=q0.copy();up[0]+=pan
  for sh in np.arange(-.45,.46,.03):
   for el in np.arange(-.33,.34,.03):
    for wr in (-.12,0,.12):
     q=up.copy();q[1:4]+=[sh,el,-sh-el+wr]
     if np.any(q<lim[:,0]) or np.any(q>lim[:,1]):continue
     c,v,low,rp=predict(q);gap=v[:,2].min()-pp.TABLE_Z
     if not .001<gap<.009 or low<pp.TABLE_Z+.0007:continue
     clr=tree.query(v[:,:2])[0].min()
     if clr<.018 or any(np.any(np.all(np.abs((v-c0)@pp.quat_rot(rot))[:,:2]<np.array(sz[:2])+.004,axis=1)) for c0,sz,rot in rim):continue
     score=gap+abs(rp[2,0])*.025+np.linalg.norm(q[1:4]-up[1:4])*.002
     if best is None or score<best[0]:best=(score,c,v,q,up,low,clr,pan)
 assert best,'no FK reachable low-release site';_,c,v,q,up,low,clr,pan=best
 # Use measured q-to-command offset from original lift to compensate for servo tracking difference.
 rec=dict(goal_xy_m=c[:2].tolist(),predicted_min_target_height_above_table_mm=(v[:,2].min()-pp.TABLE_Z)*1000,predicted_min_jaw_clearance_mm=(low-pp.TABLE_Z)*1000,footprint_clearance_mm=clr*1000,pan_deg=np.rad2deg(pan),transport_q=(up+cmd-q0).tolist(),descent_q=(q+cmd-q0).tolist(),method='frozen native FK, pan then lower, open just above table, no retarget');path.write_text(json.dumps(rec,indent=2)+'\n');print(rec);sys.exit()
g=json.loads(path.read_text());os.environ['GOAL']=','.join(str(v) for v in g['goal_xy_m']);import pp_record as pr
# Override only the motion controller in this case process. All dynamics, grasp phases and samples stay in pp_record.
def fixed_check(ik,site0,off,zplace,heading,seed,poses,texts,rep,key):
 rep[key]=dict(goal_mm=(np.array(g['goal_xy_m'])*1000).tolist(),source='mast51.pan_goal.json native FK',adjusted=False);return pr.GOAL_XY

def place(w,robot,servo,state,rep,locs,lift,heading,opened,q0,sec,ik):
 up=np.asarray(g['transport_q']);low=np.asarray(g['descent_q']);up[5]=low[5]=pr.CLOSE;state['phase']='transport';servo.move(up,sec(4));servo.hold(sec(.3));state['phase']='place';servo.move(low,sec(2.5));servo.hold(sec(.25));rep['place_reach_held']=dict(goal_mm=(np.array(g['goal_xy_m'])*1000).tolist(),source='precomputed frozen pan/lower; never retarget');rep['before_release_xyz_m']=list(w.poses()[51][:3]);state['phase']='release';servo.move(np.r_[low[:5],opened],sec(1));servo.hold(sec(.4));
 if mode=='slide':
  import mast_withdraw
  return mast_withdraw.run(D,w,robot,servo,state,rep,opened,q0,sec,low,up)
 state['phase']='retract';servo.move(np.r_[up[:5],opened],sec(1.5));servo.move(np.r_[q0[:5],opened],sec(2))
pr.reachable_goal=fixed_check;pr._place=place;output=D/('mast51_slide.npz' if mode=='slide' else 'mast51_place.npz');assert not output.exists(),output;pr.main(str(output))
