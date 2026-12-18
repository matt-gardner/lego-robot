"""One fixed-goal intact-pile PLACE, seed 1727 body 82. First plan a reachable flat landing with native FK; do not change destination after lift. Controller and task-level goal explicitly include same stud face up and <=5 deg from table normal."""
import os,sys,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
D=Path(sys.argv[1]);mode=sys.argv[2];plan=json.loads((D/'base82.fitted.json').read_text());assert plan['target']==82 and plan['part']=='3334';os.environ.update({k:plan[k] for k in ('TILT_JSON','PILE_YAW_DEG','OFFX','OFFY')});os.environ.update(TARGET='82',REORIENT='0',GRASP_ONLY='0',OPEN_FRAC='.12');P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import dense_tilt as dt,pile_pick as pp,jaw_geom
f=D/'base82.frozen.json';T=82
if mode=='plan':
 assert not f.exists();w,r=dt._robot();d=np.load(D/'base82_grasp.npz');i=np.argmin(abs(d['t']-9.1));L=d['links'][i,4];R=pp.quat_rot(L[3:]);b=d['bodies'][i,T];local=(b[:3]-L[:3])@R;axes=R.T@pp.quat_rot(b[3:]);sign=float(np.sign(pp.quat_rot(d['bodies'][0,T,3:])[2,2]));locs=[pp.shape_points(s) for s in json.loads(str(d['texts']))];lo=locs[T].min(0);hi=locs[T].max(0);bounds=np.array([[a,y,z] for a in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]);other=np.vstack([v for k,v in enumerate(pp.world_points(d['bodies'][0],locs)) if k!=T]);rim=json.loads(str(d['rim']));q0=d['q'][i];cmd=d['cmd'][round(9.1/.002)-1];lim=np.array(w.arm_limits());doc=json.loads(pp.ROBOT.read_text());jaw={k:jaw_geom._verts(doc,k) for k in (4,5)}
 def pose(q):
  L=w.arm_fk(q.tolist())[4];R=pp.quat_rot(L[3:]);return L[:3]+R@local,R@axes
 reasons={'kinematic_or_jaw_clearance':0,'occupied_footprint':0,'rim_intersection':0};tested=0
 for pan,rad,z in ((k,a,z) for k in (-45,45,-60,60,-72,72) for a in (0,-.025,.025) for z in (.012,.016,.020)):
  up=q0.copy();up[0]+=np.deg2rad(pan);c,a=pose(up);goal=c[:2]*(1+rad/np.linalg.norm(c[:2]));desired=np.r_[goal,pp.TABLE_Z+z];
  def fun(v):
   c,ax=pose(np.r_[v,q0[5]]);return np.r_[(c-desired)*100,(sign*ax[:,2]-[0,0,1.])*2,(v-up[:5])*.001]
  opt=least_squares(fun,up[:5],bounds=(lim[:5,0]+.001,lim[:5,1]-.001),max_nfev=70);low=np.r_[opt.x,q0[5]];c,ax=pose(low);pred=bounds@ax.T+c;tilt=np.rad2deg(np.arccos(np.clip(sign*ax[2,2],-1,1)));gap=pred[:,2].min()-pp.TABLE_Z;L=w.arm_fk(low.tolist());jg=min((jaw[k]@pp.quat_rot(L[k][3:]).T+L[k][:3])[:,2].min() for k in jaw)-pp.TABLE_Z
  tested+=1
  if np.linalg.norm(c[:2]-goal)>.002 or tilt>4 or not .001<gap<.024 or jg<.001:reasons['kinematic_or_jaw_clearance']+=1;continue
  # Expanded landed rectangle, including interior, not just corner distances.
  rot2=ax[:2,:2];near=(other[:,:2]-goal)@np.linalg.inv(rot2).T
  if np.any(np.all((near>lo[:2]-.012)&(near<hi[:2]+.012),axis=1)):reasons['occupied_footprint']+=1;continue
  grid=np.array([[x,y,0] for x in np.linspace(lo[0],hi[0],25) for y in np.linspace(lo[1],hi[1],25)])@ax.T+c
  if any(np.any(np.all(np.abs((grid-c0)@pp.quat_rot(qr))[:,:2]<np.array(sz[:2])+.008,axis=1)) for c0,sz,qr in rim):reasons['rim_intersection']+=1;continue
  rec=dict(goal_xy_m=goal.tolist(),orientation='same original upper face up, <=5 degrees from world vertical, yaw free',upper_face_body_z_sign=sign,xy_tolerance_mm=10,rest_height_tolerance_mm=1,angle_tolerance_deg=5,goal_frozen_before_run=True,goal_postlift_change_allowed=False,predicted_release_tilt_deg=tilt,predicted_target_table_gap_mm=gap*1000,predicted_pad_clearance_mm=jg*1000,high_q=cmd.tolist(),transport_q=(up+cmd-q0).tolist(),descent_q=(low+cmd-q0).tolist(),expected_first_lift_xyz_m=d['bodies'][np.argmin(abs(d['t']-7.6)),T,:3].tolist(),expected_high_xyz_m=b[:3].tolist());f.write_text(json.dumps(rec,indent=2)+'\n');print(rec);sys.exit(0)
 rec=dict(status='no_reachable_clear_goal_in_bounded_preflight',tested=tested,reasons=reasons,required_final_face='same upper face <=5deg from vertical',place_command_started=False);(D/'base82.place_preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(rec);sys.exit(2)
g=json.loads(f.read_text());goal=np.array(g['goal_xy_m']);os.environ['GOAL']=','.join(str(v) for v in goal);import pp_record as pr

def check(ik,site0,off,zplace,heading,seed,poses,texts,rep,key):
 rep[key]=dict(goal_mm=(goal*1000).tolist(),source='base82.frozen.json',orientation=g['orientation']);return pr.GOAL_XY

def place(w,robot,servo,state,rep,locs,lift,heading,opened,q0,sec,ik):
 delta=float(np.linalg.norm(np.asarray(w.poses()[T][:3])-g['expected_first_lift_xyz_m'])*1000);rep['first_lift_preflight_check_mm']=delta;assert delta<2,'actual held pose stale vs frozen plan';state['phase']='lift';servo.move(g['high_q'],sec(1.2));servo.hold(sec(.3));delta=float(np.linalg.norm(np.asarray(w.poses()[T][:3])-g['expected_high_xyz_m'])*1000);rep['place_reach_held']=dict(goal_mm=(goal*1000).tolist(),actual_high_xyz_deviation_mm=delta,retargeted=False);assert delta<2,'actual high pose stale vs frozen plan';state['phase']='transport';servo.move(g['transport_q'],sec(4.5));servo.hold(sec(.3));state['phase']='place';servo.move(g['descent_q'],sec(3));servo.hold(sec(.4));rep['before_release_xyz_m']=list(w.poses()[T][:3]);state['phase']='release';servo.move(np.r_[g['descent_q'][:5],opened],sec(1));servo.hold(sec(.4));import mast_withdraw; mast_withdraw.run(D,w,robot,servo,state,rep,opened,q0,sec,np.array(g['descent_q']),np.array(g['transport_q']),target=T,tag='base82_place')
pr.reachable_goal=check;pr._place=place;out=D/'base82_place.npz';assert not out.exists();pr.main(str(out))
