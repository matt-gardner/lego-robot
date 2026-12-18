"""One actual-held-pose placement from intact 1725. FK predicts the original brick orientation at a nearby landing, then immutable goals precede the carry. No retarget and never reuses a dynamics state."""
from pathlib import Path
import sys,os,json,math,numpy as np
from scipy.spatial import cKDTree
D=Path(sys.argv[1]);mode=sys.argv[2];plan=json.loads((D/'end55/wide.json').read_text());T=55;assert plan['target']==T and plan['part']=='3010pzb';os.environ.update({k:plan[k] for k in ('TILT_JSON','PILE_YAW_DEG','OFFX','OFFY')});os.environ.update(TARGET='55',REORIENT='0',GRASP_ONLY='0',OPEN_FRAC='.13');P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import dense_tilt as dt,pile_pick as pp,jaw_geom
f=D/'bat55.easy_goal.json';
if mode=='plan':
 assert not f.exists();w,r=dt._robot();d=np.load(D/'bat55_place.npz');i=np.argmin(abs(d['t']-7.6));assert abs(d['t'][i]-7.6)<1e-6;Q=d['q'][i];cmd=d['cmd'][round(7.6/.002)-1];L=d['links'][i,4];R=pp.quat_rot(L[3:]);b=d['bodies'][i,T];local=(b[:3]-L[:3])@R;axes=R.T@pp.quat_rot(b[3:]);initR=pp.quat_rot(d['bodies'][0,T,3:]);upaxis=int(np.argmax(abs(initR[2])));sign=float(np.sign(initR[2,upaxis]));verts=[pp.shape_points(s) for s in json.loads(str(d['texts']))];part=verts[T];other=np.vstack([o for k,o in enumerate(pp.world_points(d['bodies'][i],verts)) if k!=T]);tree=cKDTree(other[:,:2]);doc=json.loads(pp.ROBOT.read_text());jv={k:jaw_geom._verts(doc,k) for k in (4,5)};rim=json.loads(str(d['rim']));lim=np.asarray(w.arm_limits());best=None
 for pan in np.deg2rad([10,-10,16,-16,24,-24,33,-33]):
  up=Q.copy();up[0]+=pan;us=np.asarray(r.site_pose(w,'grasp',up.tolist()));rot=pp.quat_rot(us[3:]);h=math.atan2(rot[1,0],rot[0,0]);seed=up.copy();path=[]
  for dz in np.arange(.003,.0601,.003):
   q,_,_,ok=r.ik(w,'grasp',(us[:3]-[0,0,dz]).tolist(),h,seed=seed.tolist(),desired_rot=rot.tolist());
   if not ok:break
   seed=np.r_[q[:5],Q[5]];links=w.arm_fk(seed.tolist());la=links[4];ra=pp.quat_rot(la[3:]);c=la[:3]+ra@local;rp=ra@axes;pv=part@rp.T+c;gap=pv[:,2].min()-pp.TABLE_Z;low=min((jv[k]@pp.quat_rot(links[k][3:]).T+links[k][:3])[:,2].min() for k in jv)-pp.TABLE_Z;path.append((seed+cmd-Q).tolist());
   if gap<.0005 or low<.001:break
   if gap>.006 or np.linalg.norm(c[:2]-b[:2])<.034:continue
   if tree.query(pv[:,:2])[0].min()<.016 or any(np.any(np.all(np.abs((pv-c0)@pp.quat_rot(qr))[:,:2]<np.array(sz[:2])+.006,axis=1)) for c0,sz,qr in rim):continue
   score=abs(pan)*.002+gap; rec=dict(goal_xy_m=c[:2].tolist(),first_lift_xyz_m=b[:3].tolist(),first_lift_q_rad=Q.tolist(),pan_angle_deg=math.degrees(pan),transport_q=(up+cmd-Q).tolist(),descent_path=list(path),same_up_face_axis=upaxis,same_up_face_sign=sign,xy_tolerance_mm=10,final_orientation_tol_deg=5,rest_height_tol_mm=1,goal_binding='from independently measured held pose at 7.6 s, before carry and before fresh intact-pile execution',clearance_mm=float(tree.query(pv[:,:2])[0].min()*1000),target_table_gap_mm=gap*1000,jaw_table_clearance_mm=low*1000)
   if best is None or score<best[0]:best=(score,rec)
 assert best,'no reachable clear destination found in bounded pan/lower screen';f.write_text(json.dumps(best[1],indent=2)+'\n');print({k:v for k,v in best[1].items() if k!='descent_path'});sys.exit()
g=json.loads(f.read_text());goal=np.asarray(g['goal_xy_m']);os.environ['GOAL']=','.join(str(v) for v in goal);import pp_record as pr

def check(ik,site0,off,zplace,heading,seed,poses,texts,rep,key):rep[key]=dict(goal_mm=(goal*1000).tolist(),source='unchanged bat55.easy_goal.json');return pr.GOAL_XY

def place(w,robot,servo,state,rep,locs,lift,heading,opened,q0,sec,ik):
 err=np.linalg.norm(np.array(w.poses()[T][:3])-g['first_lift_xyz_m'])*1000;links=sorted({int(a) for a,b,*_ in w.current_arm_contacts() if int(b)==T+1});rep['place_reach_held']=dict(goal_mm=(goal*1000).tolist(),target_xyz_delta_from_measured_lift_mm=err,links=links);assert err<1 and {4,5}.issubset(links),'unconfirmed grip at actual held pose';up=np.array(g['transport_q']);path=np.array(g['descent_path']);up[5]=pr.CLOSE;path[:,5]=pr.CLOSE;state['phase']='transport';servo.move(up,sec(4));servo.hold(sec(.3));state['phase']='place';servo.path(path,sec(2));servo.hold(sec(.3));rep['before_release_xyz_m']=list(w.poses()[T][:3]);state['phase']='release';servo.move(np.r_[path[-1,:5],opened],sec(1));servo.hold(sec(.5));rep['after_release_xyz_m']=list(w.poses()[T][:3]);state['phase']='retract';servo.move(np.r_[up[:5],opened],sec(1.5));servo.move(np.r_[q0[:5],opened],sec(2))
pr._place=place;pr.reachable_goal=check;dst=D/'bat55_easy.npz';assert not dst.exists();pr.main(str(dst))
