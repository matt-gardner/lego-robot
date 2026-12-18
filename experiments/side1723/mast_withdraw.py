"""One 1728/51 withdrawal test, identical goal/transport/descent to original. Unload the fixed pad toward the table and withdraw it horizontally before returning home."""
import json,sys,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import pile_pick as pp,jaw_geom

def run(D,w,robot,servo,state,rep,opened,q0,sec,low,up,target=51,tag='mast51_slide'):
 orig=servo.on_tick;log=[];stage=['opened_before_withdraw'];doc=json.loads(pp.ROBOT.read_text());verts={k:jaw_geom._verts(doc,k) for k in (4,5)}
 def sample():
  orig(); c={int(a) for a,b,*_ in w.current_arm_contacts() if int(b)==target+1}; log.append([float(w.time),stage[0],4 in c,5 in c,list(w.poses()[target][:3])])
 servo.on_tick=sample; sample();qstart=np.asarray(w.joints());cmd0=servo.cmd.copy();lim=np.asarray(w.arm_limits());s=np.asarray(robot.site_pose(w,'grasp',qstart.tolist()));R=pp.quat_rot(s[3:]);e=R[:,2].copy();e[2]=0.;e/=np.linalg.norm(e[:2]);
 def hullz(q):
  links=w.arm_fk(q.tolist());return min(float((verts[k]@pp.quat_rot(links[k][3:]).T+links[k][:3])[:,2].min()) for k in verts)
 initial_gap=hullz(qstart)-pp.TABLE_Z;drop=max(0.,min(.012,initial_gap-.0015));qs=[];q=qstart.copy();worst=1.;tracking=cmd0-qstart
 for retreat,down in [(0,drop*.5),(0,drop)]+[(r,drop) for r in (.005,.01,.015,.020,.025,.03)]:
  desired=s[:3]+retreat*e-np.array([0,0,down]);
  def fun(v):
   v=np.r_[v,qstart[5]];x=np.asarray(robot.site_pose(w,'grasp',v.tolist()));return np.r_[(x[:3]-desired)*500,Rotation.from_matrix(R.T@pp.quat_rot(x[3:])).as_rotvec()*8,(v[:5]-q[:5])*.02]
  res=least_squares(fun,q[:5],bounds=(lim[:5,0]+.0001,lim[:5,1]-.0001),max_nfev=60);qn=np.r_[res.x,qstart[5]];ep=np.linalg.norm(np.asarray(robot.site_pose(w,'grasp',qn.tolist())[:3])-desired);mn=min(hullz(v) for v in np.linspace(q,qn,5))-pp.TABLE_Z
  if ep>.0015 or mn<.0005:break
  worst=min(worst,mn);qs.append(np.r_[qn[:5]+tracking[:5],opened]);q=qn
 rep['withdraw_waypoints']=len(qs);rep['initial_pad_clearance_mm']=initial_gap*1e3;rep['min_predicted_pad_clearance_mm']=worst*1e3 if qs else None;rep['withdraw_direction']=e.tolist(); assert len(qs)>=4,'no safe pad slide path; do not silently substitute original retraction'
 stage[0]='lower_fixed_pad';servo.path(qs[:2],sec(.9));servo.hold(sec(.25));stage[0]='slide_fixed_pad_out';servo.path(qs[2:],sec(1.6));servo.hold(sec(.5));stage[0]='return_home';state['phase']='retract';servo.move(np.r_[q0[:5],opened],sec(2.2));sample();servo.on_tick=orig
 rec={}
 for st in dict.fromkeys(a[1] for a in log):
  rows=[a for a in log if a[1]==st];rec[st]=dict(ticks=len(rows),start_s=rows[0][0],end_s=rows[-1][0],fixed_contact_ticks=sum(a[2] for a in rows),moving_contact_ticks=sum(a[3] for a in rows),last_fixed_contact_s=max([a[0] for a in rows if a[2]],default=None),start_xyz_m=rows[0][4],end_xyz_m=rows[-1][4]);
 rep['withdraw_contacts']=rec;(D/(tag+'.withdraw.json')).write_text(json.dumps(rec,indent=2)+'\n')
