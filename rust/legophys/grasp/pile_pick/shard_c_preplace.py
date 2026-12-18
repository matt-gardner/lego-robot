"""No-step feasibility screen: actual 2 ms robot at chosen placement, real swept-jaw contacts, clear rigid landing, complete carry+descent IK."""
import json,math,os,time
from pathlib import Path
import numpy as np
import pile_pick as p,pick_plan

def screen(out,choices):
 clock=time.monotonic(); import pp_record as rec
 w,robot,pj,texts,_=p.build();T=int(os.environ['TARGET']);q0=np.asarray(w.joints());P=np.asarray(w.poses());local=[p.shape_points(t) for t in texts];W=p.world_points(P,local);me=W[T];others=np.vstack([x for k,x in enumerate(W) if k!=T]);lo,hi=me.min(0),me.max(0);c=(lo+hi)/2;R=p.quat_rot(P[T,3:]);yaw=math.atan2(R[1,0],R[0,0]);pts=pick_plan.dense_points(texts[T])@R.T+P[T,:3];diag=[];good=None
 for k,hd in enumerate((yaw+np.pi/2,yaw-np.pi/2,yaw,yaw+np.pi)):
  contact,half=pick_plan.grasp_contact(pts,hd)
  if contact is None:continue
  def ik(pos,heading,seed):
   q,e,_,ok=robot.ik(w,'grasp',list(map(float,pos)),float(heading),seed=list(map(float,seed)));return (np.array(q[:5]) if ok else None),e
  at,_=ik(contact,hd,q0)
  if at is None:continue
  for dz in np.arange(.05,.014,-.0025):
   above,_=ik(contact+np.array([0,0,dz]),hd,np.r_[at,q0[5]])
   if above is not None:break
  else:continue
  site=np.array(robot.site_pose(w,'grasp',np.r_[above,rec.CLOSE].tolist())[:3]);zland=contact[2]+p.TABLE_Z-lo[2]-.0005;off=contact[:2]-P[T,:2];rad=float(np.linalg.norm(me[:,:2]-P[T,:2],axis=1).max())
  for g in choices:
   clear=float(np.linalg.norm(others[:,:2]-g,axis=1).min()-rad)
   if clear<.004:continue
   qt,qd,fails=rec.place_path(ik,site,off,g,zland,hd,np.r_[above,rec.CLOSE]);diag.append(dict(heading_idx=k,goal=g.tolist(),clearance_mm=clear*1000,failure=fails[:1]));
   if not fails:
    good=dict(heading_idx=k,goal=g.tolist(),target_part=pj['plan'][T]['part_id'],clearance_mm=clear*1000,contact_xyz=contact.tolist(),approach_lift_mm=dz*1000,transport_steps=len(qt),descent_steps=len(qd),same_world_heading=True);break
   if time.monotonic()-clock>35:break
  if good or time.monotonic()-clock>35:break
 doc=dict(passed=bool(good),chosen=good,screened=diag,wall_seconds=time.monotonic()-clock,physics_ticks=0,source='kinematic preflight before task freeze; real contact and actual held offset still evaluated during trajectory');(out/'place_preflight.json').write_text(json.dumps(doc,indent=2));return good
