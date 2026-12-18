"""Pinch the 1x8 on its side faces, approaching its low, protruding end axially from outside the pile."""
from pathlib import Path
import sys,os,math,json,numpy as np
from collections import Counter
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as pp,dense_tilt as dt,pick_plan as pl,jaw_geom
p=Path(os.environ['PILE']);T=int(os.environ.get('END_TARGET','59'));d=json.loads((p/'pile.json').read_text());pose=np.asarray(d['final_poses_xyzwxyz']); texts=[(p.parent/'pieces'/f"{v['part_id']}.json").read_text() for v in d['plan']];part=d['plan'][T]['part_id'];assert (T,part) in ((59,'925p0h'),(54,'3067ap08'),(22,'3004p20')); loc=[pl.dense_points(t) for t in texts];wp=pp.world_points(pose,loc);S=loc[T];R=pp.quat_rot(pose[T,3:]);w,r=dt._robot();q0=np.asarray(w.joints());lim=w.arm_limits()[5];op=lim[0]+float(os.environ['OPEN_FRAC'])*(lim[1]-lim[0]);doc=json.loads(pp.ROBOT.read_text());vol=pl.ArmVolumes(doc);fac=[jaw_geom._verts(doc,i) for i in (4,5)];other=np.concatenate([x for i,x in enumerate(wp) if i!=T]);ids=np.concatenate([np.full(len(x),i) for i,x in enumerate(wp) if i!=T]);tr=cKDTree(other);dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True);best=None; end=int(os.environ.get('END_SIGN','-1'))
import time
started=time.monotonic(); budget=float(os.environ.get('PLAN_SECONDS','3600'))
for cx in ({54:(.019,.015,.021),22:(.005,.003,.006),59:(.027,.022,.030)}[T]):
 cc=pose[T,:3]+R@np.array([end*cx,-.001,-.0048]); v=end*R[:,0];yaw0=np.pi-np.arctan2(v[1],v[0]);
 for skew in ((60,-60,35,-35,0) if os.environ.get('ANGLE_FIRST') else (0,-15,15,-30,30)):
  yaw=yaw0+np.deg2rad(skew);co,si=np.cos(yaw),np.sin(yaw);rz=np.array([[co,-si,0],[si,co,0],[0,0,1.]]);
  for tilt in ((60,35,75) if os.environ.get('ANGLE_FIRST') else (35,50,20,65,10,75)):
   e=np.array([-np.cos(np.deg2rad(tilt)),0.,np.sin(np.deg2rad(tilt))]);
   for rad in ((.33,) if os.environ.get('ANGLE_FIRST') else (.30,.27,.33,.23,.36)):
    off=np.r_[rad,0,0]-rz@np.r_[cc[:2],0];ctr=rz@cc+off;near=(other@rz.T)+off
    if np.min(np.linalg.norm(near[:,:2]-[.0388,0],axis=1))<.080:continue # no base on pile
    for sign in (-1,1):
     if time.monotonic()-started>budget:sys.exit(0 if best is not None else 2)
     ax=(rz@R[:,2])*sign;ax-=e*(ax@e);ax/=np.linalg.norm(ax);rot=np.column_stack([ax,np.cross(e,ax),e]);h=float(np.arctan2(ax[1],ax[0]));contact=ctr+ax*(.0079-.0048-.0015)+e*.002
     def ik(pos,seed):
      q,_,_,ok=r.ik(w,'grasp',pos.tolist(),h,seed=list(map(float,seed)),desired_rot=rot.tolist());return np.asarray(q[:5]) if ok else None
     at=ik(contact,q0)
     if at is None:continue
     for dz in np.arange(.05,.0149,-.0025):
      ab=ik(contact+e*dz,np.r_[at,op]);
      if ab is not None:break
     if ab is None:continue
     lift=ik(contact+np.r_[0,0,.03],np.r_[at,op]);
     if lift is None:continue
     qs=np.concatenate((np.linspace(np.r_[q0[:5],op],np.r_[ab,op],12),np.linspace(np.r_[ab,op],np.r_[at,op],12),np.linspace(np.r_[at,op],np.r_[at,lim[0]],5)));hits=Counter();mn=1
     for qi in qs:
      L=w.arm_fk(qi.tolist());refp=np.asarray(L[4][:3]);ind=tr.query_ball_point((refp-off)@rz,.14);hm,_=vol.hits(L,near[ind]);hits.update(ids[np.asarray(ind,dtype=int)[hm]].tolist());
      for ix,li in enumerate((4,5)):
       l=L[li];mn=min(mn,float((np.asarray(l[:3])+fac[ix]@pp.quat_rot(l[3:]).T)[:,2].min()))
     score=(round(max(0,pp.TABLE_Z-mn)*1e3,1),sum(hits.values()));rec=dict(status='ok',part=part,target=T,mode='end_approach_sidewalls',PILE_YAW_DEG=repr(float(np.degrees(yaw))),OFFX=repr(float(off[0])),OFFY=repr(float(off[1])),local_x_mm=float(end*cx*1000),local_width_mm=9.6,gripper_at_open_rad=op,score=score,other_hit_samples=hits,minimum_jaw_height_mm=mn*1e3,approach_deg=tilt,TILT_JSON=json.dumps(dict(contact=contact.tolist(),rot=rot.tolist(),n=e.tolist(),u=ax.tolist(),heading=h,pad_depth_mm=5.,jaw_clear_mm=1.5,plane_dev_deg=0.,lift_up=True)))
     if best is None or score<best:
      best=score;(dest/'end.json').write_text(json.dumps(rec,indent=1)+'\n');print(score,cx,sign,rad,tilt,flush=True)
     if score==(0,0):sys.exit(0)
