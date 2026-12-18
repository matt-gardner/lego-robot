"""Wide local end-section pinch. Measured real jaw opening vs 32 mm frame, IK and swept geometry."""
from pathlib import Path
import sys,os,math,json,numpy as np
from collections import Counter
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as pp,dense_tilt as dt,pick_plan as pl,jaw_geom
p=Path(os.environ['PILE']);T=23;d=json.loads((p/'pile.json').read_text());pose=np.asarray(d['final_poses_xyzwxyz']); texts=[(p.parent/'pieces'/f"{v['part_id']}.json").read_text() for v in d['plan']]; loc=[pl.dense_points(t) for t in texts];wp=pp.world_points(pose,loc);S=loc[T];R=pp.quat_rot(pose[T,3:]);w,r=dt._robot();q0=np.asarray(w.joints());lim=w.arm_limits()[5];op=lim[0]+.3*(lim[1]-lim[0]);doc=json.loads(pp.ROBOT.read_text());vol=pl.ArmVolumes(doc);fac=[jaw_geom._verts(doc,i) for i in (4,5)];other=np.concatenate([x for i,x in enumerate(wp) if i!=T]);ids=np.concatenate([np.full(len(x),i) for i,x in enumerate(wp) if i!=T]);tr=cKDTree(other);dest=Path(sys.argv[1]);dest.mkdir(exist_ok=True,parents=True);best=None;dep=float(os.environ.get('DEPTH_MM','3.8'))*.001;ref=pose[T,:3];
for cx in (.039,.034,.027,-.039):
 sec=S[np.abs(S[:,0]-cx)<.006];width=np.ptp(sec[:,1]);u0=-R[:,2];gx0=R[:,1];c0=ref+R@np.array([cx,0,sec[:,2].min()]);
 for yaw0 in [np.pi-np.arctan2(u0[1],u0[0]),-np.arctan2(u0[1],u0[0]),np.pi-np.arctan2(R[1,0],R[0,0])]:
  co,si=np.cos(yaw0),np.sin(yaw0);rz=np.array([[co,-si,0],[si,co,0],[0,0,1.]]);yaw=float(np.degrees(yaw0));
  for radial in (.22,.19,.25):
   off=np.r_[radial,0,0]-rz@np.r_[c0[:2],0];ctr=rz@c0+off;u=rz@u0;u=np.array([u[0],0,u[2]]);u/=np.linalg.norm(u);near=(other@rz.T)+off
   for sign in (1,-1):
    ax=rz@gx0*sign;ax-=u*(ax@u);ax/=np.linalg.norm(ax);rot=np.column_stack([ax,np.cross(u,ax),u]);h=float(np.arctan2(ax[1],ax[0]));contact=ctr-ax*(width/2+.0015-.0079)+u*(.0084-dep)
    def ik(pos,seed):
     q,_,_,ok=r.ik(w,'grasp',pos.tolist(),h,seed=list(map(float,seed)),desired_rot=rot.tolist());return np.asarray(q[:5]) if ok else None
    at=ik(contact,q0)
    if at is None:continue
    ab=None
    for dz in np.arange(.05,.0149,-.0025):
     ab=ik(contact+u*dz,np.r_[at,op]);
     if ab is not None:break
    if ab is None:continue
    qs=np.concatenate((np.linspace(np.r_[q0[:5],op],np.r_[ab,op],12),np.linspace(np.r_[ab,op],np.r_[at,op],12),np.linspace(np.r_[at,op],np.r_[at,lim[0]],5)));hits=Counter();mn=1
    for qi in qs:
     L=w.arm_fk(qi.tolist());refp=np.asarray(L[4][:3]);ind=tr.query_ball_point((refp-off)@rz,.14);hm,_=vol.hits(L,near[ind]);hits.update(ids[np.asarray(ind,dtype=int)[hm]].tolist());
     for ix,li in enumerate((4,5)):
      l=L[li];mn=min(mn,float((np.asarray(l[:3])+fac[ix]@pp.quat_rot(l[3:]).T)[:,2].min()))
    score=(round(max(0,pp.TABLE_Z-mn)*1e3,1),len(hits),sum(hits.values()));rec=dict(status='ok',part='803',target=23,mode='top_end_section',PILE_YAW_DEG=repr(yaw),OFFX=repr(float(off[0])),OFFY=repr(float(off[1])),local_x_mm=float(cx*1000),local_width_mm=width*1000,gripper_at_open_rad=op,score=score,other_hit_samples=hits,minimum_jaw_height_mm=mn*1e3,TILT_JSON=json.dumps(dict(contact=contact.tolist(),rot=rot.tolist(),n=u.tolist(),u=u.tolist(),heading=h,pad_depth_mm=dep*1000,jaw_clear_mm=1.5,plane_dev_deg=0.)))
    if best is None or score<best:
     best=score;(dest/'wide.json').write_text(json.dumps(rec,indent=1)+'\n');print(score,cx,sign,radial,flush=True)
    if score==(0,0,0):sys.exit(0)
