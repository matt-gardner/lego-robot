"""1723/23: rigid base search; pinch an exposed local perimeter patch from the side.
Robot-frame X targets the opening axis, Z is the retreat. Use real hull/FK swept obstruction samples; score rather than veto neighbours. No changes to originating pile or dynamics."""
from pathlib import Path
import sys,os,math,json,collections
import numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as pp, dense_tilt as dt,pick_plan as pl,jaw_geom
T=23;root=Path(os.environ['PILE']);out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True);pile=json.loads((root/'pile.json').read_text());texts=[(root.parent/'pieces'/f"{r['part_id']}.json").read_text() for r in pile['plan']];assert pile['plan'][T]['part_id']=='803'; poses=np.asarray(pile['final_poses_xyzwxyz']);loc=[pl.dense_points(t) for t in texts];wp=pp.world_points(poses,loc);R=pp.quat_rot(poses[T,3:]);w,r=dt._robot(); q0=np.asarray(w.joints());doc=json.loads(pp.ROBOT.read_text());vol=pl.ArmVolumes(doc);fac=[jaw_geom._verts(doc,li) for li in (4,5)];g=w.arm_limits()[5];op=g[0]+float(os.environ.get('OPEN_FRAC','.3'))*(g[1]-g[0]);why=collections.Counter();plans=[];otherpts=np.vstack([o for i,o in enumerate(wp) if i!=T]);ids=np.concatenate([np.full(len(o),i) for i,o in enumerate(wp) if i!=T]);tree=cKDTree(otherpts);D=loc[T];
# Edge near the raised end or along its rails, 1..4 mm inside the physical perimeter.
patch=[]
for a,b,dx,dy in [(x,y,0,s) for s in (1,-1) for y in (s*.016,) for x in (-.04,-.032,-.024,-.016,0,.026,.038)]+[(-.048,y,-1,0) for y in (-.01,0,.01)]+[(.048,y,1,0) for y in (-.01,0,.01)]:
 edge=np.array([a,b]);v=np.array([dx,dy]); pc=edge-v*.002;lo=np.abs((D[:,:2]-pc)@v)<.003;lo &=np.abs((D[:,:2]-pc)@[-dy,dx])<.006
 if lo.sum()<3:continue
 z0,z1=D[lo,2].min(),D[lo,2].max();center=poses[T,:3]+R@np.r_[pc,(z0+z1)/2];direction=R@np.r_[v,0];direction[2]=0.;direction/=np.linalg.norm(direction);u=-R[:,2].copy(); nearby=otherpts[tree.query_ball_point(center,.018)]; crowd=((np.abs((nearby-center)@np.cross(direction,u))<.007)&((nearby-center)@direction>-.004)).sum(); patch.append((crowd,-center[2],pc,center,direction,u,z1-z0))
for _,__,pc,c,dir,u,thick in sorted(patch,key=lambda x:(x[1],x[0])):
 if os.environ.get('TIP') and not (pc[0]>.044):continue
 if os.environ.get('VISIBLE_RAIL') and not (pc[1]>.010 and pc[0]>-.041):continue
 for tilt in (40,30,50,20,10,0,-7):
  for radial in (.35,.32,.38):
   yaw=np.pi-np.arctan2(dir[1],dir[0]); co,si=np.cos(yaw),np.sin(yaw);rz=np.array([[co,-si,0],[si,co,0],[0,0,1.]]);off=np.r_[radial,0,0]-(rz@np.r_[c[:2],0]); cc=rz@c+off;rotfrom=lambda m:(m-off)@rz;pts=(otherpts@rz.T)+off
   # Grip local thickness rather than overall width; fixed pad first below at measured inner face -7.89 mm in site frame.
   e=np.array([-np.cos(np.deg2rad(tilt)),0,np.sin(np.deg2rad(tilt))]); nn=rz@u;nn-=e*(e@nn);nn/=np.linalg.norm(nn)
   for sign in (1,-1):
    ax=nn*sign;rot=np.column_stack([ax,np.cross(e,ax),e]);h=0.; # no heading offset needed with explicit rot
    contact=cc+ax*(.0079-thick/2-.0015)+e*.001
    def ik(pos,seed):
     q,ep,er,ok=r.ik(w,'grasp',pos.tolist(),h,seed=list(map(float,seed)),desired_rot=rot.tolist());return np.asarray(q[:5]) if ok else None
    at=ik(contact,q0)
    if at is None:why['at']+=1;continue
    ab=None
    for dz in np.arange(.05,.0149,-.0025):
     ab=ik(contact+e*dz,np.r_[at,op]);
     if ab is not None:break
    if ab is None:why['approach']+=1;continue
    lift=None
    for dzl in np.arange(.05,.0149,-.005):
     lift=ik(contact+[0,0,dzl],np.r_[at,op]);
     if lift is not None:break
    if lift is None:why['lift']+=1;continue
    seg=lambda a,b,n:np.linspace(a,b,n); qs=np.concatenate((seg(np.r_[q0[:5],op],np.r_[ab,op],14),seg(np.r_[ab,op],np.r_[at,op],12),seg(np.r_[at,op],np.r_[at,g[0]],5))); hit=collections.Counter();mn=1.
    for qi in qs:
     links=w.arm_fk(qi.tolist());ref=np.asarray(links[4][:3]);ind=tree.query_ball_point(rotfrom(ref),.13);hits,who=vol.hits(links,pts[ind]);hit.update(ids[np.asarray(ind,dtype=int)[hits]].tolist());
     for ix,li in enumerate((4,5)):
      L=links[li];mn=min(mn,float((np.asarray(L[:3])+fac[ix]@pp.quat_rot(L[3:]).T)[:,2].min()))
    score=(max(0,pp.TABLE_Z-mn)*1e3,len(hit),sum(hit.values()));rec=dict(status='ok',target=T,part='803',stage='local_edge',PILE_YAW_DEG=repr(float(np.degrees(yaw))),OFFX=repr(float(off[0])),OFFY=repr(float(off[1])),local_xy_mm=(pc*1e3).tolist(),thickness_mm=thick*1e3,minimum_jaw_height_mm=mn*1e3,table_z_mm=-3.,swept_neighbour_sample_hits=dict(hit),approach_tilt_deg=tilt,radius_m=radial,jaw_sign=sign,score=score,TILT_JSON=json.dumps(dict(contact=contact.tolist(),n=e.tolist(),u=ax.tolist(),rot=rot.tolist(),heading=0.,lift_up=True,pad_depth_mm=3.,jaw_clear_mm=1.5,plane_dev_deg=0.)));plans.append((score,rec));
    if len(plans)==1 or score==min(s for s,_ in plans):
     (out/'edge.json').write_text(json.dumps(rec,indent=1)+'\n');print('best',score,pc*1e3,tilt,radial,sign,flush=True)
    if score==(0,0,0):sys.exit(0)
print('why',why,flush=True)
