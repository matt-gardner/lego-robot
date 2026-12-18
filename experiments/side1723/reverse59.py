"""Single 1723/59 backward planner. Screen paired-pad poses in the original pile first. For survivors, back out in Cartesian space; check home connector and all links; reverse saved waypoints."""
from pathlib import Path
import sys,os,math,json,time,itertools,collections
import numpy as np
from scipy.spatial import cKDTree,ConvexHull
P=Path(__file__).resolve().parents[2]/'rust/legophys/grasp/pile_pick';sys.path.insert(0,str(P));import pile_pick as pp,dense_tilt as dt,pick_plan as pl
from push_try import load
p=Path(os.environ['PILE']);out=Path(sys.argv[1]);T=59;pj,pose,texts=load(p);assert pj['plan'][T]['part_id']=='925p0h';w,r=dt._robot();q0=np.array(w.joints());lim=w.arm_limits()[5];op=float(os.environ.get('QOPEN','0.015'));q0[5]=op;doc=json.loads(pp.ROBOT.read_text());vol=pl.ArmVolumes(doc);R=pp.quat_rot(pose[T,3:]);ct=pose[T,:3];wd=pp.world_points(pose,[pl.dense_points(t) for t in texts]);pts=np.vstack(wd);ids=np.concatenate([np.full(len(x),i) for i,x in enumerate(wd)]);tree=cKDTree(pts);small=pts[tree.query_ball_point(ct,.14)]
# Local jaw-only screening is invariant to base placement. Every convex measured jaw leaf is retained. Full-link sweep uses all supported robot leaf types below.
L=w.arm_fk(q0.tolist());sp=r.site_pose(w,'grasp',q0.tolist());rs=pp.quat_rot(sp[3:]);jaw=[]
for li in (4,5):
 for G in doc['description']['links'][li]:
  if G['kind']!='mesh':continue
  verts=(np.array(G['vertices']).reshape(-1,3)@pp.quat_rot(G['pose']['quat']).T+G['pose']['xyz'])@pp.quat_rot(L[li][3:]).T+L[li][:3];verts=(verts-sp[:3])@rs;H=ConvexHull(verts);jaw.append((verts.min(0),verts.max(0),H.equations,verts))
start=time.monotonic();why=collections.Counter();best=None;tests=0;good=0;bad=collections.Counter();budget=float(os.environ.get('BUDGET','100'));TLOC=pl.dense_points(texts[T]);
def clear(z,A):
 local=(small-z)@A
 for lo,hi,eq,v in jaw:
  near=local[np.all((local>=lo-.0002)&(local<=hi+.0002),axis=1)];
  if len(near) and np.any(np.max(near@eq[:,:3].T+eq[:,3],axis=1)<.00015):return False
  if np.min((v@A.T+z)[:,2]) < pp.TABLE_Z+.0002:return False
 return True

def placement(z,A,retreat):
 global good
 az=np.arctan2(A[1,2],A[0,2]);yaw=float(np.pi-az);co,si=np.cos(yaw),np.sin(yaw);rz=np.array([[co,-si,0],[si,co,0],[0,0,1.]]);Rot=rz@A;h=float(np.arctan2(Rot[1,0],Rot[0,0]));
 for rad in (.28,.32,.24,.36,.20):
  off=np.array([rad,0,0])-rz@np.r_[z[:2],0];qprev=q0.copy();path=[]
  def ok(q):
   links=w.arm_fk(q.tolist());
   for li,k,pos,rg,data,br in vol.geoms:
    l=links[li];lr=pp.quat_rot(l[3:]);c=np.array(l[:3])+lr@pos;ind=tree.query_ball_point((c-off)@rz,float(br));
    if not ind:continue
    loc=((pts[ind]@rz.T+off)-c)@(lr@rg)
    if k=='mesh':hit=data.find_simplex(loc)>=0
    elif k=='box':hit=np.all(np.abs(loc)<=data+pl.SWEPT_MARGIN,axis=1)
    else:
     rr,hl=data;arr=loc.copy();arr[:,2]-=np.clip(loc[:,2],-hl,hl);hit=np.linalg.norm(arr,axis=1)<=rr+pl.SWEPT_MARGIN
    if np.any(hit):bad[int(ids[np.asarray(ind)[np.argmax(hit)]])]+=1;return False
   return True
  def segment(a,b):return all(ok(x) for x in np.linspace(a,b,max(2,int(np.max(np.abs(b-a))/.025)+2))[1:])
  for zz in retreat:
   xyz=rz@zz+off;q,_,_,yes=r.ik(w,'grasp',xyz.tolist(),h,seed=qprev.tolist(),desired_rot=Rot.tolist());qq=np.r_[q[:5],op]
   if not yes or not ok(qq) or (path and not segment(qprev,qq)):break
   path.append(qq.tolist());qprev=qq
  else:
   if ok(q0) and segment(qprev,q0):return dict(yaw_deg=float(np.degrees(yaw)),offset=off.tolist(),rot=Rot.tolist(),heading=h,contact=(rz@z+off).tolist(),qopen=op,forward_waypoints=[q0.tolist()]+path[::-1],retreat_mm=1000*np.linalg.norm(retreat[-1]-retreat[0]))
 return None
# Opposite side faces (local Z) or opposite top/bottom (Y). Search axial and upward escapes; jaws land on solid wall and its opposite wall.
for angle in (50,25,75,0,100,140,165,115):
 for ax in (2,1):
  ort=3-ax
  for x,sg in itertools.product((-.025,-.018,.024,.016,0.,-.030,.030),(-1,1)):
   if time.monotonic()-start>budget:break
   g=R[:,ax]*sg;up=-R[:,ort];up=up if up[2]>=0 else -up;long=R[:,0]*(1 if x>0 else -1);n=long*np.cos(np.deg2rad(angle))+up*np.sin(np.deg2rad(angle));A=np.column_stack([g,np.cross(n,g),n]);sec=TLOC[np.abs(TLOC[:,0]-x)<.006];width=np.ptp(sec[:,ax]);lc=np.array([x,0.,-.0048]);lc[ax]=(sec[:,ax].max()+sec[:,ax].min())/2
   for inset in (.001,.004,-.001):
    z=ct+R@lc+g*(.0079-width/2-.00075)+n*inset;tests+=1
    if not clear(z,A):why['terminal_obstructed']+=1;continue
    good+=1
    for direction in (n,np.array([0.,0.,1.]),(n+[0,0,1])/np.linalg.norm(n+[0,0,1])):
     retreat=[z+direction*a for a in np.arange(0,.0641,.004)]
     if not all(clear(zz,A) for zz in retreat):why['backout_obstructed']+=1;continue
     rec=placement(z,A,retreat)
     if rec:
      rec.update(status='ok',tested=tests,clear_terminals=good,local_x=x,approach_angle=angle,why=why);out.write_text(json.dumps(rec,indent=1)+'\n');print(json.dumps(rec));sys.exit()
     why['full_arm_IK_or_connector']+=1
  if time.monotonic()-start>budget:break
 if time.monotonic()-start>budget:break
rec=dict(status='no_route_in_budget',tested=tests,clear_terminals=good,seconds=time.monotonic()-start,why=why,blocking_ids=bad);out.write_text(json.dumps(rec,indent=1)+'\n');print(json.dumps(rec))
