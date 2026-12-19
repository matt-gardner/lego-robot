"""Read-only ordinary pan/descent feasibility on the genuine repaired 1950 held endpoint; no simulation ticks."""
import json,math,hashlib,os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from h_route_same_target_report import SOURCE,sha

row=SOURCE.parents[3]/'h-route-repair-validation-v1/Hprep-place-control-1950';f=row/'episode.npz';assert sha(f)=='bf123fa4994275bcdee0d789efd681f476485fc49ab464207d379ad947cda696';meta=json.loads((row/'trial.json').read_text());os.environ.update(meta['env']);import pile_pick as p,legophys
from legophys import robot_file
assert sha(Path(legophys._native.__file__))==meta['native_sha256'];assert sha(p.ROBOT)==meta['robot_sha256'];w,robot=robot_file.load(str(p.ROBOT));
with np.load(f) as z:
 r=json.loads(str(z['result']));t=int(z['target']);assert t==34 and r['grasp_pass'];P=z['bodies'][-1];held=z['q'][-1];tk=int(round(z['t'][-1]/.002));assert tk==len(z['cmd']);texts=json.loads(str(z['texts']));
g=np.array(r['goal_xy_m']);assert np.array_equal(g,np.array([.1819,-.1050]));site=np.array(robot.site_pose(w,'grasp',held.tolist()));R=p.quat_rot(site[3:]);pts=p.world_points(P,[p.shape_points(x) for x in texts]);rel=(pts[t]-site[:3])@R;body=(P[t,:3]-site[:3])@R;others=cKDTree(np.vstack([x[:,:2] for i,x in enumerate(pts) if i!=t]));up=p.quat_rot(P[t,3:])[2];axis=int(np.argmax(abs(up)));tilt=math.degrees(math.acos(min(1.,abs(up[axis]))));limits=w.arm_limits();rows=[]
for pan in (10,-10,14,-14,18,-18,28,-28,38,-38,50,-50,65,-65,80,-80):
 q=held.copy();q[0]+=math.radians(pan);q[5]=-.17453
 if not limits[0][0]<q[0]<limits[0][1]:continue
 sp=np.array(robot.site_pose(w,'grasp',q.tolist()));rot=p.quat_rot(sp[3:]);foot=rel@rot.T+sp[:3];pred=(body@rot.T+sp[:3])[:2];clear=others.query(foot[:,:2])[0].min();off=max(0.,foot[:,2].min()-p.TABLE_Z-.0005);ok=clear>=.008
 if ok:
  for zz in np.linspace(sp[2],sp[2]-off,max(2,int(np.ceil(off/.002))+1))[1:]:
   qs,_,_,ok=robot.ik(w,'grasp',[*sp[:2],zz],math.radians(r['heading_deg']+pan),seed=q.tolist(),desired_rot=rot.tolist());
   if not ok:break
   q=np.r_[qs[:5],-.17453]
 if ok:
  release=np.array(robot.site_pose(w,'grasp',q.tolist()));pred=(body@p.quat_rot(release[3:]).T+release[:3])[:2]
 rows.append(dict(pan=pan,xy=pred.tolist(),error_mm=float(np.linalg.norm(pred-g)*1000),clearance_mm=float(clear*1000),descent_ok=bool(ok)))
result=dict(source_sha256=sha(f),physics_ticks=0,quota_credit=False,prefix_ticks=tk,goal=g.tolist(),face_axis=axis,face_sign=int(np.sign(up[axis])),held_face_tilt_deg=tilt,ordinary_first_selected=next((x for x in rows if x['descent_ok']),None),closest_any=min(rows,key=lambda x:x['error_mm']),closest_feasible=min((x for x in rows if x['descent_ok']),key=lambda x:x['error_mm'],default=None),candidates=rows)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--receipt',type=Path);args=ap.parse_args()
 if args.receipt:
  with args.receipt.open('x') as out: json.dump(result,out,indent=2)
 print(json.dumps(result,indent=2))
