"""5-DOF position + face-normal IK. Yaw is free; all resulting motion goes through the normal native servo."""
import numpy as np
from scipy.optimize import least_squares
from place_feedback import PlaceAbort

def face_angle(R,axis,sign):return float(np.rad2deg(np.arccos(np.clip(sign*R[2,axis],-1,1))))

class FaceIK:
 def __init__(self,w,robot,target,face,rot):
  self.w,self.robot,self.target,self.face,self.rot=w,robot,target,face,rot;self.local=None;self.limits=np.asarray(w.arm_limits(),float)[:5]
 def measured(self):return face_angle(self.rot(self.w.poses()[self.target][3:]),*self.face)
 def set_from_grip(self):
  q=self.w.joints();Rsite=self.rot(self.robot.site_pose(self.w,'grasp',q)[3:]);Rpart=self.rot(self.w.poses()[self.target][3:]);ax,sg=self.face;self.local=Rsite.T@(sg*Rpart[:,ax])
 def solve(self,site,normal,seed):
  q0=np.asarray(seed,float);lo,hi=self.limits.T
  def pose(q):return np.asarray(self.robot.site_pose(self.w,'grasp',np.r_[q,q0[5]].tolist()),float)
  def residual(q):
   x=pose(q);n=self.rot(x[3:])@self.local;return np.r_[(x[:3]-site)*100,n-normal,.002*(q-q0[:5])]
  opt=least_squares(residual,np.clip(q0[:5],lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=55);x=pose(opt.x);n=self.rot(x[3:])@self.local
  err=float(np.linalg.norm(x[:3]-site));deg=float(np.rad2deg(np.arccos(np.clip(n@normal,-1,1))));return (opt.x if err<.001 and deg<2. else None),err
 def level(self,servo,close,report):
  before=self.measured();report['level_face']={'before_deg':before,'activated':False};
  if before<=4.5:return
  self.set_from_grip();q=self.w.joints();x=np.asarray(self.robot.site_pose(self.w,'grasp',q),float);a=self.rot(x[3:])@self.local;up=np.array([0.,0.,1.]);steps=max(1,int(np.ceil(before/4.)));path=[];seed=servo.cmd
  for t in np.linspace(0,1,steps+1)[1:]:
   n=(1-t)*a+t*up;n/=np.linalg.norm(n);qq,err=self.solve(x[:3],n,seed)
   if qq is None:raise PlaceAbort('declared_face_level_ik_unreachable')
   seed=np.r_[qq,close];path.append(seed.copy())
  servo.path(path,round(max(.5,before/14.)/self.w.dt));servo.hold(round(.1/self.w.dt));after=self.measured();report['level_face'].update(activated=True,after_deg=after)
  if after>5.:raise PlaceAbort('could_not_level_declared_face')
  self.set_from_grip()
