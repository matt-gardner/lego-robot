"""Initial-geometry hints only. These cannot confirm a grasp, support, or command success."""
import math
import numpy as np
from scipy.spatial import cKDTree

def choose(wp,choices,cmd):
 if cmd=='view':
  # Tall piles can put the 100-150 mm wrist working distance beyond the arm's vertical IK window.
  score,k=max((s-max(0.,w[:,2].max()-.030)*140-abs(w[:,2].max()-.024)*30,k) for s,k in choices for w in [wp[k]])
  return k,None,{'ranking':'original visible-area proxy plus 24mm top-height preference','top_mm':float(wp[k][:,2].max()*1e3)}
 ctr_scene=np.vstack(wp)[:,:2].mean(0);candidates=[]
 for old,k in sorted(choices,reverse=True)[:8]:
  w=wp[k];ob=np.vstack([q for j,q in enumerate(wp) if j!=k]);c=(w.min(0)+w.max(0))/2;d=c[:2]-ctr_scene;yaw=math.pi-math.atan2(d[1],d[0]);rad=float(np.linalg.norm(w[:,:2]-c[:2],axis=1).max());eligible=ob[ob[:,2]>(-.002 if cmd=='grasp' else w[:,2].min()+.0015),:2];tree=cKDTree(eligible) if len(eligible) else None
  for deg in (-105.,-90.,-75.,75.,90.,105.):
   th=math.radians(deg)-yaw;u=np.array([math.cos(th),math.sin(th)]);L=.027 if cmd=='push' else .020;g=c[:2]+L*u;available=1. if tree is None else float(tree.query(g)[0])-rad
   if cmd=='grasp':score=old+min(.018,max(-.02,available))*150;start_clear=None
   else:
    ext=float(((w[:,:2]-c[:2])@-u).max());back=c[:2]-(ext+.014)*u;start_clear=1. if tree is None else float(tree.query(back)[0])-.012
    score=old+min(.020,max(-.02,available))*230+min(.020,max(-.02,start_clear))*200
   candidates.append((score,k,deg,dict(ranking='initial geometry hint only; no retargeting. Actual PLACE goal requires measured secure grasp and frozen landing plan',destination_hint_clearance_mm=available*1e3,initial_push_approach_gap_mm=None if start_clear is None else start_clear*1e3,initial_hint_shift_mm=L*1e3)))
 _,k,deg,hint=max(candidates,key=lambda x:x[0]);return k,deg if cmd=='push' else None,hint
