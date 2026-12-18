"""Bounded geometry-only SO101 swept checks for future GRASPs. No dynamics, replay or postselection."""
import os,math,json
import numpy as np
import pile_pick as p, dense_tilt as dt,pick_plan as pp

def choose(P,texts,pj,wp,choices,preferred):
 w,robot=dt._robot();lim=np.asarray(w.arm_limits());opened=lim[5,0]+.3*(lim[5,1]-lim[5,0]);doc=json.loads(p.ROBOT.read_text());ctr_scene=np.vstack(wp)[:,:2].mean(0);trials=[]
 # This plan uses the recorder's original vertical approach. Tilted cases remain eligible elsewhere.
 for T in list(dict.fromkeys([preferred,*[k for _,k in sorted(choices,reverse=True)[:3]]])):
  a=(wp[T].max(0)+wp[T].min(0))[:2]/2;v=a-ctr_scene
  for side,r in ((0,.225),(25,.205),(-25,.205)):
   yaw=math.pi-math.atan2(v[1],v[0])+math.radians(side);yaw=math.radians(math.degrees(yaw));c,s=math.cos(yaw),math.sin(yaw);o=np.array([r,0])-np.array([[c,-s],[s,c]])@a;Q=dt._place_P(P,yaw,o);pp.WHY.clear();cands,cnt=pp.plan_targets(w,robot,doc,Q,texts,pj['plan'],opened,max_n=1,n_path=16,only=[T]);trials.append(dict(target=T,side_deg=side,radius_m=r,counts=cnt))
   if cands:return T,dict(HEADING_IDX=str(cands[0]['heading_idx']),SIDE_DEG=str(side),R_TARGET=str(r)),dict(method='native robot FK/IK and real full-arm swept collision volumes on original transformed source geometry; no physics or behavior verdict',chosen=cands[0],trials=trials)
 return preferred,{},dict(method='no full-arm clear vertical plan in bounded shortlist; original radial attempt retained as an explicit exploration, never geometry-qualified',trials=trials)
