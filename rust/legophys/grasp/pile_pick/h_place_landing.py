"""Ordinary H landing-route selection. Native FK/IK queries only; no stepping or file writes."""
import math
import numpy as np
from pile_pick import quat_rot,TABLE_Z
from h_place_goal import bind_route

def plan(w,robot,held,rel,bodyrel,tree,limits,held_site_R,held_material_R,heading_deg,close,requested_xy,requested_face):
    candidates=[]
    for pan in (10,-10,14,-14,18,-18,28,-28,38,-38,50,-50,65,-65,80,-80):
        qpan=held.copy();qpan[0]+=np.deg2rad(pan);qpan[5]=close
        if not limits[0,0]<qpan[0]<limits[0,1]:continue
        sp=np.array(robot.site_pose(w,'grasp',qpan.tolist()));rot=quat_rot(sp[3:]);foot=rel@rot.T+sp[:3];clear=float(tree.query(foot[:,:2])[0].min());off=max(0.,foot[:,2].min()-TABLE_Z-.0005);zgoal=sp[2]-off
        info=dict(pan_deg=pan,clearance_mm=clear*1000,release_site_xyz=[*sp[:2],zgoal]);candidates.append(info)
        if clear<.008:info['status']='occupied';continue
        seed=qpan;path=[];head=math.radians(heading_deg+pan)
        for z in np.linspace(sp[2],zgoal,max(2,int(np.ceil(off/.002))+1))[1:]:
            q,_,_,ok=robot.ik(w,'grasp',[*sp[:2],z],head,seed=seed.tolist(),desired_rot=rot.tolist())
            if not ok:info['status']='descent_ik_failed';break
            seed=np.r_[q[:5],close];path.append(seed)
        else:
            site=np.asarray(robot.site_pose(w,'grasp',seed.tolist()));R=quat_rot(site[3:]);pred=(bodyrel@R.T+site[:3])[:2];binding=bind_route(pred,(R@held_site_R.T@held_material_R)[2],requested_xy,requested_face);info.update(binding,descent_steps=len(path))
            if not binding['eligible']:info['status']='incompatible_with_frozen_command';continue
            info['status']='selected';return (qpan,path,np.asarray(binding['goal_xy_m']),info,head,rot),candidates
    return None,candidates
