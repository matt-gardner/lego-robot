"""Ordinary simulated PLACE: control the opening from measured geometry, not force share."""
import numpy as np
from place_feedback import PlaceAbort,static_load
RULE='place.near-surface-controlled-opening.v1'

def eligible(s):
    # Declared destination disk & table-height tolerance; no minimum force, dwell,
    # dual-contact, orientation, or exact tracking test before opening.
    return (s['xy_error_mm']<=10 and abs(s['gap_mm'])<=1 and bool(s['named_jaws']))

def snapshot(w,target,loc,rot,goal,table,face,mg):
    pose=np.asarray(w.poses()[target]); vel=np.asarray(w.velocities()[target][:3]); joints=w.joints(); jaws=sorted({int(l) for l,b,*_ in w.current_arm_contacts() if b==target+1 and l in (4,5)})
    return dict(t_s=float(w.time),xy_error_mm=float(np.linalg.norm(pose[:2]-goal)*1000),gap_mm=float(((loc@rot(pose[3:]).T)[:,2].min()+pose[2]-table)*1000),speed_m_s=float(np.linalg.norm(vel)),signed_face_from_vertical_deg=float(face()),named_jaws=jaws,jaw_rad=float(joints[5]),static_weight_fraction=static_load(w,target)/mg,other_piece_contact=any(target+1 in (a,b) and 0 not in (a,b) for a,b,*_ in w.current_contacts()),target_quaternion=pose[3:].tolist())

def position_for_open(w,robot,servo,heading,ik,goal,target,close,observe,report):
    samples=report['seating_feedback']=[]; site=lambda:np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]); start=site(); cmdsite=start.copy()
    for _ in range(110):
        s=observe();samples.append(s)
        if eligible(s):report['pre_open_measured']=s;return
        if not s['named_jaws']:raise PlaceAbort('lost_part_before_seating')
        if s['other_piece_contact']:raise PlaceAbort('obstructed_descent')
        if s['xy_error_mm']>12 or s['gap_mm']< -1:raise PlaceAbort('outside_feasible_surface_pose')
        err=goal-np.asarray(w.poses()[target][:2]);norm=np.linalg.norm(err)
        cmdsite[:2]+=err*min(.5,.001/max(norm,1e-12));cmdsite[2]-=min(.00030,max(0.,(s['gap_mm']-.5)/1000))
        if np.linalg.norm(cmdsite[:2]-start[:2])>.008 or abs(cmdsite[2]-start[2])>.008:raise PlaceAbort('bounded_seating_travel')
        q,_=ik(cmdsite,heading,servo.cmd)
        if q is None:raise PlaceAbort('seating_ik_unreachable')
        servo.move(np.r_[q,close],round(.06/w.dt))
    raise PlaceAbort('no_feasible_surface_pose')
