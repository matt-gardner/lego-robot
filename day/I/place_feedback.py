"""Feedback control for the collection teacher only. No changes to dynamics, goal or grading."""
import numpy as np

class PlaceAbort(Exception): pass

def static_load(w,target):
    z=0.
    for row in (w.impulse_ledger()['last_native_interval'] or {}).get('pairs',[]):
        for side,other,sg in [('a','b',-1),('b','a',1)]:
            if row[side].get('kind')=='pile' and row[side].get('body_id')==target+1 and row[other].get('kind')=='static':z+=sg*row['impulse_on_b_world_ns'][2]
    return z/w.dt

def safe_to_open(xy_err,gap,load,speed):
    return xy_err<=.006 and abs(gap)<=.00035 and .65<=load<=2.5 and speed<=.002

def center_over_goal(w,robot,servo,target,heading,ik,goal,close,report):
    site=np.asarray(robot.site_pose(w,'grasp',w.joints())[:3]);log=[];report['above_goal_feedback']=log
    for _ in range(7):
        err=goal-np.asarray(w.poses()[target][:2]);norm=float(np.linalg.norm(err));jaws=any(l in (4,5) and b==target+1 for l,b,*_ in w.current_arm_contacts());log.append(dict(t=float(w.time),xy_error_mm=1000*norm,named_contact=bool(jaws)))
        if not jaws:raise PlaceAbort('not_held_over_goal')
        if norm<=.002:return
        if norm>.012:raise PlaceAbort('carry_missed_frozen_goal')
        site[:2]+=err*min(.75,.002/norm);q,_=ik(site,heading,servo.cmd)
        if q is None:raise PlaceAbort('alignment_ik_unreachable')
        servo.move(np.r_[q,close],round(.18/w.dt))
    if np.linalg.norm(goal-np.asarray(w.poses()[target][:2]))>.004:raise PlaceAbort('could_not_center_part')

def seat(w,robot,servo,target,loc,heading,ik,goal,table,rot,close,report):
    # Hold the gripper closed. Correct using the measured part pose, not the commanded wrist pose.
    site=lambda: np.asarray(robot.site_pose(w,'grasp',w.joints())[:3],dtype=float);mg=float(w.body_mass_properties()[target]['mass_kg'])*9.81
    origin=site();cmdsite=origin.copy();samples=[];report['seating_feedback']=samples
    def sample():
        pose=np.asarray(w.poses()[target]);gap=float((loc@rot(pose[3:]).T)[:,2].min()+pose[2]-table);err=np.asarray(goal)-pose[:2];load=static_load(w,target)/mg;speed=float(np.linalg.norm(w.velocities()[target][:3]));return err,gap,load,speed
    # Slow down before contact. Do not accumulate downward command error while the loaded servo is still moving.
    overloaded=0
    for j in range(110):
        e,gap,load,v=sample();norm=float(np.linalg.norm(e));jaws=sorted({int(l) for l,b,*_ in w.current_arm_contacts() if b==target+1 and l in (4,5)})
        samples.append(dict(t=float(w.time),xy_error_mm=1000*norm,bottom_gap_mm=1000*gap,static_weight_fraction=load,speed_m_s=v,jaws=jaws))
        if safe_to_open(norm,gap,load,v):
            # Rule out one impact tick: support must persist under unchanged closed-jaw command.
            window=[]
            for _ in range(10):
                servo.hold(1);ee,gg,ll,vv=sample();window.append((float(np.linalg.norm(ee)),gg,ll,vv))
            if all(safe_to_open(*a) for a in window):
                pose=np.asarray(w.poses()[target]);report['verified_load_before_open']=True;report['pre_open_measured']={'xy_error_mm':window[-1][0]*1000,'gap_mm':window[-1][1]*1000,'static_weight_fractions':[a[2] for a in window],'target_quaternion':pose[3:].tolist(),'named_jaws':sorted({int(l) for l,b,*_ in w.current_arm_contacts() if b==target+1 and l in (4,5)})};return
            continue
        # First impact is not a failed transfer. Stop advancing and unload in micrometre steps;
        # never open while overloaded. Bail out on extreme or persistent load.
        overloaded=overloaded+1 if load>3.5 else 0
        if load>25. or overloaded>=12:raise PlaceAbort('excessive_table_load')
        if not jaws and load<.65:raise PlaceAbort('lost_part_before_seating')
        if norm>.012:raise PlaceAbort('part_not_over_frozen_goal')
        if load<.65 and norm>.002:cmdsite[:2]+=e*min(.5,.001/max(norm,1e-12))
        if load<.65:
            dz=min(.00030,max(.000012,.15*max(0.,gap)))
            if gap<.0005:dz=min(dz,.000035)
            if v>.001 and gap<.001:dz=0.
            cmdsite[2]-=dz
        if load>2.5:cmdsite[2]+=min(.00008,max(.000010,(load-1.)*.000008))
        if np.linalg.norm(cmdsite[:2]-origin[:2])>.008 or abs(cmdsite[2]-origin[2])>.008:raise PlaceAbort('bounded_seating_travel')
        q,_=ik(cmdsite,heading,servo.cmd); 
        if q is None:raise PlaceAbort('seating_ik_unreachable')
        stop=(lambda world:static_load(world,target)/mg>=.65) if load<.65 else None
        stopped=servo.move(np.r_[q,close],max(1,round(.06/w.dt)),stop=stop)
        if stopped is not None:cmdsite=np.asarray(robot.site_pose(w,'grasp',servo.cmd)[:3]).copy()
    raise PlaceAbort('no_persistent_table_load')
