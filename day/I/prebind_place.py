"""Geometry-only selection for an unbound PLACE. Never reads a rollout or changes a binding."""
import math,time
import numpy as np
from private_pick_path import LayoutBudget,timebox
RULE='place.exposed-route-before-binding.v1'

def rank(wp,choices):
    # Prefer space at finger height rather than nominal part family. Lower pieces
    # entirely below the pad band don't crowd the closing site. Ranking only.
    rows=[]
    for score,i in choices:
        pts=wp[i];lo,hi=pts.min(0),pts.max(0);dist=[]
        for j,g in enumerate(wp):
            if i==j or g[:,2].max()<hi[2]-.010:continue
            delta=np.maximum(0,np.maximum(g[:,:2].min(0)-hi[:2],lo[:2]-g[:,:2].max(0)));dist.append(float(np.linalg.norm(delta)))
        rows.append(dict(target=i,clearance_proxy_m=min(dist,default=1.),near_count=sum(v<.015 for v in dist),prior_score=float(score)))
    return sorted(rows,key=lambda a:(a['near_count'],-a['clearance_proxy_m'],-a['prior_score'],a['target']))

def choose(P,texts,wp,choices,seconds=75):
    from i_route_sweep import RouteSweep,vertical_width_check
    import dense_tilt as dt,pick_plan as pp
    start=time.monotonic();pool=rank(wp,choices);trials=[];cache={};centre=np.vstack(wp)[:,:2].mean(0);w,robot=dt._robot();home=np.asarray(w.joints());lo,hi=w.arm_limits()[5];opened=lo+.3*(hi-lo)
    report=dict(policy=RULE,eligible_candidates=pool,trials=trials,selected=None,budget_s=seconds)
    try:
        # Breadth before more layouts for the same crowded body.
        for side in (0,90,-90,180):
            for x in pool[:12]:
                t=x['target'];r=.225;a=(wp[t].max(0)+wp[t].min(0))[:2]/2;v=a-centre;y=math.pi-math.atan2(v[1],v[0])+math.radians(side);y=math.radians(math.degrees(y));cs,sn=math.cos(y),math.sin(y);o=np.array([r,0])-np.array([[cs,-sn],[sn,cs]])@a
                row=dict(target=t,side_deg=side,radius_m=r,yaw_deg=math.degrees(y),offset_xy_m=o.tolist(),headings=[]);trials.append(row);remaining=seconds-(time.monotonic()-start)
                if remaining<=0:raise LayoutBudget()
                with timebox(remaining):
                    Q=dt._place_P(P,y,o);s=RouteSweep(robot.doc,Q,texts,t,cache);pts=pp._local_points([texts[t]],pp.dense_points,cache)[0]@pp.quat_rot(Q[t][3:]).T+Q[t][:3]
                    for k,h in enumerate(pp.headings(Q[t])):
                        fit=vertical_width_check(pts,h)
                        if not fit['within_width']:row['headings'].append(dict(heading_idx=k,clear=False,phase='width',**fit));continue
                        g=pp.grasp_pose(w,robot,pts,h,home);res=s.check(w,home,g[1],g[0],opened,pp.CLOSE) if g else dict(clear=False,phase='ik');row['headings'].append(dict(heading_idx=k,**fit,**res))
                        if res['clear']:
                            row['outcome']='completed_clear';row['counts']=dict(graspable=1);report.update(selected=t,chosen=dict(target=t,heading_idx=k),wall_s=time.monotonic()-start)
                            return t,dict(HEADING_IDX=str(k),SIDE_DEG=str(side),R_TARGET=str(r),I_SETTLED_SWEEP_HEADING='1'),report
                    row['outcome']='completed_no_clear_candidate'
    except LayoutBudget:row['outcome']='planning_budget_expired'
    report.update(outcome='unbound_no_checked_route',wall_s=time.monotonic()-start);return None,{},report
