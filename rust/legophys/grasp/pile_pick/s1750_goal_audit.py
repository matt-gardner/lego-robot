"""Verify recorded goal against the immutable run request, with the original named tracking point.
PUSH tracks initial world AABB center in the part frame; PLACE scores the body's origin.
"""
import json,sys
from pathlib import Path
import numpy as np
import pile_pick as p
src=Path(sys.argv[1]);d=np.load(src);r=json.loads(str(d['result']));t=int(d['target']); P=d['bodies'];ts=d['t'];idx=int(np.argmin(abs(ts-.5))); assert abs(ts[idx]-.5)<1e-8
requested=np.array(list(map(float,r['env']['GOAL'].split(',')))); stored=d['goal'][:2];assert np.array_equal(requested,stored),(requested,stored)
if r.get('command')=='push':
    p0=P[idx,t];pf=P[-1,t];v=p.shape_points(json.loads(str(d['texts']))[t])@p.quat_rot(p0[3:]).T+p0[:3];c=(v.max(0)+v.min(0))/2;local=p.quat_rot(p0[3:]).T@(c-p0[:3]);final=pf[:3]+p.quat_rot(pf[3:])@local; ref='initial AABB center, tracked in part frame';tol=8
else:
    c=P[idx,t,:3];final=P[-1,t,:3];ref='body origin';tol=10
err=np.linalg.norm(final[:2]-requested)*1000;assert abs(err-r['final_xy_error_mm'])<.001,(err,r['final_xy_error_mm'])
out=dict(source=src.name,kind=r.get('command','place'),target=t,part=r['part'],tracking_point=ref,requested_xy_m=requested.tolist(),recorded_xy_m=stored.tolist(),start_point_xyz_m=c.tolist(),final_point_xyz_m=final.tolist(),xy_moved_mm=float(np.linalg.norm(final[:2]-c[:2])*1000),xy_error_mm=float(err),within_existing_goal_gate=bool(err<=tol))
if r.get('command')=='push':
    touch=json.loads(str(d['touch']));ph=d['phase'];tk=[];non=set();links=set();target_frames=[]
    for i,arr in enumerate(touch):
        for l,b in arr:
            if b==t+1:tk.append((l,b));target_frames.append(i);links.add(l)
            elif b>0:non.add(b-1)
    out.update(gripper_cmds=np.unique(d['cmd'][:,-1]).tolist(),other_bodies_touched_in_sampled_tick_unions=sorted(non),target_link_ids=sorted(links),target_contact_30fps_bins=len(set(target_frames)),first_contact_frame_s=float(ts[min(target_frames)]) if tk else None,last_contact_frame_s=float(ts[max(target_frames)]) if tk else None,contact_phases=sorted(set(str(ph[i]) for i in target_frames)),all_arm_part_contact_entries=r['arm_part_contact_ticks'],target_contact_entries=r['arm_target_contact_ticks'])
src.with_suffix('.goal_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
