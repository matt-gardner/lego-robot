"""Prospective ordinary H PLACE outcome, independent of signed load, replay and energy."""
import numpy as np

RULE='H-place-v3-postwithdrawal-stable-support'

def assess(rest_poses,xy_error_mm,height_mm,face_deg,opened,withdrawn,arm_links,table_contact):
    p=np.asarray(rest_poses,dtype=float); valid=p.ndim==2 and p.shape[1]==7 and len(p)>=2 and np.isfinite(p).all()
    travel=rot=None
    if valid:
        q=p[:,3:];lens=np.linalg.norm(q,axis=1);valid=bool((lens>0).all())
    if valid:
        q=q/lens[:,None];travel=float(1000*np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1).sum());rot=float((2*np.arccos(np.clip(np.abs(np.sum(q[1:]*q[:-1],axis=1)),0,1))).sum())
    # Apply the campaign's existing 30-Hz, one-second path definition of rest,
    # not a new servo-tick velocity or force threshold. No absolute yaw requirement.
    settled=bool(valid and travel<=0.5 and rot<=0.05)
    gates=dict(at_declared_xy=bool(xy_error_mm<=10),at_table_height=bool(abs(height_mm)<=1),declared_face_up=bool(face_deg<=5),opened=bool(opened),withdrawn=bool(withdrawn),clear_of_arm=not arm_links,table_contact=bool(table_contact),settled=settled)
    return dict(rule=RULE,gates=gates,passed=all(gates.values()),rest_obs=len(p),rest_path_mm=travel,rest_rotation_path_rad=rot,terminal_arm_links=list(arm_links),stability_source='existing canonical 30 fps 1 s translation/rotation path rule; evaluated on final post-withdrawal rest')
