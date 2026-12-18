"""Independent, motion-based jaw interface check. Pure FK on logged substep arm poses;
no time advance or auxiliary simulation. Flux = (row impulse/h)·actual jaw contact
point displacement + (row couple/h)·angular displacement. Positive = out of arm.
Also show motor torque·joint displacement, not the same as work delivered to the pile.
These are displacement-based discrete estimates, not replacements for the original gate.
"""
import collections, gzip, hashlib, json, os, pickle, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from legophys import robot_file

class PrimitivesOnly(pickle.Unpickler):
    def find_class(self,*args):raise ValueError('non-primitive record')
root=Path(sys.argv[1]);meta=json.loads((root/'meta.json').read_text()); assert (root/'through_windows.json').exists(); rf=Path(os.environ['ROBOT_FILE']); assert hashlib.sha256(rf.read_bytes()).hexdigest()==meta['robot_sha256'];w,_=robot_file.load(str(rf));dt=meta['dt']; max_ref_error=0.; joint_corrections=collections.Counter();wins=[]
with gzip.open(root/'windows.pickle.gz','rb') as f:
    for binid in range(5):
        c=collections.Counter(); motor=np.zeros(6);qtravel=np.zeros(6);link5_arc=0.;maxlink_rot=0.; netdq=np.zeros(6)
        for k in range(50):
            i,phase,pre,post,led=PrimitivesOnly(f).load(); assert i==2800+50*binid+k; K=led['substeps']; h=dt/K; act=led['actuation'];assert len(act)==K
            Q=np.asarray([a['q_rad'] for a in act]+[post[2]]);assert np.array_equal(Q[0],pre[2]);dq=np.diff(Q,axis=0); motor+=np.sum(dq/h*np.array([a['motor_generalized_impulse_nms'] for a in act]),axis=0)*1e6;qtravel+=abs(dq).sum(0);netdq+=dq.sum(0)
            # Rigidly carry the row point attached to the arm from substep start to end.
            F=np.asarray([w.arm_fk(q.tolist()) for q in Q]);p=F[:,:,:3]; rot=R.from_quat(F[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(K+1,6,3,3); rr=rot[1:]@np.swapaxes(rot[:-1],-1,-2);omega=R.from_matrix(rr.reshape(-1,3,3)).as_rotvec().reshape(K,6,3)/h;v=np.diff(p,axis=0)/h
            link5_arc+=float(np.linalg.norm(np.diff(p[:,5],axis=0),axis=1).sum()*1e3); maxlink_rot=max(maxlink_rot,float(np.linalg.norm(omega*h,axis=2).max()));
            sv={(a['body_id'],a['substep'],a['stage']):np.array(a['velocity_world_mps']+a['spin_world_rad_s']) for a in led['body_velocities']};
            joint_corrections.update(j['producer'] for j in led['joint_changes'] if np.linalg.norm(j['delta_position_rad'])>0)
            for row in led['pairs']:
                for side,other,sgn in [('a','b',1),('b','a',-1)]:
                    me,ot=row[side],row[other]
                    if me['kind']!='arm' or ot['kind']!='pile':continue
                    l=me['link_id'];bid=ot['body_id'];s=row['substep'];x=np.array(row['application_point_world_m']);ref=np.array(row[f'moment_reference_{side}_world_m']); max_ref_error=max(max_ref_error,float(np.linalg.norm(ref-p[s,l])))
                    # For same body's q→q' at this row's original contact point, not just frame-origin velocity.
                    va=v[s,l]+(rr[s,l]-np.eye(3))@(x-p[s,l])/h; j=sgn*np.array(row['impulse_on_b_world_ns']); couple=sgn*np.array(row['pure_couple_on_b_world_nms'])
                    work=float(j@va+couple@omega[s,l])*1e6;key=f'J{l}:B{bid-1}';c['jaw_out:'+key]+=work
                    # Conjugate check using pile velocity actually used to integrate its COM and orientation.
                    vs=sv[bid,s,'post_stabilize'];mo=np.array(row[f'moment_on_{other}_about_reference_world_nms']); c['pile_drift:'+key]+=float(j@vs[:3]+mo@vs[3:])*1e6
        wins.append(dict(bin_id=binid,motor_torque_displacement_uJ=motor.tolist(),joint_travel_rad=qtravel.tolist(),joint_net_rad=netdq.tolist(),link5_origin_path_mm=link5_arc,max_fk_rotation_per_substep_rad=maxlink_rot,interface_uJ=dict(c),jaw_out_sum_uJ=sum(v for k,v in c.items() if k.startswith('jaw_out:')),pile_drift_sum_uJ=sum(v for k,v in c.items() if k.startswith('pile_drift:'))))
assert max_ref_error<1e-8,max_ref_error
out=dict(FK_reference_error_max_m=max_ref_error,nonzero_joint_position_correction_count=joint_corrections,windows=wins)
(root/'jaw_motion_work.json').write_text(json.dumps(out,indent=2)+'\n');print('reference error',max_ref_error,'position corrections',joint_corrections);print('per bin jaw output, pile drift work, gripper motor, all motor (uJ):')
for win in wins:print(win['bin_id'],win['jaw_out_sum_uJ'],win['pile_drift_sum_uJ'],win['motor_torque_displacement_uJ'][5],sum(win['motor_torque_displacement_uJ']))
