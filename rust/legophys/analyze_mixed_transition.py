"""Lossless algebraic diagnosis of one frozen target52 mixed-law transition.

No World snapshots, numerical search, coefficient changes or native simulation.
Tests exact response reciprocity and two-row loaded/sticking witnesses against
ORIGINAL normal/tangent/rolling/twisting cones. Failure is not infeasibility.
"""
import argparse
import json
from pathlib import Path
import struct
import numpy as np


def decode(v):
    if isinstance(v,str) and v.startswith('f64:'):
        return struct.unpack('>d',bytes.fromhex(v[4:]))[0]
    if isinstance(v,list):
        return [decode(x) for x in v]
    if isinstance(v,dict):
        return {k:decode(x) for k,x in v.items()}
    return v


def cross(v):
    x,y,z=v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])


def constraint(row,body):
    for key in ('jac','response','angular','spin_response'):
        row[key]=np.asarray(row[key]).reshape((3,6),order='F')
    for key in ('normal','arm','impulse','torque'):
        row[key]=np.asarray(row[key])
    row['k']=np.asarray(row['k']).reshape((3,3),order='F')
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    h=np.block([[np.eye(3),-cross(row['arm']),-row['jac']],
                [np.zeros((3,3)),np.eye(3),-row['angular']]])
    response=np.vstack([np.column_stack([np.eye(3)*body['inverse_mass'][0],np.zeros((3,3))]),
                        np.column_stack([inertia@cross(row['arm']),inertia]),
                        np.column_stack([-row['response'].T,-row['spin_response'].T])])
    return h,response


def cones(row,p):
    n=row['normal']
    load=float(n@p[:3])
    tangent=float(np.linalg.norm(p[:3]-n*load))
    axial=float(n@p[3:])
    rolling=float(np.linalg.norm(p[3:]-n*axial))
    return dict(load=load,tangent=tangent,tangent_excess=tangent-load,
                twisting=abs(axial),twisting_excess=abs(axial)-5*load,
                rolling=rolling,rolling_excess=rolling-.5*load)


def analyze(path):
    packet=decode(json.loads(path.read_text()))
    assert packet['matrix_storage']=='column_major' and packet['pile_rows']==0
    rows=packet['rows']
    assert len({r['slot'][1] for r in rows})==1
    body=packet['bodies'][rows[0]['slot'][1]]
    u=np.array(body['velocity']+body['spin']+packet['dq'])
    hs,rs=[],[]
    for row in rows:
        h,r=constraint(row,body)
        hs.append(h); rs.append(r)
    results=[]
    for i,a in enumerate(rows):
        if a['approach_speed'][0] <= 0:
            continue
        for j,b in enumerate(rows):
            if b['approach_speed'][0] != 0 or a['slot'][0] == b['slot'][0]:
                continue
            # Seven original admissible directions: speculative normal only,
            # actual translation+angular. All other impulses stay fixed.
            da=np.r_[a['normal'],[0.,0.,0.]][:,None]
            h=np.vstack([da.T@hs[i],hs[j]])
            response=np.column_stack([rs[i]@da,rs[j]])
            old=np.r_[a['normal']@a['impulse'],b['impulse'],b['torque']]
            free=u-response@old
            bias=np.r_[a['approach_speed'][0],np.zeros(6)]
            k=h@response
            scale=np.sqrt(np.diag(k))
            normalized=k/scale[:,None]/scale[None,:]
            rhs=-(h@free+bias)/scale
            solution=np.linalg.solve(normalized,rhs)/scale
            next_u=free+response@solution
            ca=solution[0]
            cb=cones(b,solution[1:])
            equation_error=float(np.max(np.abs(h@next_u+bias)))
            results.append(dict(speculative_row=i,actual_row=j,
                normalized_condition=float(np.linalg.cond(normalized)),
                reciprocity_error=float(np.max(np.abs(normalized-normalized.T))),
                equation_error=equation_error,speculative_load=float(ca),actual_cones=cb,
                loaded_sticking_accepted=bool(ca>=0 and cb['load']>=0
                    and cb['tangent_excess']<=0 and cb['rolling_excess']<=0 and cb['twisting_excess']<=0),
                solution=solution.tolist()))
    isolated=[]
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    for i,row in enumerate(rows):
        n=row['normal'];v=(hs[i]@u)[:3]
        load=n@row['impulse'];kn=n@row['k']@n
        next_load=max(0.,load-(n@v+row['approach_speed'][0])/kn)
        trial=row['impulse']-(v+row['k']@n*(next_load-load))/(np.trace(row['k'])-kn)
        tangent=trial-n*(n@trial)
        if row['approach_speed'][0]>0:
            tangent*=0
        elif np.linalg.norm(tangent)>next_load:
            tangent*=next_load/np.linalg.norm(tangent)
        dp=n*next_load+tangent-row['impulse']
        spin_after_linear=(hs[i]@(u+rs[i]@np.r_[dp,np.zeros(3)]))[3:]
        angular_k=inertia+row['angular']@row['spin_response'].T
        angular_trial=row['torque']-spin_after_linear/np.trace(angular_k)
        axial=n@angular_trial
        rolling=angular_trial-n*axial
        if np.linalg.norm(rolling)>.5*next_load:
            rolling*=.5*next_load/np.linalg.norm(rolling)
        angular_next=n*np.clip(axial,-5*next_load,5*next_load)+rolling
        dt=angular_next-row['torque'] if row['approach_speed'][0]==0 else np.zeros(3)
        isolated.append(dict(row=i,normal_slack_mm_s=float(n@v+row['approach_speed'][0]),
            linear_fixed_point_defect=float(np.linalg.norm(dp)),angular_fixed_point_defect=float(np.linalg.norm(dt)),
            relative_spin_rad_s=(hs[i]@u)[3:].tolist(),angular_response_condition=float(np.linalg.cond(angular_k)),
            original_cones=cones(row,np.r_[row['impulse'],row['torque']])))
    return dict(source=str(path),label=packet['label'],stage=packet['stage'],
                native_last_update_residual=packet['residual'],row_count=len(rows),isolated_row_defects=isolated,
                pair_loaded_sticking_checks=results,
                scope='one exact affine pair solve per available pair; rejection is not global infeasibility or task fix')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packets',nargs='+',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    result=[analyze(path) for path in a.packets]
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
