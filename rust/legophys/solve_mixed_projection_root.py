"""One bounded original-law projection root solve from measured06 postlocal state.

No physics/model parameters change. This oracle is not a native solver quality
knob: numerical trial iterates are never simulated. Solver flags are rejected
unless the original raw update map satisfies the unchanged1e-6 threshold; a
native first-sweep check is separately required before any witness claim.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares
from analyze_mixed_transition import decode,constraint,cones
from mixed_projection_jacobian import jacobian


def solve(path,output,analytic=False):
    start=time.monotonic()
    packet=decode(json.loads(path.read_text()))
    assert packet['pile_rows']==0 and len(packet['rows'])==3
    rows=packet['rows'];body=packet['bodies'][rows[0]['slot'][1]]
    h=[];r=[];offsets=[];old=[];scale=[]
    offset=0
    for row in rows:
        hh,rr=constraint(row,body)
        offsets.append(offset)
        if row['approach_speed'][0]>0:
            direction=np.r_[row['normal'],[0.,0.,0.]][:,None]
            h.append(direction.T@hh);r.append(rr@direction)
            old.append(row['normal']@row['impulse']);offset+=1
        else:
            h.append(hh);r.append(rr)
            old.extend(np.r_[row['impulse'],row['torque']]);offset+=6
    hh=np.vstack(h);rr=np.column_stack(r);old=np.array(old)
    u0=np.array(body['velocity']+body['spin']+packet['dq'])
    free=u0-rr@old
    response=hh@rr
    scale=np.sqrt(np.diag(response))
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    def cap(vector,limit):
        norm=np.linalg.norm(vector)
        return vector*limit/norm if norm>limit else vector
    calls=0
    def original(p):
        nonlocal calls
        calls+=1
        v=hh@(free+rr@p)
        delta=np.zeros_like(p)
        for row,offset in zip(rows,offsets):
            n=row['normal'];kn=n@row['k']@n
            if row['approach_speed'][0]>0:
                delta[offset]=max(0.,p[offset]-(v[offset]+row['approach_speed'][0])/kn)-p[offset]
                continue
            impulse=p[offset:offset+3];torque=p[offset+3:offset+6]
            load=n@impulse
            next_load=max(0.,load-(n@v[offset:offset+3])/kn)
            trial=impulse-(v[offset:offset+3]+row['k']@n*(next_load-load))/(np.trace(row['k'])-kn)
            tangent=trial-n*(n@trial)
            dp=n*next_load+cap(tangent,next_load)-impulse
            angular_linear=inertia@np.array([[0,-row['arm'][2],row['arm'][1]],
                [row['arm'][2],0,-row['arm'][0]],[-row['arm'][1],row['arm'][0],0]])+row['angular']@row['response'].T
            angular_k=inertia+row['angular']@row['spin_response'].T
            spin=v[offset+3:offset+6]+angular_linear@dp
            trial_torque=torque-spin/np.trace(angular_k)
            axial=n@trial_torque
            next_torque=n*np.clip(axial,-5*next_load,5*next_load)+cap(trial_torque-n*axial,.5*next_load)
            delta[offset:offset+3]=dp;delta[offset+3:offset+6]=next_torque-torque
        return delta
    initial=original(old)
    def residual(y):
        if time.monotonic()-start>30.:
            raise TimeoutError('predeclared30s root-oracle bound')
        return original(y/scale)*scale
    jac_calls=0
    derivative_check=None
    def derivative(y):
        nonlocal jac_calls
        jac_calls+=1
        return scale[:,None]*jacobian(y/scale,rows,offsets,response,hh@free,inertia)/scale[None,:]
    if analytic:
        exact=jacobian(old,rows,offsets,response,hh@free,inertia)
        numeric=np.empty_like(exact)
        for column in range(len(old)):
            step=max(1e-3,abs(old[column])*1e-7)
            delta=np.eye(len(old))[column]*step
            numeric[:,column]=(original(old+delta)-original(old-delta))/(2*step)
        derivative_check=float(np.linalg.norm(exact-numeric)/max(1.,np.linalg.norm(numeric)))
        assert derivative_check<1e-5,derivative_check
    result=least_squares(residual,old*scale,jac=derivative if analytic else '3-point',method='trf',x_scale='jac',
        max_nfev=2000,ftol=1e-14,xtol=1e-14,gtol=1e-14)
    p=result.x/scale
    raw=original(p)
    state=free+rr@p
    per_row=[]
    for row,offset in zip(rows,offsets):
        per_row.extend([abs(raw[offset])] if row['approach_speed'][0]>0 else
                       [np.linalg.norm(raw[offset:offset+3]),np.linalg.norm(raw[offset+3:offset+6])])
    report=dict(schema='original-mixed-projection-root-v1',source=str(path),
        analytic_jacobian=analytic,analytic_jacobian_calls=jac_calls,derivative_check_relative_error=derivative_check,
        final_raw_per_row_native_norm_max=float(max(per_row)),
        actual_row_update_norm_acceptance=bool(max(per_row)<=1e-6),
        source_native_last_update_residual=packet['residual'],initial_raw_projection_max=float(np.max(np.abs(initial))),
        final_raw_projection_max=float(np.max(np.abs(raw))),raw_threshold_unchanged=1e-6,
        raw_projection_accepted=bool(np.max(np.abs(raw))<=1e-6),
        native_first_sweep_checked=False,native_root_or_task_fix_claim=False,
        optimizer_success=bool(result.success),optimizer_message=result.message,
        optimizer_cost=float(result.cost),optimizer_optimality=float(result.optimality),
        nfev=result.nfev,njev=result.njev,actual_original_map_calls=calls,wall_s=time.monotonic()-start,
        trial_impulses=p.tolist(),trial_generalized_velocity=state.tolist(),
        scope='one original-normalblock-postlocal start, one bounded original map solve; no restart/tuning or native work-budget change')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--analytic-jacobian',action='store_true')
    a=p.parse_args();solve(a.packet,a.output,a.analytic_jacobian)
