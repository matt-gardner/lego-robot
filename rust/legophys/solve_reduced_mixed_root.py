"""Exact shared-angular-torque reduction, one256-call original-law root oracle.

Only admits the observed one-speculative/two-actual patch with bit-identical
actual normals/angular Jacobians/responses. Aggregate angular cone is exactly
the Minkowski sum of the two identical interval×rolling-disk cones, scaled by
normal load. Restoring per-row torque proportional to load preserves original
fixedpoints and affine momentum; no coefficient/model/normal-friction QP change.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares
from analyze_mixed_transition import decode,constraint
from mixed_projection_jacobian import cap_derivative


def run(path,output):
    start=time.monotonic()
    packet=decode(json.loads(path.read_text()))
    assert packet['pile_rows']==0 and len(packet['rows'])==3
    rows=packet['rows'];body=packet['bodies'][rows[0]['slot'][1]]
    hs=[];rs=[]
    for row in rows:
        h,r=constraint(row,body);hs.append(h);rs.append(r)
    assert rows[0]['approach_speed'][0]>0 and rows[1]['approach_speed'][0]==rows[2]['approach_speed'][0]==0
    for key in ('normal','angular','spin_response'):
        assert np.array_equal(rows[1][key],rows[2][key]),key
    original_u=np.array(body['velocity']+body['spin']+packet['dq'])
    free=original_u.copy()
    for row,r in zip(rows,rs):
        free-=r@np.r_[row['impulse'],row['torque']]
    h=np.vstack([rows[0]['normal']@hs[0][:3],hs[1][:3],hs[2][:3],hs[1][3:]])
    r=np.column_stack([rs[0][:,:3]@rows[0]['normal'],rs[1][:,:3],rs[2][:,:3],rs[1][:,3:]])
    response=h@r;constant=h@free
    old=np.r_[rows[0]['normal']@rows[0]['impulse'],rows[1]['impulse'],rows[2]['impulse'],rows[1]['torque']+rows[2]['torque']]
    scale=np.sqrt(np.diag(response));identity=np.eye(10)
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    angular=inertia+rows[1]['angular']@rows[1]['spin_response'].T
    calls=jac_calls=0
    def cap(v,radius):
        length=np.linalg.norm(v)
        return v*radius/length if length>radius else v
    def projection(x,derivative=False):
        velocity=constant+response@x
        delta=np.zeros(10);j=np.zeros((10,10))
        n=rows[0]['normal'];kn=n@rows[0]['k']@n
        trial=x[0]-(velocity[0]+rows[0]['approach_speed'][0])/kn
        delta[0]=max(0.,trial)-x[0]
        j[0]=(identity[0]-response[0]/kn if trial>0 else np.zeros(10))-identity[0]
        total_load=0.;dtotal=np.zeros(10)
        for row,offset in zip(rows[1:],(1,4)):
            n=row['normal'];e=identity[offset:offset+3]
            load=n@x[offset:offset+3];dload=n@e
            if load>0: total_load+=load;dtotal+=dload
            v=velocity[offset:offset+3];kn=n@row['k']@n
            next_load=max(0.,load-(n@v)/kn)
            dnext=dload-(n@response[offset:offset+3])/kn if next_load>0 else np.zeros(10)
            denominator=np.trace(row['k'])-kn
            trial=x[offset:offset+3]-(v+row['k']@n*(next_load-load))/denominator
            dtrial=e-(response[offset:offset+3]+np.outer(row['k']@n,dnext-dload))/denominator
            p=np.eye(3)-np.outer(n,n);tangent=trial-n*(n@trial)
            delta[offset:offset+3]=n*next_load+cap(tangent,next_load)-x[offset:offset+3]
            cx,cr=cap_derivative(tangent,next_load)
            j[offset:offset+3]=np.outer(n,dnext)+cx@p@dtrial+np.outer(cr,dnext)-e
        n=rows[1]['normal'];p=np.eye(3)-np.outer(n,n)
        trial=x[7:]-velocity[7:]/np.trace(angular)
        dtrial=identity[7:]-response[7:]/np.trace(angular)
        axial=n@trial
        if axial < -5*total_load: dax=-5*dtotal
        elif axial > 5*total_load: dax=5*dtotal
        else: dax=n@dtrial
        tangent=trial-n*axial
        delta[7:]=n*np.clip(axial,-5*total_load,5*total_load)+cap(tangent,.5*total_load)-x[7:]
        cx,cr=cap_derivative(tangent,.5*total_load)
        j[7:]=np.outer(n,dax)+cx@p@dtrial+np.outer(cr,.5*dtotal)-identity[7:]
        return j if derivative else delta
    initial=projection(old)
    exact=projection(old,True);numeric=np.empty_like(exact)
    for col in range(10):
        step=max(1e-3,abs(old[col])*1e-7);dx=identity[col]*step
        numeric[:,col]=(projection(old+dx)-projection(old-dx))/(2*step)
    derivative_error=float(np.linalg.norm(exact-numeric)/max(1.,np.linalg.norm(numeric)))
    assert derivative_error<1e-5,derivative_error
    def residual(y):
        nonlocal calls
        calls+=1
        if time.monotonic()-start>30.:raise TimeoutError('predeclared30s bound')
        return projection(y/scale)*scale
    def jac(y):
        nonlocal jac_calls
        jac_calls+=1
        return scale[:,None]*projection(y/scale,True)/scale[None,:]
    result=least_squares(residual,old*scale,jac=jac,method='trf',x_scale='jac',
        max_nfev=256,ftol=1e-14,xtol=1e-14,gtol=1e-14)
    x=result.x/scale;raw=projection(x);u=free+r@x
    loads=[float(row['normal']@x[offset:offset+3]) for row,offset in zip(rows[1:],(1,4))]
    total=sum(loads)
    full=np.r_[x[0],x[1:4],x[7:]*loads[0]/total,x[4:7],x[7:]*loads[1]/total]
    report=dict(schema='exact-shared-torque-reduced-root-v1',source=str(path),
        derivative_check_relative_error=derivative_error,initial_reduced_map_norm=float(np.linalg.norm(initial)),
        final_reduced_map_norm=float(np.linalg.norm(raw)),nfev=result.nfev,njev=result.njev,
        actual_residual_calls=calls,actual_jacobian_calls=jac_calls,declared_max_residual_calls=256,
        optimizer_success=bool(result.success),optimizer_message=result.message,
        reduced_raw_acceptance=bool(np.linalg.norm(raw)<=1e-6),
        actual_row_update_norm_acceptance=False,final_raw_per_row_native_norm_max=None,
        native_first_sweep_checked=False,native_root_or_task_fix_claim=False,
        trial_impulses=full.tolist(),trial_generalized_velocity=u.tolist(),
        trial_reduced_impulses=x.tolist(),normal_loads=loads,wall_s=time.monotonic()-start,
        free_velocity_reconstruction_error=float(np.max(np.abs(free+r@old-original_u))),
        scope='one exact coordinate reduction/one measured-state start/256call bound; original-native firstsweep required')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.packet,a.output)
