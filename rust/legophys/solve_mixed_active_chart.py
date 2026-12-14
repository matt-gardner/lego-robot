"""Finite ORIGINAL-law mixed-patch charts, general current-state ranking.

One normal-only speculative and two actual rows with identical angular law.
Enumerates BOTH slide/stick assignments, ranked only by current Coulomb cone
utilization; no target/tick/row-ID selector, frozen-root seed or outcome metric.
Both candidates share a TOTAL256 residual-call bound. This is test/oracle work,
not a production solver, equal-work claim, physical policy or dynamics fallback.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import least_squares
from analyze_mixed_transition import decode,constraint,cones
from mixed_projection_jacobian import original_map


def solve_one(packet,order,limit):
    start=time.monotonic()
    rows=[copy.deepcopy(packet['rows'][i]) for i in order]
    body=packet['bodies'][rows[0]['slot'][1]]
    hs=[];rs=[]
    for row in rows:
        h,r=constraint(row,body);hs.append(h);rs.append(r)
    for key in ('normal','angular','spin_response'):
        assert np.array_equal(rows[1][key],rows[2][key]),key
    original_u=np.array(body['velocity']+body['spin']+packet['dq'])
    free=original_u.copy()
    for row,r in zip(rows,rs):free-=r@np.r_[row['impulse'],row['torque']]
    h=np.vstack([rows[0]['normal']@hs[0][:3],hs[1][:3],hs[2][:3],hs[1][3:]])
    r=np.column_stack([rs[0][:,:3]@rows[0]['normal'],rs[1][:,:3],rs[2][:,:3],rs[1][:,3:]])
    response=h@r;constant=h@free
    old=np.r_[rows[0]['normal']@rows[0]['impulse'],rows[1]['impulse'],rows[2]['impulse'],rows[1]['torque']+rows[2]['torque']]
    scale=np.sqrt(np.diag(response));identity=np.eye(10)
    n=rows[1]['normal'];projection=np.eye(3)-np.outer(n,n)
    seed=np.eye(3)[np.argmin(np.abs(n))];t0=np.cross(n,seed);t0/=np.linalg.norm(t0)
    tangent_basis=np.column_stack([t0,np.cross(n,t0)])
    dnweak=n@identity[1:4];dntotal=dnweak+n@identity[4:7]
    def chart(x,derivative=False):
        v=constant+response@x
        f=np.zeros(10);j=np.zeros((10,10))
        f[0]=v[0]+rows[0]['approach_speed'][0];j[0]=response[0]
        f[1]=n@v[1:4];j[1]=n@response[1:4]
        f[2:5]=v[4:7];j[2:5]=response[4:7]
        weak_v=projection@v[1:4];length=np.linalg.norm(weak_v)
        if length==0:raise ValueError('sliding chart has zero tangential velocity')
        weak_direction=weak_v/length
        dweak=(np.eye(3)-np.outer(weak_direction,weak_direction))/length@projection@response[1:4]
        load=n@x[1:4];total=n@(x[1:4]+x[4:7])
        f[5:7]=tangent_basis.T@(x[1:4]+load*weak_direction)
        j[5:7]=tangent_basis.T@(identity[1:4]+np.outer(weak_direction,dnweak)+load*dweak)
        f[7]=n@v[7:];j[7]=n@response[7:]
        rolling=projection@v[7:];length=np.linalg.norm(rolling)
        if length==0:raise ValueError('rolling chart has zero rolling velocity')
        direction=rolling/length
        drolling=(np.eye(3)-np.outer(direction,direction))/length@projection@response[7:]
        f[8:]=tangent_basis.T@(x[7:]+.5*total*direction)
        j[8:]=tangent_basis.T@(identity[7:]+.5*np.outer(direction,dntotal)+.5*total*drolling)
        return j if derivative else f
    exact=chart(old,True);numeric=np.empty_like(exact)
    for col in range(10):
        step=1e-5;dx=identity[col]*step
        numeric[:,col]=(chart(old+dx)-chart(old-dx))/(2*step)
    error=float(np.linalg.norm(exact-numeric)/max(1.,np.linalg.norm(numeric)))
    assert error<1e-4,error
    row_scale=1/np.linalg.norm(exact/scale[None,:],axis=1)
    calls=jacs=0
    def residual(y):
        nonlocal calls
        calls+=1
        if time.monotonic()-start>30.:raise TimeoutError('predeclared30s bound')
        return chart(y/scale)*row_scale
    def jac(y):
        nonlocal jacs
        jacs+=1
        return row_scale[:,None]*chart(y/scale,True)/scale[None,:]
    result=least_squares(residual,old*scale,jac=jac,method='trf',x_scale='jac',
        max_nfev=limit,ftol=1e-14,xtol=1e-14,gtol=1e-14)
    x=result.x/scale;u=free+r@x
    loads=[float(n@x[1:4]),float(n@x[4:7])];total=sum(loads)
    local_full=np.r_[x[0],x[1:4],x[7:]*loads[0]/total,x[4:7],x[7:]*loads[1]/total]
    full_parts={order[0]:local_full[:1],order[1]:local_full[1:7],order[2]:local_full[7:]}
    original_order=np.concatenate([full_parts[i] for i in range(3)])
    hf=np.vstack([rows[0]['normal']@hs[0][:3],hs[1],hs[2]])
    rf=np.column_stack([rs[0][:,:3]@rows[0]['normal'],rs[1],rs[2]])
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    raw=original_map(local_full,rows,[0,1,7],hf@rf,hf@free,inertia)
    row_norm=max(abs(raw[0]),np.linalg.norm(raw[1:4]),np.linalg.norm(raw[4:7]),np.linalg.norm(raw[7:10]),np.linalg.norm(raw[10:13]))
    cone_rows=[cones(rows[1],local_full[1:7]),cones(rows[2],local_full[7:])]
    cone_excess=max(max(-c['load'],c['tangent_excess'],c['rolling_excess'],c['twisting_excess']) for c in cone_rows)
    roundoff=64*np.finfo(float).eps*(1+np.linalg.norm(local_full))
    accepted=bool(row_norm<=1e-6 and x[0]>0 and min(loads)>0 and cone_excess<=roundoff)
    return dict(mode_order_speculative_sliding_sticking=order,
        seeded_from_root=False,derivative_check_relative_error=error,
        chart_equation_max=float(np.max(np.abs(chart(x)))),normal_loads=loads,actual_cones=cone_rows,
        cone_excess_roundoff=float(cone_excess),candidate_accepted_by_original_map=accepted,
        final_raw_per_row_native_norm_max=float(row_norm),final_raw_projection_max=float(np.max(np.abs(raw))),
        nfev=result.nfev,njev=result.njev,actual_residual_calls=calls,actual_jacobian_calls=jacs,
        candidate_residual_call_ceiling=limit,optimizer_success=bool(result.success),optimizer_message=result.message,
        trial_impulses=original_order.tolist(),trial_generalized_velocity=u.tolist(),
        native_first_sweep_checked=False,native_root_or_task_fix_claim=False,wall_s=time.monotonic()-start)


def source_fixedpoint(packet):
    rows=copy.deepcopy(packet['rows']);body=packet['bodies'][rows[0]['slot'][1]]
    hs=[];rs=[];p=[];offsets=[];offset=0;excess=0.
    for row in rows:
        h,r=constraint(row,body);offsets.append(offset)
        if row['approach_speed'][0]>0:
            d=np.r_[row['normal'],[0.,0.,0.]][:,None]
            hs.append(d.T@h);rs.append(r@d);p.append(row['normal']@row['impulse']);offset+=1
        else:
            hs.append(h);rs.append(r);p.extend(np.r_[row['impulse'],row['torque']]);offset+=6
        c=cones(row,np.r_[row['impulse'],row['torque']])
        excess=max(excess,-c['load'],c['tangent_excess'],c['rolling_excess'],c['twisting_excess'])
    h=np.vstack(hs);r=np.column_stack(rs);p=np.array(p)
    u=np.array(body['velocity']+body['spin']+packet['dq']);free=u-r@p
    inertia=np.asarray(body['inverse_inertia']).reshape((3,3),order='F')
    raw=original_map(p,rows,offsets,h@r,h@free,inertia)
    norms=[]
    for row,offset in zip(rows,offsets):
        norms.extend([abs(raw[offset])] if row['approach_speed'][0]>0 else
            [np.linalg.norm(raw[offset:offset+3]),np.linalg.norm(raw[offset+3:offset+6])])
    return max(norms),excess,64*np.finfo(float).eps*(1+np.linalg.norm(p))


def run(path,output):
    packet=decode(json.loads(path.read_text()))
    assert packet['pile_rows']==0 and len(packet['rows'])==3
    spec=[i for i,r in enumerate(packet['rows']) if r['approach_speed'][0]>0]
    actual=[i for i,r in enumerate(packet['rows']) if r['approach_speed'][0]==0]
    assert len(spec)==1 and len(actual)==2
    assert len({r['slot'][1] for r in packet['rows']})==1
    existing,excess,roundoff=source_fixedpoint(packet)
    if existing<=1e-6 and excess<=roundoff:
        result=dict(schema='original-mixed-active-chart-v2',source=str(path),
            status='already_original_fixedpoint_unchanged',source_original_map_norm=float(existing),
            total_residual_calls=0,total_residual_call_ceiling=256,
            original_law_candidate_accepted=False,accepted_without_mode_pivot=True,
            candidates=[],native_first_sweep_checked=False,native_root_or_task_fix_claim=False)
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(result,indent=2,allow_nan=False))
        return result
    def utilization(i):
        row=packet['rows'][i];n=np.array(row['normal']);p=np.array(row['impulse']);load=n@p
        assert load>0,'this chart family requires currently positive actual loads'
        return float(np.linalg.norm(p-n*load)/load)
    actual.sort(key=lambda i:-utilization(i))
    orders=[[spec[0],actual[0],actual[1]],[spec[0],actual[1],actual[0]]]
    candidates=[solve_one(packet,order,128) for order in orders]
    accepted=[i for i,c in enumerate(candidates) if c['candidate_accepted_by_original_map']]
    total_calls=sum(c['actual_residual_calls'] for c in candidates)
    assert total_calls<=256
    result=dict(schema='original-mixed-active-chart-v2',source=str(path),
        ranking='descending current Coulomb cone utilization only',ranked_actual_rows=actual,
        ranked_utilizations=[utilization(i) for i in actual],finite_candidates=2,
        total_residual_calls=total_calls,total_residual_call_ceiling=256,
        original_law_candidate_accepted=bool(accepted),selected_candidate=accepted[0] if accepted else None,
        candidates=candidates,native_first_sweep_checked=False,native_root_or_task_fix_claim=False,
        scope='two finite original-law mode assignments; no target/tick/root/outcome selector or parameter search')
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('packet',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.packet,a.output)
