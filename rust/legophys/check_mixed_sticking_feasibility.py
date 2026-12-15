"""ONE bounded convex feasibility oracle for an original frozen sticking mode.

This is NOT an associated friction-cone QP replacing Coulomb dynamics. All
loaded actual row linear/angular velocities are fixed to zero, speculative
normal velocity keeps its original approach term, and original cones decide
feasibility. No dynamics, native coefficients, sweeps or outcome gates change.
A numerical solver flag is evidence only, not a native root/infeasibility proof.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import scipy.sparse as sp
import clarabel
from analyze_mixed_transition import decode,constraint,cones


def check(path,output):
    start=time.monotonic()
    packet=decode(json.loads(path.read_text()))
    assert packet['pile_rows']==0 and len(packet['rows'])==3
    rows=packet['rows']
    body=packet['bodies'][rows[0]['slot'][1]]
    u=np.array(body['velocity']+body['spin']+packet['dq'])
    hs,rs,old,bias,offsets=[],[],[],[],[]
    offset=0
    for row in rows:
        h,r=constraint(row,body)
        offsets.append(offset)
        if row['approach_speed'][0]>0:
            d=np.r_[row['normal'],[0.,0.,0.]][:,None]
            hs.append(d.T@h);rs.append(r@d)
            old.append(row['normal']@row['impulse']);bias.append(row['approach_speed'][0]);offset+=1
        else:
            hs.append(h);rs.append(r)
            old.extend(np.r_[row['impulse'],row['torque']]);bias.extend(np.zeros(6));offset+=6
    h=np.vstack(hs); response=np.column_stack(rs)
    old=np.array(old);bias=np.array(bias)
    free=u-response@old
    k=h@response
    scale=np.sqrt(np.diag(k))
    equality=k/scale[:,None]/scale[None,:]
    target=-(h@free+bias)/scale
    aa=[equality];bb=[target];kk=[clarabel.ZeroConeT(len(target))]
    cone_descriptions=[]
    for row,offset in zip(rows,offsets):
        n=row['normal']
        if row['approach_speed'][0]>0:
            g=np.zeros((1,len(old)));g[0,offset]=1
            blocks=[(g,clarabel.NonnegativeConeT(1),'speculative_nonnegative_normal')]
        else:
            seed=np.eye(3)[np.argmin(np.abs(n))]
            t0=np.cross(n,seed);t0/=np.linalg.norm(t0)
            t1=np.cross(n,t0)
            g=np.zeros((3,len(old)))
            g[0,offset:offset+3]=n;g[1,offset:offset+3]=t0;g[2,offset:offset+3]=t1
            rolling=np.zeros_like(g)
            rolling[0,offset:offset+3]=.5*n
            rolling[1,offset+3:offset+6]=t0;rolling[2,offset+3:offset+6]=t1
            twisting=np.zeros((2,len(old)))
            twisting[:,offset:offset+3]=5*n
            twisting[0,offset+3:offset+6]=n;twisting[1,offset+3:offset+6]=-n
            blocks=[(g,clarabel.SecondOrderConeT(3),'coulomb'),
                    (rolling,clarabel.SecondOrderConeT(3),'rolling'),
                    (twisting,clarabel.NonnegativeConeT(2),'twisting')]
        for g,cone,name in blocks:
            normalized=g/scale[None,:]
            # ONE positive scalar per cone preserves that exact cone.
            normalized/=np.max(np.abs(normalized))
            aa.append(-normalized);bb.append(np.zeros(len(g)));kk.append(cone)
            cone_descriptions.append(dict(kind=name,rows=len(g)))
    a=np.vstack(aa);b=np.concatenate(bb)
    settings=clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_iter=100
    settings.time_limit=30.
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-10
    solver=clarabel.DefaultSolver(sp.csc_matrix((len(old),len(old))),np.zeros(len(old)),
        sp.csc_matrix(a),b,kk,settings)
    result=solver.solve() # ONE mode, ONE invocation, no retries or restarts.
    p=np.asarray(result.x)/scale
    velocity=h@(free+response@p)+bias
    records=[]
    for row,offset in zip(rows,offsets):
        records.append(dict(row_slot=row['slot'],speculative_load=float(p[offset]))
            if row['approach_speed'][0]>0 else dict(row_slot=row['slot'],cones=cones(row,p[offset:offset+6])))
    z=np.asarray(result.z)
    dual_blocks=[];offset=len(target)
    for desc in cone_descriptions:
        v=z[offset:offset+desc['rows']];offset+=desc['rows']
        slack=float(v[0]-np.linalg.norm(v[1:])) if desc['kind'] in ('coulomb','rolling') else float(np.min(v))
        dual_blocks.append(dict(kind=desc['kind'],min_dual_cone_slack=slack))
    report=dict(source=str(path),schema='original-loaded-sticking-feasibility-v1',
        clarabel_version=clarabel.__version__,solver_status=str(result.status),
        iterations=result.iterations,solve_time_s=result.solve_time,wall_s=time.monotonic()-start,
        numerical_feasibility_tolerance=1e-10,max_original_velocity_equation_residual=float(np.max(np.abs(velocity))),
        trial_original_cones=records,trial_impulses=p.tolist(),
        dual_affine_residual=float(np.max(np.abs(a.T@z))),dual_separation=float(-b@z),
        dual_blocks=dual_blocks,solver_primal_residual=result.r_prim,solver_dual_residual=result.r_dual,
        numerical_status_not_native_acceptance=True,native_first_sweep_checked=False,
        no_global_friction_regime_infeasibility_claim=True,
        scope='one all-loaded/sticking convex mode only; flags/approximate dual rays are not native fixed points or rigorous infeasibility certificates')
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('packet',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();check(a.packet,a.output)
