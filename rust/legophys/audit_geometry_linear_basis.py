"""Audit the frozen rigid-contact basis BEFORE any linear force candidate solve.
No LU/root/PGS/World call. Trial positive loads below are cone identity checks,
NOT source state changes, solver starts, selected roots or physical outcomes.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from response_scaled_solve import FrozenProblem
from analyze_mixed_transition import cross,cones
from qualify_response_scaled import NAMES


def audit(packet):
    p=FrozenProblem(packet);rows=p.rows
    current=p.value(p.p0);excess,roundoff,_=p.cone_check(p.p0)
    noop=p.raw_norm(current)<=1e-6 and excess<=roundoff
    actual=[i for i,r in enumerate(rows) if r['approach_speed'][0]==0]
    spec=[i for i,r in enumerate(rows) if r['approach_speed'][0]>0]
    if len(rows)!=3 or len(actual)!=2 or len(spec)!=1:
        return dict(structurally_applicable=False,original_noop=noop,no_candidate_solve_executed=True)
    a,b=(rows[i] for i in actual)
    assert np.array_equal(a['normal'],b['normal']) and np.array_equal(a['angular'],b['angular'])
    assert np.array_equal(a['spin_response'],b['spin_response'])
    results=[]
    for weak,strong in (actual,actual[::-1]):
        a,b=rows[weak],rows[strong];n=a['normal'];d=a['arm']-b['arm']
        dn=float(n@d);dt=d-n*dn
        identity=a['jac']-b['jac']+cross(d)@a['angular']
        err=float(np.linalg.norm(identity,np.inf))
        bound=64*np.finfo(float).eps*(np.linalg.norm(a['jac'],np.inf)+np.linalg.norm(b['jac'],np.inf)
            +np.linalg.norm(cross(d),np.inf)*np.linalg.norm(a['angular'],np.inf))
        geometry_bound=64*np.finfo(float).eps*np.linalg.norm(d)
        applicable=bool(abs(n@n-1)<=64*np.finfo(float).eps and np.linalg.norm(dt)>geometry_bound
                        and abs(dn)>geometry_bound and err<=bound)
        record=dict(role_indices=[weak,strong],unit_normal_error=float(abs(n@n-1)),
            witness_normal_offset_mm=dn,projected_line_length_mm=float(np.linalg.norm(dt)),
            geometry_roundoff_bound_mm=float(geometry_bound),rigid_identity_error=err,rigid_identity_roundoff_bound=float(bound),
            mathematically_applicable=applicable)
        if applicable:
            e=dt/np.linalg.norm(dt);directions=[]
            for sign in (-1,1):
                roll=sign*e;slip=np.sign(sign*dn)*np.cross(e,n);slip/=np.linalg.norm(slip)
                # Independent geometric kinematic identity for a unit-magnitude
                # abstract roll, not a velocity/root forced onto the source.
                weak_velocity=np.cross(roll,d)
                assert abs(n@roll)<1e-12 and abs(n@weak_velocity)<1e-12
                assert weak_velocity@slip>0
                assert np.linalg.norm(np.cross(weak_velocity,slip))<1e-12
                pw=.75*(n-slip);ps=1.25*n+.1*e
                lw=float(n@pw);ls=float(n@ps);total=lw+ls
                torque=.2*n-.5*total*roll
                ca=cones(a,np.r_[pw,torque*lw/total]);cb=cones(b,np.r_[ps,torque*ls/total])
                cone_excess=max(max(-c['load'],c['tangent_excess'],c['rolling_excess'],c['twisting_excess']) for c in (ca,cb))
                cone_bound=64*np.finfo(float).eps*(1+np.linalg.norm(pw)+np.linalg.norm(ps)+np.linalg.norm(torque))
                assert cone_excess<=cone_bound
                directions.append(dict(sign=sign,rolling_direction=roll.tolist(),sliding_direction=slip.tolist(),
                    unit_roll_weak_speed_mm_s=float(np.linalg.norm(weak_velocity)),
                    original_force_cone_identity_excess=float(cone_excess)))
            record['direction_identities']=directions
        elif not noop:
            raise AssertionError(('non-noop frozen real case failed rigid geometry audit',record))
        results.append(record)
    return dict(structurally_applicable=True,original_noop=noop,roles=results,no_candidate_solve_executed=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result={name:audit(json.loads((a.sources/(name+'-source.json')).read_text())) for name in NAMES}
    a.output.write_text(json.dumps(dict(plan='GEOMETRY_LINEAR_MODE_PLAN.md@69bf16f',cases=result,
        no_linear_candidate_solve_or_root_seed=True,world_steps=0),indent=2)+'\n')
    for name,value in result.items():
        print(name,'structural',value['structurally_applicable'],'noop',value['original_noop'])
        for role in value.get('roles',[]):print(' ',role['role_indices'],'dn_mm',role['witness_normal_offset_mm'],
            'identity',role['rigid_identity_error'],'bound',role['rigid_identity_roundoff_bound'],'applicable',role['mathematically_applicable'])
