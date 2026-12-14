"""Readonly ORIGINAL rigid-point force gauge audit. NO roots/maps/LU/native/World.

This checks supplied matrices without changing them. Scalar cone interval theory
is documented in the frozen plan; no force interval/candidate is selected here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np


def decode(v,shape=None):
    a=np.array([struct.unpack('>d',bytes.fromhex(x[4:]))[0] for x in v])
    return a.reshape(shape,order='F') if shape else a


def cross(r):
    x,y,z=r;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def inf(m):return float(np.linalg.norm(m,ord=np.inf))


def fields(row):
    return {key:decode(row[key],(3,6) if key in ('jac','response','angular','spin_response') else None)
            for key in ('normal','arm','jac','response','angular','spin_response')}


def audit(p):
    rows=p['rows'];work=1;target=rows[0]['slot'][1]
    actual=[r for r in rows if decode(r['approach_speed'])[0]==0.]
    structural=(len(rows)==3 and target!=0 and decode(p['bodies'][target]['inverse_mass'])[0]>0.
        and all(r['slot'][1]==target and r['slot'][0]>=4 for r in rows)
        and len(actual)==2 and sum(decode(r['approach_speed'])[0]>0. for r in rows)==1)
    if structural:
        w,s=actual
        structural=w['slot'][0]==s['slot'][0] and all(w[k]==s[k] for k in ('normal','angular','spin_response'))
    if not structural:return dict(classification='structural_ineligible',readonly_math_units=work)
    work+=1;w,s=map(fields,actual);n=w['normal'];d=w['arm']-s['arm'];D=cross(d)
    eps=np.finfo(float).eps
    j_error=inf(w['jac']-s['jac']+D@w['angular'])
    j_bound=64.*eps*(inf(w['jac'])+inf(s['jac'])+inf(D)*inf(w['angular']))
    r_error=inf(w['response']-s['response']+D@w['spin_response'])
    r_bound=64.*eps*(inf(w['response'])+inf(s['response'])+inf(D)*inf(w['spin_response']))
    normal_error=abs(float(n@n)-1.)
    valid=normal_error<=64.*eps and np.linalg.norm(d)>0. and j_error<=j_bound and r_error<=r_bound
    report=dict(classification='valid_nullspace' if valid else 'invalid_applicability',
        normal_unit_error=normal_error,normal_unit_bound=64.*eps,
        rigid_point_jacobian_error=j_error,rigid_point_jacobian_bound=j_bound,
        rigid_response_identity_error=r_error,rigid_response_identity_bound=r_bound,
        point_separation_mm=float(np.linalg.norm(d)),readonly_math_units=work)
    if not valid:return report
    work+=1;g=d/np.linalg.norm(d);body=p['bodies'][target]
    mass=decode(body['inverse_mass'])[0];inertia=decode(body['inverse_inertia'],(3,3))
    def b(row):
        out=np.zeros((12,3));out[:3,:]=mass*np.eye(3)
        out[3:6,:]=inertia@cross(row['arm']);out[6:,:]=-row['response'].T
        return out
    bw,bs=b(w),b(s);response=bw@g-bs@g
    error=inf(response);bound=64.*eps*(inf(bw)+inf(bs))*inf(g)
    report.update(readonly_math_units=work,gauge_direction=g.tolist(),
        original_generalized_force_gauge_response=response.tolist(),
        generalized_response_norm=error,generalized_response_bound=bound,
        response_nullspace_passed=bool(error<=bound),
        normal_load_gauge_slope=float(n@g),tangent_load_gauge_slope=(g-n*(n@g)).tolist())
    if error>bound:report['classification']='nullspace_bound_RED'
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    population=json.loads((a.sources/'population.json').read_text());assert len(population['cases'])==33
    invalid={'inconsistent_point_jacobian','nonunit_shared_normal'}
    structural={'analytic_normal_loaded','analytic_separating_cached','analytic_coulomb_slide',
        'analytic_angular_stick','analytic_angular_roll_twist','analytic_speculative_normal','analytic_offcentre_stick',
        'mismatched_normals','mismatched_angular','mismatched_spin_response','nondynamic_body',
        'extra_coupled_row','different_actual_links','no_speculative_row'}
    cases={};failures=[]
    for c in population['cases']:
        name=c['name'];path=a.sources/(name+'-source.json');content=path.read_bytes()
        assert hashlib.sha256(content).hexdigest()==c['sha256']
        report=audit(json.loads(content));expected='invalid_applicability' if name in invalid else 'structural_ineligible' if name in structural else 'valid_nullspace'
        report.update(expected_classification=expected,source_sha256=hashlib.sha256(content).hexdigest())
        report['expectation_passed']=report['classification']==expected
        if not report['expectation_passed']:failures.append(name)
        cases[name]=report
    counts={kind:sum(r['classification']==kind for r in cases.values())
        for kind in ('valid_nullspace','invalid_applicability','structural_ineligible')}
    assert sum(counts.values())==33 or failures
    result=dict(frozen_plan='BOTH_STICKING_GAUGE_AUDIT_PLAN.md@f8dd0e7',cases=cases,classification_counts=counts,
        expectations_passed=33-len(failures),total_cases=33,failed_expectations=failures,
        readonly_math_units=sum(v['readonly_math_units'] for v in cases.values()),
        aggregate_status='PASS_OPERATOR_AUDIT_ONLY' if not failures else 'RED',
        force_candidate_solves=0,force_interval_solves=0,factorizations=0,original_map_reads=0,
        native_sweeps=0,world_steps=0,original_operators_or_sources_modified=False,
        world_integration_allowed=False,runtime_adoption_or_new_wheel=False)
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    if failures:raise SystemExit('RED: preserved failed operator audit expectations')


if __name__=='__main__':main()
