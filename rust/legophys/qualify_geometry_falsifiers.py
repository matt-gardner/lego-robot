"""Reconcile ONE frozen independent20-case geometry factory experiment, no solve."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def decode(v):return [struct.unpack('>d',bytes.fromhex(x[4:]))[0] for x in v]
def read(path):return json.loads(path.read_text())
def distance(a,b):return max(abs(x-y) for x,y in zip(a,b))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--reports',type=Path,required=True);p.add_argument('--implementation',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    population=read(a.sources/'population.json');assert len(population['cases'])==20
    cases={};errors=[];states={};early_audit_schema_derivations=[]
    for c in population['cases']:
        name=c['name'];path=a.reports/(name+'-report.json')
        try:
            r=read(path);source=a.sources/(name+'-source.json')
            assert hashlib.sha256(source.read_bytes()).hexdigest()==population['input_sha256'][name]
            assert r['world_steps']==0
            assert r['mode_calls']==c['expected_mode_calls']
            traces=r['mode_traces']
            if all('calls' in t for t in traces):
                assert sum(t['calls'] for t in traces)==r['mode_calls']
            else:
                # a1a0767 geometry::one early audit returns omit a per-role calls
                # JSON field, but RETURN the charged count1 to the factory.
                # Require the exact early-audit shape and authoritative total2;
                # do not invent an evaluation or loosen any numerical gate.
                assert c['kind']=='boundary' and c['expected_structural']
                assert r['mode_calls']==len(traces)==2
                assert all('calls' not in t and t['geometry_applicable']==False
                           and 'candidates' not in t for t in traces)
                early_audit_schema_derivations.append(dict(case=name,
                    source='geometry.rs@a1a0767: early audit return(None,calls=1,trace)',
                    authoritative_total_mode_calls=r['mode_calls'],
                    role_audit_count=len(traces),candidate_solves=0))
            if c['expected_geometry_applicable']:
                assert len(traces)==2 and all(t['all_rolling_signs_considered'] for t in traces)
                for t in traces:
                    assert sum(t['work_counts'].values())==t['calls']
                    assert sorted(v['sign'] for v in t['candidates'])==[-1.,1.]
                    assert t['rigid_identity_error']<=t['rigid_identity_bound']
            if c['kind']=='positive':
                assert r['qualified'] and r['actual_native_passed'] and r['actual_native_attempted']
                assert r['geometry_applicable'] and r['generic_structural_eligible']
                assert r['original_pgs_sweeps']==0 and not r['original_no_op']
                assert r['total_work_with_native_check']==17
                assert r['final_original_map_norm']<=1e-6
                assert r['original_cone_excess']<=r['cone_roundoff_bound']
                assert r['affine_free_velocity_drift']<=r['affine_roundoff_bound']
                assert r['native_evidence']['original_native_first_sweep']<=1e-6
                state=decode(read(a.reports/(name+'-report-witness.json'))['generalized_velocity']);states[name]=state
                expected=read(a.sources/(name+'-verification-only.json'))
                assert expected['construction_passed'] and expected['verification_only_not_solver_seed']
                cases[name]=dict(expectation_passed=True,native_evidence=r['native_evidence'],
                    candidate_vs_manufactured_velocity_error=distance(state,decode(expected['generalized_velocity'])),
                    no_uniqueness_requirement=True,work=17)
            else:
                assert r['structural_eligible']==c['expected_structural']
                assert r['geometry_applicable']==c['expected_geometry_applicable']
                assert not r['candidate_returned']
                assert not r['actual_native_attempted'] and not r['state_or_impulse_applied']
                assert r['original_pgs_sweeps']==0
                if c['kind']=='law_rejection':
                    assert r['work_with_checks_and_native_reservation']==17
                    expected=read(a.sources/(name+'-verification-only.json'))
                    assert expected['construction_passed']
                    assert all(not v['accepted'] for t in traces for v in t['candidates'])
                else:
                    assert r['work_with_checks_and_native_reservation']==r['mode_calls']
                    assert all(t['geometry_applicable']==False and 'candidates' not in t for t in traces)
                cases[name]=dict(expectation_passed=True,mode_calls=r['mode_calls'],
                    work=r['work_with_checks_and_native_reservation'],candidate_returned=False)
            cases[name]['report_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as error:
            errors.append(dict(case=name,error=repr(error)))
            cases[name]=dict(expectation_passed=False,error=repr(error))
    covariance={}
    try:
        base=states['positive_speed'];transformed=[base[i] for i in (2,0,1,5,3,4)]+base[6:]
        covariance=dict(properrotation_permutation_error=distance(transformed,states['properrotation_permutation']),
                        stale_cache_free_problem_velocity_error=distance(base,states['stale_cache']))
        assert max(covariance.values())<1e-8
    except Exception as error:errors.append(dict(control='covariance/free-cache-invariance',error=repr(error)))
    passed=sum(v['expectation_passed'] for v in cases.values())
    result=dict(frozen_plan='GEOMETRY_FALSIFIER_PLAN.md@f33dcf8',implementation=a.implementation,
        independent_construction_passed=population['independent_construction_passed'],
        cases=cases,covariance=covariance,receipt_errors=errors,expectations_passed=passed,total_cases=20,
        early_audit_per_role_count_source_derivations=early_audit_schema_derivations,
        initial_reporter_schema_error_receipt_preserved=True,
        aggregate_status='PASS_NUMERIC_ONLY' if passed==20 and not errors else 'RED',
        verification_maps_separate_from_solver=population['verification_map_evaluations'],
        world_integration_allowed=False,runtime_adoption_or_new_wheel=False,no_solver_executed_by_reporter=True)
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
