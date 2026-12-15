"""Read ONE frozen geometry-linear cohort; never execute or retune a solver."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

NAMES=('original','permuted_all_rows','rotated_world','symmetric_noop',
       'baseline-1280-pre_local','normal_block-1280-pre_local',
       'analytic_normal_loaded','analytic_separating_cached','analytic_coulomb_slide',
       'analytic_angular_stick','analytic_angular_roll_twist','analytic_speculative_normal',
       'analytic_offcentre_stick')


def vector(path):
    return [struct.unpack('>d',bytes.fromhex(v[4:]))[0]
            for v in json.loads(path.read_text())['generalized_velocity']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--implementation',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cases={};receipts={};errors=[]
    for name in NAMES:
        path=a.folder/(name+'-report.json')
        try:
            r=json.loads(path.read_text());receipts[name]=r
            internal=2+r['mode_calls']+r['original_pgs_sweeps']+r['original_update_stop_checks']
            assert internal==r['internal_work_including_initial_final_checks']
            assert internal+1==r['total_work_with_native_check']<=256
            assert r['world_steps']==0 and not r['new_runtime_or_wheel']
            assert r['all_finite_modes_before_selection'] and r['no_hidden_full_fallback']
            traces=r['mode_traces']
            assert sum(t['calls'] for t in traces)==r['mode_calls']
            if r['geometry_applicable']:
                assert len(traces)==2 and r['original_pgs_sweeps']==0
                assert all(t['all_rolling_signs_considered'] for t in traces)
                for t in traces:
                    assert sum(t['work_counts'].values())==t['calls']
                    assert t['rigid_identity_error']<=t['rigid_identity_bound']
                    assert len(t['candidates'])==2
                    assert sorted(c['sign'] for c in t['candidates'])==[-1.,1.]
                assert r['total_work_with_native_check']<=17
            if r['qualified']:
                assert r['actual_native_passed'] and r['actual_native_attempted']
                assert r['final_original_map_norm']<=1e-6
                assert r['original_cone_excess']<=r['cone_roundoff_bound']
                assert r['affine_free_velocity_drift']<=r['affine_roundoff_bound']
                assert r['native_evidence']['original_native_first_sweep']<=1e-6
            source=a.sources/(name+'-source.json')
            cases[name]=dict(qualified=r['qualified'],pgs=r['original_pgs_sweeps'],
                mode_calls=r['mode_calls'],work=r['total_work_with_native_check'],
                original_map=r['final_original_map_norm'],native_evidence=r['native_evidence'],
                admitted_modes=sum(c.get('accepted',False) for t in traces for c in t.get('candidates',[])),
                rejected_modes=sum(not c.get('accepted',False) for t in traces for c in t.get('candidates',[])),
                report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        except Exception as error:
            errors.append(dict(case=name,error=repr(error)))
            cases[name]=dict(qualified=False,receipt_error=repr(error))
    covariance={}
    try:
        original=vector(a.folder/'original-report-witness.json')
        permuted=vector(a.folder/'permuted_all_rows-report-witness.json')
        rotated=vector(a.folder/'rotated_world-report-witness.json')
        expected=[original[i] for i in (2,0,1,5,3,4)]+original[6:]
        covariance=dict(permutation_velocity_error=max(abs(x-y) for x,y in zip(original,permuted)),
                        proper_rotation_velocity_error=max(abs(x-y) for x,y in zip(expected,rotated)))
        assert max(covariance.values())<1e-8
        noop=receipts['symmetric_noop']
        assert noop['original_no_op'] and noop['mode_calls']==0 and noop['original_pgs_sweeps']==0
    except Exception as error:
        errors.append(dict(control='covariance/noop',error=repr(error)))
    passed=sum(r['qualified'] for r in cases.values())
    result=dict(frozen_plan='GEOMETRY_LINEAR_MODE_PLAN.md@69bf16f',implementation=a.implementation,
        cases=cases,covariance=covariance,receipt_errors=errors,qualified=passed,total_cases=len(NAMES),
        aggregate_status='PASS_NUMERIC_ONLY' if passed==len(NAMES) and not errors else 'RED',
        world_integration_allowed=False,runtime_adoption_or_new_wheel=False,
        no_failed_case_removed=True,no_solver_execution_in_this_reporter=True)
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
