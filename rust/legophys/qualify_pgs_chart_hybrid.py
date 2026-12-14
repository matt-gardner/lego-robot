"""Reconcile the ONE frozen hybrid receipt population. Never runs/retunes a solve."""
import argparse
import hashlib
import json
from pathlib import Path
from qualify_response_scaled import NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cases={}
    for name in NAMES:
        path=a.folder/(name+'-report.json');r=json.loads(path.read_text())
        expected_internal=1+r['original_pgs_sweeps']+r['original_update_stop_checks']+r['chart_calls']+1
        assert expected_internal==r['internal_work_including_initial_final_checks']
        assert expected_internal+1==r['total_work_with_native_check']<=256
        assert r['chart_attempts']<=1 and r['world_steps']==0 and not r['new_runtime_or_wheel']
        assert r['no_chart_prefix_scan'] and r['no_hidden_full_fallback']
        if r['generic_chart_eligible']:assert r['original_pgs_sweeps']<=64
        if r['qualified']:
            assert r['actual_native_passed'] and r['actual_native_attempted']
            assert r['final_original_map_norm']<=1e-6
            assert r['original_cone_excess']<=r['cone_roundoff_bound']
            assert r['affine_free_velocity_drift']<=r['affine_roundoff_bound']
            assert r['native_evidence']['original_native_first_sweep']<=1e-6
        cases[name]=dict(qualified=r['qualified'],pgs=r['original_pgs_sweeps'],chart_calls=r['chart_calls'],
            chart_attempts=r['chart_attempts'],work=r['total_work_with_native_check'],
            original_map=r['final_original_map_norm'],native_evidence=r['native_evidence'],
            source_report_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    passed=sum(r['qualified'] for r in cases.values())
    result=dict(frozen_plan='PGS_CHART_HYBRID_PLAN.md@f26a8cd',implementation='1fa9977',
        cases=cases,qualified=passed,total_cases=len(NAMES),
        aggregate_status='PASS_NUMERIC_ONLY' if passed==len(NAMES) else 'RED',
        world_integration_allowed=False,runtime_adoption_or_new_wheel=False,
        no_failed_case_removed=True,no_allocation_or_prefix_retuning=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
