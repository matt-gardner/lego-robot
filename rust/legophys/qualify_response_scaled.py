"""Run the frozen13-case response-scaled OFFLINE cohort, retaining every failure.

This never permits World integration and cannot mark native checks successful.
All admitted source packets are fixed by RESPONSE_SCALED_SOLVE_PLAN.md.
"""
import argparse
import hashlib
import json
from pathlib import Path
import traceback
from response_scaled_solve import solve

NAMES=('original','permuted_all_rows','rotated_world','symmetric_noop',
       'baseline-1280-pre_local','normal_block-1280-pre_local',
       'analytic_normal_loaded','analytic_separating_cached','analytic_coulomb_slide',
       'analytic_angular_stick','analytic_angular_roll_twist','analytic_speculative_normal',
       'analytic_offcentre_stick')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    cases={};links={}
    for name in NAMES:
        source=a.sources/(name+'-source.json');target=a.output/(name+'-report.json')
        links[name]=dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        try:
            report=solve(json.loads(source.read_text()),target,str(source))
            cases[name]=dict(qualified_before_actual_native_check=report['qualified_before_actual_native_check'],
                original_map_norm=report['final_raw_per_row_native_norm_max'],
                cone_excess=report['original_cone_excess'],work=report['total_work_with_native_check_reserved'],
                work_counts=report['work_counts'],status=report['status'],
                actual_native_first_sweep_checked=False)
        except Exception as error:
            failure=dict(case=name,status='ERROR_REJECTED',exception=repr(error),traceback=traceback.format_exc(),
                         qualified_before_actual_native_check=False,no_world_or_extra_work_fallback=True)
            target.write_text(json.dumps(failure,indent=2)+'\n')
            cases[name]=failure
    qualified=sum(bool(case['qualified_before_actual_native_check']) for case in cases.values())
    result=dict(frozen_plan='RESPONSE_SCALED_SOLVE_PLAN.md@0323182',cases=cases,inputs=links,
        total_cases=len(NAMES),pre_native_qualified=qualified,
        aggregate_status='PENDING_NATIVE' if qualified==len(NAMES) else 'RED',
        world_integration_allowed=False,native_adoption_or_new_wheel=False,
        actual_native_first_sweep_checks_pending=True,no_failed_case_removed=True)
    (a.output/'qualification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('FROZEN_COHORT_SUMMARY',json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
