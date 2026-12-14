"""Read-only qualification of frozen original52 five-path/test-only integration.

This never launches a World/solver, patches an outcome or overwrites a receipt.
"""
import argparse
import hashlib
import json
from pathlib import Path

NAMES=('original','permuted_all_rows','rotated_world','symmetric_noop',
       'baseline-1280-pre_local','normal_block-1280-pre_local',
       'analytic_normal_loaded','analytic_separating_cached','analytic_coulomb_slide',
       'analytic_angular_stick','analytic_angular_roll_twist','analytic_speculative_normal','analytic_offcentre_stick')
PATHS=('cold06_control','cold06_candidate','reached05_control','reached06_control','reached06_candidate')


def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def emit(path,value):
    with path.open('x') as out:out.write(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k not in ('cases','paths')},indent=2))


def numeric(a):
    cases={};errors=[]
    for name in NAMES:
        files={}
        try:
            for suffix in ('-report.json','-report-witness.json'):
                current=a.current/(name+suffix);original=a.reference/(name+suffix)
                equal=current.read_bytes()==original.read_bytes();assert equal,(name,suffix)
                files[suffix]=dict(byte_identical=True,current_sha256=digest(current),reference_sha256=digest(original))
            r=read(a.current/(name+'-report.json'));assert r['qualified'] and r['actual_native_passed']
            cases[name]=dict(passed=True,files=files)
        except Exception as error:errors.append(dict(case=name,error=repr(error)));cases[name]=dict(passed=False,error=repr(error))
    value=dict(schema='original52-finite-off-original13-byte-regression-v1',cases=cases,passed=not errors,
        reports_and_witnesses_compared=26,errors=errors,world_integration_executed_by_reporter=False)
    emit(a.output,value)
    if errors:raise SystemExit('RED: parent-qualified original13 regression changed')


def physical(a):
    errors=[];paths={};native_max=0.;charged_max=0
    numeric_result=read(a.numeric);assert numeric_result['passed']
    q=read(a.folder/'qualification.json');assert len(q['paths'])==5
    prefix=read(a.folder/'same-native-prefix.json')
    prefix_passed=prefix['all_three_clones_byte_exact'] and prefix['all_state_finite'] and prefix['prefix_ticks']==1280
    if not prefix_passed:errors.append(dict(stage='same_native_prefix',error='frozen clone byte/finiteness gate failed; suffixes blocked, no replacement'))
    for name in PATHS:
        try:
            r=read(a.folder/(name+'-outcome.json'));assert r['label']==name
            if not r['completed']:
                paths[name]=dict(completed=False,status='BLOCKED_OR_PANICKED',reason=r.get('blocked_or_panicked'),
                    physical_status='NOT_EXECUTED',candidate_qualified=False,
                    outcome_sha256=digest(a.folder/(name+'-outcome.json')))
                errors.append(dict(path=name,error=r.get('blocked_or_panicked','path incomplete')));continue
            assert r['all_state_finite']
            assert r['ticks_completed']==r['ticks_expected']==(5000 if name.startswith('cold') else 3720)
            trace=read(a.folder/(name+'-ticks.json'))['trace'];assert len(trace)==r['ticks_expected']
            assert all(t['all_state_finite'] for t in trace)
            data=read(a.folder/(name+'-local-stages.json'));events=data['events'];s=data['summary']
            on=name.endswith('candidate');assert r['finite_stage_enabled']==on
            assert s['local_stages']==len(events)
            assert trace[-1]['finite_local_stage_count_after_tick']==len(events)
            if not on:
                assert not events and s['factory_attempts']==s['admitted']==0
                assert r['control_comparison_passed']
                assert r['old_active_chart_stats']['charged_calls']==0
            else:
                assert s['enabled']
                for e in events:
                    charged=e['initial_map_checks']+e['mode_calls']+e['final_map_affine_checks']+e['original_native_checks']
                    assert charged==e['charged_before_fallback']
                    assert charged+e['fallback_original_sweeps']==e['total_local_work']<=256
                    assert e['local_ceiling']==256 and e['global_ceiling']==24
                    assert e['factory_attempts']<=1 and e['mode_calls']<=14
                    assert e['original_native_checks']<=1 and e['all_restorations_bit_exact']
                    charged_max=max(charged_max,e['total_local_work'])
                    if e['applicable_rejection'] or e['postcheck_rejection']:assert e['fallback_original_sweeps']==0
                    if e['admitted']:
                        assert e['original_native_checks']==1 and e['verification_restore']
                        assert e['original_native_update_norm']<=1e-6
                        native_max=max(native_max,e['original_native_update_norm'])
                        assert e['final_original_map_norm']<=1e-6
                        assert e['original_cone_excess']<=e['cone_roundoff_bound'] and e['per_row_original_cones_passed']
                        assert e['affine_free_velocity_drift']<=e['affine_roundoff_bound']
                        assert e['candidate_velocity_prediction_error']<=e['prediction_roundoff_bound']
                    if e['postcheck_rejection']:assert e['pretrial_rollback']
                assert s['factory_attempts']==sum(e['factory_attempts'] for e in events)
                assert s['applicable_rejections']==sum(e['applicable_rejection'] for e in events)
                assert s['postcheck_rejections']==sum(e['postcheck_rejection'] for e in events)
            gates=r['lift_m']>=.060 and r['observed_peak_slip_m']<.0001 and r['observed_peak_arm_depth_m']<.00005
            assert r['physical_gates_passed']==gates
            paths[name]=dict(completed=True,physical_status='PASS' if gates else 'RED',
                candidate_qualified=r['candidate_qualified'],control_comparison_passed=r['control_comparison_passed'],
                lift_m=r['lift_m'],slip_m=r['slip_m'],arm_peak_depth_m=r['arm_peak_depth_m'],
                finite_stage_summary=s,finite_factory_actually_exercised=s['factory_attempts']>0,
                finite_native_acceptance_actually_exercised=s['admitted']>0,
                outcome_sha256=digest(a.folder/(name+'-outcome.json')))
        except Exception as error:
            errors.append(dict(path=name,error=repr(error)));paths[name]=dict(qualification_receipt_error=repr(error))
    qualified=not errors and q['qualified'] and all(paths[n].get('candidate_qualified') for n in ('cold06_candidate','reached06_candidate'))
    value=dict(schema='original52-finite-world-independent-reconciliation-v1',implementation=a.implementation,
        paths=paths,numeric_original13_byte_regression_passed=True,
        prefix_same_native_clones_byte_exact=prefix['all_three_clones_byte_exact'],
        finite_factory_coverage=sum(v.get('finite_stage_summary',{}).get('factory_attempts',0) for v in paths.values()),
        native_finite_acceptance_coverage=sum(v.get('finite_stage_summary',{}).get('admitted',0) for v in paths.values()),
        receipt_errors=errors,all_five_paths_retained=len(paths)==5,
        admitted_actual_original_native_max_norm=native_max,maximum_total_local_work=charged_max,
        qualified=qualified,aggregate_status='PASS_TEST_ONLY' if qualified else 'RED',
        previous_control_physical_failures_preserved=True,world_calls_in_reporter=0,
        runtime_adopted=False,new_wheel=False,force_calibrated=False)
    emit(a.output,value)
    if errors:raise SystemExit('RED: retained qualification/report/control/work error')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('numeric');q.add_argument('--current',type=Path,required=True);q.add_argument('--reference',type=Path,required=True)
    q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('physical');q.add_argument('--folder',type=Path,required=True);q.add_argument('--numeric',type=Path,required=True)
    q.add_argument('--implementation',required=True);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args();numeric(a) if a.action=='numeric' else physical(a)


if __name__=='__main__':main()
