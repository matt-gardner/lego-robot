"""Copy frozen33source packets or reconcile ONE new finite torsion-mode cohort.

No numerical force solve, model probe, trial candidate or native sweep here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct

NAMES=('original','permuted_all_rows','rotated_world','symmetric_noop',
       'baseline-1280-pre_local','normal_block-1280-pre_local',
       'analytic_normal_loaded','analytic_separating_cached','analytic_coulomb_slide',
       'analytic_angular_stick','analytic_angular_roll_twist','analytic_speculative_normal',
       'analytic_offcentre_stick')


def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def decode(values):return [struct.unpack('>d',bytes.fromhex(v[4:]))[0] for v in values]
def distance(a,b):return max(abs(x-y) for x,y in zip(a,b))


def prepare(a):
    a.output.mkdir(parents=True,exist_ok=False)
    cases=[]
    for name in NAMES:
        source=a.original/(name+'-source.json');target=a.output/source.name
        shutil.copy2(source,target);assert digest(source)==digest(target)
        cases.append(dict(name=name,kind='positive',source=str(source),sha256=digest(source)))
    for old in read(a.broader/'population.json')['cases']:
        name=old['name'];source=a.broader/(name+'-source.json');target=a.output/source.name
        assert not target.exists();shutil.copy2(source,target);assert digest(source)==digest(target)
        case=dict(name=name,kind='boundary' if old['kind']=='boundary' else 'positive',
                  source=str(source),sha256=digest(source))
        if case['kind']=='boundary':case.update(expected_structural=old['expected_structural'],expected_mode_calls=old['expected_mode_calls'])
        else:shutil.copy2(a.broader/(name+'-verification-only.json'),a.output/(name+'-verification-only.json'))
        cases.append(case)
    assert len(cases)==33 and sum(c['kind']=='positive' for c in cases)==21
    population=dict(frozen_plan='GEOMETRY_TORSION_ACTIVE_PLAN.md@8f9bbda',cases=cases,
        no_regenerated_packet_values=True,numerical_force_candidates=0,native_sweeps=0)
    with (a.output/'population.json').open('x') as out:out.write(json.dumps(population,indent=2)+'\n')
    print('COPIED_FROZEN33_SOURCES',json.dumps({k:v for k,v in population.items() if k!='cases'}),flush=True)


def reconcile(a):
    cases={};errors=[];states={}
    population=read(a.sources/'population.json');assert len(population['cases'])==33
    for c in population['cases']:
        name=c['name'];path=a.reports/(name+'-report.json')
        try:
            assert digest(a.sources/(name+'-source.json'))==c['sha256']
            r=read(path);assert r['world_steps']==0
            traces=r['mode_traces'];assert sum(t['calls'] for t in traces)==r['mode_calls']
            if c['kind']=='positive':
                assert r['torsion_active_modes_included'] and r['qualified'] and r['actual_native_passed']
                assert r['final_original_map_norm']<=1e-6
                assert r['original_cone_excess']<=r['cone_roundoff_bound']
                assert r['affine_free_velocity_drift']<=r['affine_roundoff_bound']
                assert r['native_evidence']['original_native_first_sweep']<=1e-6
                internal=2+r['mode_calls']+r['original_pgs_sweeps']+r['original_update_stop_checks']
                assert r['internal_work_including_initial_final_checks']==internal
                assert r['total_work_with_native_check']==internal+1<=256
                if r['geometry_applicable']:
                    assert r['mode_calls']==62 and r['total_work_with_native_check']==65
                    assert len(traces)==2 and r['original_pgs_sweeps']==0
                    for t in traces:
                        assert t['all_ten_finite_modes_considered'] and len(t['candidates'])==10
                        assert sum(t['work_counts'].values())==t['calls']==31
                        assert t['rigid_identity_error']<=t['rigid_identity_bound']
                        modes=t['candidates'];stick=[v for v in modes if v['family']=='torsion_stick']
                        active=[v for v in modes if v['family']=='torsion_active']
                        assert len(stick)==2 and sorted(v['roll_sign'] for v in stick)==[-1.,1.]
                        assert len(active)==8 and len({(v['roll_sign'],v['twist_sign'],v['slide_sign']) for v in active})==8
                        assert all(v['dimension']==5 for v in active) and all(v['dimension']==6 for v in stick)
                state=decode(read(a.reports/(name+'-report-witness.json'))['generalized_velocity']);states[name]=state
                cases[name]=dict(expectation_passed=True,work=r['total_work_with_native_check'],
                    mode_calls=r['mode_calls'],native_evidence=r['native_evidence'],
                    admitted_stick_modes=sum(v['accepted'] for t in traces for v in t['candidates'] if v['family']=='torsion_stick'),
                    admitted_active_modes=sum(v['accepted'] for t in traces for v in t['candidates'] if v['family']=='torsion_active'))
                if 'torsion_saturated' in name:
                    assert cases[name]['admitted_active_modes']>0 and cases[name]['admitted_stick_modes']==0
                expected=a.sources/(name+'-verification-only.json')
                if expected.exists():cases[name]['candidate_vs_manufactured_velocity_error_report_only']=distance(state,decode(read(expected)['generalized_velocity']))
                if name=='symmetric_noop':assert r['original_no_op'] and r['mode_calls']==r['original_pgs_sweeps']==0
            else:
                assert r['structural_eligible']==c['expected_structural'] and not r['geometry_applicable']
                assert r['mode_calls']==c['expected_mode_calls']
                assert not r['candidate_returned'] and not r['actual_native_attempted']
                assert not r['state_or_impulse_applied'] and r['original_pgs_sweeps']==0
                assert all(t['calls']==1 and not t['geometry_applicable'] and 'candidates' not in t for t in traces)
                cases[name]=dict(expectation_passed=True,work=r['mode_calls'],candidate_returned=False)
            cases[name]['report_sha256']=digest(path)
        except Exception as error:
            errors.append(dict(case=name,error=repr(error)));cases[name]=dict(expectation_passed=False,error=repr(error))
    covariance={}
    try:
        base=states['original'];rotated=[base[i] for i in (2,0,1,5,3,4)]+base[6:]
        synthetic=states['positive_speed'];synthetic_rot=[synthetic[i] for i in (2,0,1,5,3,4)]+synthetic[6:]
        covariance=dict(original_row_permutation_error=distance(base,states['permuted_all_rows']),
            original_proper_rotation_error=distance(rotated,states['rotated_world']),
            synthetic_rotation_permutation_error=distance(synthetic_rot,states['properrotation_permutation']),
            synthetic_stale_cache_invariance_error=distance(synthetic,states['stale_cache']))
        assert max(covariance.values())<1e-8
    except Exception as error:errors.append(dict(control='covariance/free-problem-invariance',error=repr(error)))
    passed=sum(v['expectation_passed'] for v in cases.values())
    result=dict(frozen_plan='GEOMETRY_TORSION_ACTIVE_PLAN.md@8f9bbda',implementation=a.implementation,
        cases=cases,covariance=covariance,receipt_errors=errors,expectations_passed=passed,total_cases=33,
        aggregate_status='PASS_NUMERIC_ONLY' if passed==33 and not errors else 'RED',
        no_packet_regeneration=True,no_failed_case_removed=True,no_solver_execution_in_this_reporter=True,
        world_integration_allowed=False,runtime_adoption_or_new_wheel=False)
    with a.output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--original',type=Path,required=True)
    q.add_argument('--broader',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('reconcile');q.add_argument('--sources',type=Path,required=True)
    q.add_argument('--reports',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    q.add_argument('--implementation',required=True)
    a=p.parse_args();prepare(a) if a.action=='prepare' else reconcile(a)


if __name__=='__main__':main()
