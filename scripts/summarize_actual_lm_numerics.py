"""Aggregate published CPU diagnosis only; performs no new operator/FK probes."""
import argparse
from collections import Counter
from pathlib import Path
from so101.actual_lm_appearance_audit import load,digest
from so101.cloud_checkpoint import atomic_json


def summarize(numeric,operators):
    receipt=load(numeric/'Mac_ordinal0_receipt.json')
    first=load(numeric/'first_intermediate_comparison.json')
    population=load(numeric/'all13_derived_field_comparison.json')
    probes=load(operators/'operator_probes.json')
    assert probes['operator_calls']==2 and probes['status']=='completed_diagnostic_not_proof'
    for p in probes['probes']:
        assert p['fenv_fresh_flags']==0 and p['fenv_restore_returncode']==0
        assert p['fenv_before_flags']==p['fenv_restored_flags']
        assert p['rounding_before']==p['rounding_restored']
    counts=Counter();maximum_absolute={};maximum_ULP={}
    for state in population['states']:
        for d in state['differences']:
            name=d['path'];counts[name]+=1
            maximum_absolute[name]=max(maximum_absolute.get(name,0.),d.get('absolute_delta',0.))
            maximum_ULP[name]=max(maximum_ULP.get(name,0),d.get('float64_ULP_distance') or 0)
    bad=[r for r in first['ordered_array_comparisons'] if not r['raw_dtype_shape_bytes_exact']]
    big=probes['probes'][1];constants=probes['fenv_flag_constants']
    return dict(schema='actual-lm-candidate002-CPU-numerical-diagnosis-v1',
        input_or_FK_difference_at_ordinal0=first['input_or_FK_difference'],
        first_differing_intermediate=first['first_differing_intermediate'],
        downstream_differing_array_counts=dict(Counter(r['stage'] for r in bad)),
        source_warnings=dict(Counter(w['message'] for w in receipt['numpy_warnings'])),
        all13=dict(states=13,exact_states=population['exact_states'],
            all_captured_visible_derived_values_finite=population['all_finite'],
            field_differences=[dict(path=k,states_different=counts[k],states_exact=13-counts[k],
                maximum_absolute_delta=maximum_absolute[k],maximum_float64_ULPs=maximum_ULP[k]) for k in sorted(counts)],
            caution='Near-zero residual ULP counts are scale-sensitive. Ordinal10 camera/FK-output differences prohibit generalizing ordinal0 operator-only cause.'),
        exactly_two_operator_calls=True,
        merely_inherited_main_thread_flag_hypothesis_falsified=bool(big['error']) and big['fenv_fresh_flags']==0,
        matrix_invalid_status_set=bool(big['fenv_after_operator_flags']&constants['invalid']),
        matrix_divzero_status_set=bool(big['fenv_after_operator_flags']&constants['divzero']),
        matrix_overflow_status_set=bool(big['fenv_after_operator_flags']&constants['overflow']),
        operator_results=[{k:p[k] for k in ('name','error','fenv_before_flags','fenv_fresh_flags','fenv_after_operator_flags',
            'fenv_restored_flags','all_logical_inputs_finite','all_result_values_finite')} for p in probes['probes']],
        root_boundary='Ordinal0 first difference is reduction on raw-identical operands/FK; backend internal warning cause remains unknown. No harmlessness inference from finite visible outputs.',
        artifact_sha256={str(p):digest(p) for p in (numeric/'Mac_ordinal0_receipt.json',numeric/'first_intermediate_comparison.json',
            numeric/'all13_derived_field_comparison.json',operators/'operator_probes.json')},
        proof_continuation=False,tolerance_changed=False,source_operator_changed=False,
        Metal_renders=0,optimizer_updates=0,native_steps=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--numerics',type=Path,required=True);p.add_argument('--operators',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=summarize(args.numerics,args.operators)
    if args.output.exists():raise FileExistsError('Refuse to overwrite diagnosis')
    atomic_json(args.output,result)
    print('Ordinal0 prior-input/FK difference:',result['input_or_FK_difference_at_ordinal0'])
    print('Fresh main-thread flags failed to remove warning:',result['merely_inherited_main_thread_flag_hypothesis_falsified'])
    print('Proof continuation:',result['proof_continuation'])
