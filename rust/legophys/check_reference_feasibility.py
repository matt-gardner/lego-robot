"""Validate already-completed reference searches; never restart an oracle."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from unittest.mock import patch

import mujoco as mj
import numpy as np
import scipy
import legophys._native as native
from legophys.mjcf_scene import load

from check_frozen_grasp import decode


def check(results, trace_path, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(results.read_text())
    assert report['methods_limit'] == 2 and report['ordinary_valid_cache_exact_noop_control']
    assert report['fixed_native_tolerance'] == 1e-6 and not report['native_integration']
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    summaries, witness_files = [], []
    totals = dict(slsqp_iterations=0, objective_calls=0, constraint_calls=0,
                  objective_jacobians=0, constraint_jacobians=0,
                  trf_residual_calls=0, trf_jacobian_calls=0,
                  recorded_native_validation_calls=0, recorded_native_validation_iterations=0)
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        template, _, _, _ = load(collection/'families'/Path(trace['entry']['root']).name/'model.xml',
            collection.parents[1]/'assets/robot-model/assets', trace['rows'][0]['pre_qpos'])
        saved = template.save()
        for case in report['records']:
            path = Path(case['input'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == case['input_sha256']
            witnesses = []
            for i, record in enumerate(case['method_a']['records']):
                totals['slsqp_iterations'] += record.get('iterations', 0)
                calls = record['calls']
                totals['objective_calls'] += calls['objective']
                totals['constraint_calls'] += calls['constraints']
                totals['objective_jacobians'] += calls['objective_jacobian']
                totals['constraint_jacobians'] += calls['constraint_jacobian']
                verification = record.get('verification')
                if verification:
                    totals['recorded_native_validation_calls'] += 1
                    totals['recorded_native_validation_iterations'] += verification['native_validation_iterations']
                if not verification or not verification['admissible_solution_witness']:
                    continue
                assert verification['original_native_first_sweep'] <= 1e-6
                assert verification['raw_row_projection_max'] <= 1e-6
                assert all(c['feasible_to_roundoff'] for c in verification['cones'])
                assert np.all(np.array(verification['component_momentum_errors']) <= verification['momentum_roundoff_bounds'])
                actual = json.loads(template.replay_frozen_local_constraints(json.dumps(verification['candidate_packet'])))
                assert decode(actual['iterations'])[0] == verification['original_native_first_sweep']
                assert template.save() == saved
                witness = output.parent/(path.stem+'-reference-witness.json')
                witness.write_text(json.dumps(verification['candidate_packet'], indent=2)+'\n')
                witness_files.append(dict(path=str(witness), sha256=hashlib.sha256(witness.read_bytes()).hexdigest()))
                witnesses.append(dict(regime=i, loaded_rows=record['loaded_rows'],
                    native_first=verification['original_native_first_sweep'],
                    row_projection=verification['raw_row_projection_max'],
                    independently_replayed_without_search=True))
            b = case.get('method_b')
            if b:
                totals['trf_residual_calls'] += b['calls']['residual']
                totals['trf_jacobian_calls'] += b['calls']['jacobian']
                totals['recorded_native_validation_calls'] += 1
                totals['recorded_native_validation_iterations'] += b['verification']['native_validation_iterations']
                assert not b['witness']
                assert b['verification']['original_native_first_sweep'] > 1e-6
                assert not b['verification']['native_later_output_used_as_solution']
            summaries.append(dict(fixture=path.name, method_a_modes=len(case['method_a']['records']),
                method_a_wall_s=case['method_a']['wall_s'], witnesses=witnesses,
                method_b=({k:b[k] for k in ('stop', 'optimizer', 'calls', 'wall_s')} if b else 'not run: methodA supplied witness'),
                conclusion='admissible ordinary control witness' if witnesses else 'inconclusive bounded search; NO infeasibility/nonexistence certificate'))
    assert len(summaries) == 3 and len(witness_files) == 1
    assert summaries[0]['witnesses'] and not summaries[1]['witnesses'] and not summaries[2]['witnesses']
    result = dict(kind='post-search reference validation, no additional oracle/search',
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        original_native_first_sweep_limit=1e-6,
        ordinary_valid_cache_exact_noop=True, quality_or_coefficients_changed=False,
        work=totals, post_search_native_replay_calls=len(witness_files),
        witness_files=witness_files, cases=summaries,
        transition_feasibility='UNRESOLVED: methods A/B failed to provide admissible1266/67 witness',
        no_nonexistence_claim=True, no_native_integration=True, no_full_grasp_fix=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.results, args.trace, args.output)
