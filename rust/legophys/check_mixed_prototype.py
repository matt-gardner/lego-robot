"""Bounded prototype checks. Failed transition fixtures remain failures."""
import argparse
import json
from pathlib import Path

from prototype_mixed_newton import solve


def check(log, result_path, output):
    final = None
    for line in log.read_text().splitlines():
        if line.startswith('frozen-local-end 1265 '):
            final = json.loads(line.split(' ', 2)[2])
    assert final is not None
    valid = solve(final)
    assert valid['dense_solves'] == 0
    assert valid['already_valid_cache_packet_preserved']
    assert valid['candidate_packet'] == final
    results = json.loads(result_path.read_text())
    assert len(results) == 3
    assert all(r['nonlinear_ceiling'] == 256 and r['original_tolerance'] == 1e-6 for r in results)
    assert all(not r['cone_law_changed'] for r in results)
    assert all(r['scalar_sweeps_added'] == 0 for r in results)
    assert all(r['directional_derivative_relative_error'] < 1e-6 for r in results)
    # This assertion protects honest reporting of the present failed prototype,
    # not a physics acceptance criterion or an invitation to tune parameters.
    assert results[0]['native_original_first_sweep_residual'] < 1e-6
    assert results[1]['native_original_first_sweep_residual'] > 1e-6
    assert results[2]['native_original_first_sweep_residual'] > 1e-6
    result = dict(valid_original_1265_end_cache_preserved_exactly=True,
        no_dense_update_when_original_fixed_point_is_valid=True,
        analytic_projection_derivative_checked=True,
        derivative_errors=[r['directional_derivative_relative_error'] for r in results],
        derivative_check_bound='1e-6 relative numerical directional-difference check only; NOT a changed physics tolerance',
        original_native_first_sweep_residuals=[r['native_original_first_sweep_residual'] for r in results],
        transition_fixtures_resolved=False, full_grasp_fix=False,
        recommendation='Keep standalone: transition1266/1267 fail original update tolerance and cone checks. Native validation output is not fed back as a solution.')
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.log, args.results, args.output)
