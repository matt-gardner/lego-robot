"""Check observer parity and explain the preserved step-1266 warm-start burst."""
import argparse
import json
from pathlib import Path

import numpy as np

from diagnose_paired_grasp import rotation


def analyze(baseline, diagnostic, log, output):
    before = json.loads(baseline.read_text())
    after = json.loads(diagnostic.read_text())
    assert before['target'] == after['target'] == 52
    assert before['inputs'] == after['inputs']
    assert before['start_state_digest'] == after['start_state_digest']
    assert before['per_tick_digests'] == after['per_tick_digests']
    assert len(after['per_tick_digests']) == 5000
    assert not before['passed'] and not after['passed']
    with np.load(baseline.with_suffix('.npz')) as a, np.load(diagnostic.with_suffix('.npz')) as b:
        assert a.files == b.files
        for key in a.files:
            assert np.array_equal(a[key], b[key]), key
    stages = [json.loads(line[len('grasp-stage '):]) for line in log.read_text().splitlines()
              if line.startswith('grasp-stage ')]
    phase = {(s['step'], s['stage']): s for s in stages}
    events = {e['pick_step']: e for e in after['events']}
    assert all(tick in events for tick in range(1200, 1301))
    assert len(stages) == 707  # Seven observers in each of 101 unchanged steps.
    raw_goals = [e['command']['goal_rad'][5] for e in after['events'] if e['pick_step'] >= 950]
    assert min(raw_goals) == max(raw_goals)
    # The body only receives gravity and arm-cache warm impulses before the
    # prepared observer. Pile warm impulses are applied in the later solve.
    mass = .00267006731413
    retained = [r for r in events[1265]['cached_arm_geometry'] if r['link_id'] == 5]
    retained_impulse = sum((np.array(r['solver_impulse_world_ns']) for r in retained), np.zeros(3))
    initial_v = np.array(phase[1266, 'pre_gravity']['velocity_m_s'])
    observed_v = np.array(phase[1266, 'prepared_motor_and_warm_start']['velocity_m_s'])
    predicted_v = initial_v + np.array([0, 0, -9.81])*.002 + retained_impulse/mass
    error = float(np.linalg.norm(observed_v-predicted_v))
    assert error < 1e-10, error
    witness_errors = []
    for event in after['events']:
        p = np.array(event['pre_body_pose'])
        for row in event['cached_arm_geometry']:
            link = np.array(event['pre_arm_poses'][row['link_id']])
            a = link[:3] + rotation(link[3:]) @ row['point_link_m']
            b = p[:3] + rotation(p[3:]) @ row['point_body_m']
            witness_errors.append(abs(float(np.dot(b-a, row['normal_world']))-row['signed_gap_m']))
    result = dict(kind='unchanged-quality paired-grasp observer validation and diagnosis',
                  baseline_native_sha256=before['native_sha256'], diagnostic_native_sha256=after['native_sha256'],
                  target=52, native_ticks_exact=5000, public_state_digest=after['per_tick_public_state_digest'],
                  observed_array_fields_exact=list(np.load(diagnostic.with_suffix('.npz')).files),
                  unchanged_gate=after['gate'], lift_m=after['terminal_lift_m'], slip_m=after['maximum_slip_m'],
                  independently_reconstructed_slip_m=after['independently_measured_slip_m'],
                  raw_gripper_goal_rad_after_hold=min(raw_goals),
                  step1266_retained_moving_jaw_impulse_ns=retained_impulse.tolist(),
                  step1266_prepared_velocity_prediction_m_s=predicted_v.tolist(),
                  step1266_prepared_velocity_observed_m_s=observed_v.tolist(),
                  warm_start_velocity_prediction_error_m_s=error,
                  max_witness_signed_gap_reconstruction_error_m=max(witness_errors),
                  transition_events=[events[tick] for tick in (1265, 1266, 1267)],
                  stage_trace=stages,
                  conclusion='Fixed-jaw contact becomes speculative and its warm impulse is zeroed while opposite cached impulses remain. Their sum exactly explains the large pre-solve momentum kick. Existing solves do not converge at this transition; the burst precedes geometric projection.',
                  limits='Causal momentum accounting and observer noninterference, NOT a source-fix result; no cache clearing, solver-budget or material-setting experiment in this packet')
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('transition_events', 'stage_trace')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--diagnostic', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyze(args.baseline, args.diagnostic, args.log, args.output)
