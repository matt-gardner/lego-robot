"""Original step1266: pre-warm numeric inputs through the actual 24/24/256 solves."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import legophys._native as native
from legophys.mjcf_scene import load

from check_frozen_grasp import decode, matrix, pin_pretransition_snapshot


def check(log, trace_path, same_build_report, output):
    captured = {}
    curves = {(24, 'true'): [], (24, 'false'): [], (256, 'false'): []}
    tags = ('frozen-prewarm-input', 'frozen-prepared', 'frozen-global-end', 'frozen-local-end')
    for line in log.read_text().splitlines():
        if line.startswith(tuple(t+' 1266 ' for t in tags)):
            tag, step, value = line.split(' ', 2)
            captured[tag] = json.loads(value)
        elif line.startswith('solver-iteration 1266 '):
            _, _, limit, warm, iteration, residual = line.split()
            curves[int(limit), warm].append(float(residual))
    assert set(captured) == set(tags)
    trace = json.loads(trace_path.read_text())
    collection = trace_path.parents[2]
    path = collection/'families'/Path(trace['entry']['root']).name/'model.xml'
    assets = collection.parents[1]/'assets/robot-model/assets'
    with patch.object(mj, 'mj_step', side_effect=AssertionError('MuJoCo dynamics forbidden')):
        world, _, _, _ = load(path, assets, trace['rows'][0]['pre_qpos'])
        saved = world.save()
        replay = json.loads(world.replay_frozen_prewarm(json.dumps(captured[tags[0]]), json.dumps(captured[tags[1]])))
        for name, tag in zip(('prepared', 'global_end', 'local_end'), tags[1:], strict=True):
            assert replay[name] == captured[tag], name
        assert decode(replay['curves']) == list(curves.values())
        assert world.save() == saved
        # Numerical initial-guess counterfactual only: keep EXACT retained rows,
        # free velocities/commands/masses and solve schedule. This is not a cache
        # policy, a new geometry/admission replay or a production cache-disable.
        cold_packet = copy.deepcopy(captured[tags[1]])
        for row in cold_packet['state']['rows']:
            row['impulse'] = ['f64:0000000000000000']*3
            row['torque'] = ['f64:0000000000000000']*3
        cold = json.loads(world.replay_frozen_prewarm(json.dumps(captured[tags[0]]), json.dumps(cold_packet)))
        assert world.save() == saved
    inputs = decode(captured[tags[0]])
    mass = matrix(inputs['arm_mass'], 6, 6)
    inverse = matrix(inputs['arm_inverse_mass'], 6, 6)
    goal, q, bias, before, motor = (np.array(inputs[k]) for k in ('goal', 'q', 'bias_nm', 'dq_before_motor', 'motor_nm'))
    control = np.clip(goal+bias/inputs['kp'], *np.array(inputs['joint_limits']).T)
    expected_motor = np.clip(inputs['kp']*(control-q)-inputs['kv']*before,
                             -inputs['torque_limit_nm'], inputs['torque_limit_nm'])
    expected_dq = before+inverse@(motor-bias)*inputs['dt_s']
    motor_error = float(np.max(np.abs(expected_motor-motor)))
    dq_error = float(np.max(np.abs(expected_dq-inputs['dq_after_motor'])))
    assert motor_error < 1e-12 and dq_error < 1e-12
    result = dict(kind='complete original retained-row prewarm/solver replay',
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        exact_prepared_state=True, exact_global_end=True, exact_local_end=True,
        exact_all_actual_iteration_residuals=True, native_world_template_unchanged=True,
        schedule=[dict(phase=name, ceiling=limit, actual_iterations=len(curve), final_residual=curve[-1])
                  for name, ((limit, _), curve) in zip(('pile', 'arm', 'local'), curves.items(), strict=True)],
        motor_reconstruction_max_error_nm=motor_error, motor_dq_reconstruction_max_error_rad_s=dq_error,
        mass_inverse_max_identity_error=float(np.max(np.abs(mass@inverse-np.eye(6)))),
        inputs_include='same step/time/dt/q/poses, pre/post-motor dq, actual goal/bias/motor, mass/inverse, gains/limits, body masses/inertias/velocities, exact retained rows and pile contacts',
        quality_settings_changed=False, heuristic_variant=False,
        zero_guess_fixed_rows_counterfactual=dict(
            scope='same captured prewarm free state, exact retained constraints and24/24/256 schedule; numerical initial guess only, not a runtime cache-clear policy or a changed-geometry replay',
            curves=decode(cold['curves']),
            prepared_body52_velocity_m_s=(np.array(decode(cold['prepared']['state'])['bodies'][52]['velocity'])*.001).tolist(),
            local_body52_velocity_m_s=(np.array(decode(cold['local_end']['state'])['bodies'][52]['velocity'])*.001).tolist(),
            local_body52_spin_rad_s=decode(cold['local_end']['state'])['bodies'][52]['spin'],
            captured=cold),
        boundary='Captured prewarm inputs plus ORIGINAL retained row set. Candidate inclusion had used sequential warm-start velocities; altered-guess tests on these frozen rows are not a fresh geometry/admission replay. All solver phases end before integration/projection; same-native World next-tick proof covers the complete ordinary tick.',
        captured=captured)
    output.parent.mkdir(parents=True, exist_ok=True)
    result['same_native_original_pre1266_snapshot'] = pin_pretransition_snapshot(same_build_report, output)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    shown = {k:v for k,v in result.items() if k not in ('captured', 'zero_guess_fixed_rows_counterfactual')}
    shown['zero_guess_local_final_residual'] = decode(cold['curves'])[-1][-1]
    shown['zero_guess_local_velocity_m_s'] = result['zero_guess_fixed_rows_counterfactual']['local_body52_velocity_m_s']
    print(json.dumps(shown))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--same-build-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.log, args.trace, args.same_build_report, args.output)
