"""Independent frozen-operator arm accounting; NOT physical momentum validation.

Reconstruct final contact generalized impulses from world geometry. Subtract ALL
recorded joint-velocity corrections (including pair-represented late repairs)
before comparing against the prepare-time native M(q). This tests final-once
contact signs, couples and actuation units; it neither derives stabilization
forces nor invents static reactions. Full-arm completeness stays false.
"""
import numpy as np

from diagnose_paired_grasp import rotation


def contact_generalized_impulse(pre_frames, pairs):
    """Sum Jv.T*linear_impulse + Jw.T*pure_couple for real arm endpoints.

Each canonical arm joint rotates about its link-frame world z-axis; links are
serial and only upstream joints0..link_id affect an endpoint. All positions are
metres, linear impulse Ns, couple Nm*s, output generalized impulse Nm*s.
Only solver_final rows use this prepare-time Jacobian. Late postgeometry rows
are deliberately excluded because their q/M/J changed during the native tick.
"""
    frames = np.asarray(pre_frames, dtype=float)
    assert frames.shape == (6, 7) and np.isfinite(frames).all()
    axes = np.array([rotation(frame[3:])[:, 2] for frame in frames])
    linear, couples = np.zeros(6), np.zeros(6)
    rows = arm_endpoints = 0
    for pair in pairs:
        if pair['phase'] != 'solver_final':
            continue
        point = np.asarray(pair['application_point_world_m'])
        impulse = np.asarray(pair['impulse_on_b_world_ns'])
        couple = np.asarray(pair['pure_couple_on_b_world_nms'])
        included = False
        for key, sign in (('a', -1.), ('b', 1.)):
            endpoint = pair[key]
            if endpoint['kind'] != 'arm':
                continue
            assert endpoint['body_id'] is None
            link = endpoint['link_id']
            assert isinstance(link, int) and 0 <= link < 6
            arm_endpoints += 1
            included = True
            for joint in range(link+1):
                lever = point-frames[joint, :3]
                # Virtual work in world SI coordinates, not native row.response.
                linear[joint] += sign*np.dot(np.cross(axes[joint], lever), impulse)
                couples[joint] += sign*np.dot(axes[joint], couple)
        rows += int(included)
    total = linear+couples
    return total, dict(final_rows=rows, arm_endpoints=arm_endpoints,
                       linear_generalized_impulse_nms=linear.tolist(),
                       couple_generalized_impulse_nms=couples.tolist())


def frozen_arm_balance(pre_frames, pre_dq, post_dq, interval):
    assert interval['arm_present'] and len(interval['actuation']) == 1
    assert interval['arm_final_pass_observed']
    assert interval['arm_rows_registered'] == interval['arm_rows_final_recorded']
    assert interval['arm_metadata_misses'] == interval['dropped_records'] == 0
    assert not interval['full_arm_momentum_complete']
    assert not interval['static_reaction_impulses_complete']
    assert not interval['physical_angular_conservation_validated']
    actuation = interval['actuation'][0]
    np.testing.assert_array_equal(pre_dq, actuation['dq_before_motor_rad_s'])
    mass = np.asarray(actuation['mass_matrix_row_major_kg_m2'])
    assert mass.shape == (6, 6) and np.isfinite(mass).all()
    contact, counts = contact_generalized_impulse(pre_frames, interval['pairs'])
    assert counts['final_rows'] == interval['arm_rows_final_recorded']
    # This is numerical delta-dq subtraction, NOT stabilization force inference.
    corrections = np.zeros(6)
    for change in interval['joint_changes']:
        assert change['not_a_direct_body_force']
        corrections += change['delta_velocity_rad_s']
    change = np.asarray(post_dq)-np.asarray(pre_dq)
    observed = mass@(change-corrections)
    drive = np.asarray(actuation['motor_generalized_impulse_nms'])-np.asarray(actuation['bias_generalized_impulse_nms'])
    residual = observed-drive-contact
    return dict(**counts, frozen_operator_residual_nms=residual.tolist(),
                frozen_operator_residual_norm_nms=float(np.linalg.norm(residual)),
                observed_without_recorded_corrections_nms=observed.tolist(),
                motor_minus_bias_generalized_impulse_nms=drive.tolist(),
                contact_generalized_impulse_nms=contact.tolist(),
                recorded_joint_correction_delta_velocity_rad_s=corrections.tolist(),
                joint_change_records=len(interval['joint_changes']),
                physical_momentum_or_static_reaction_inferred=False)
