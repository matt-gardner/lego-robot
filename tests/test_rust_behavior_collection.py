"""Pure contract tests; no dynamics, rendering, old data or admission changes."""
from copy import deepcopy

import pytest

from so101.rust_behavior_collection import completion, consumer_starts, plane_clearance, table_plane


def rows(count=10):
    return [dict(pre=dict(time_s=i*.1), post=dict(time_s=(i+1)*.1),
        diagnostics=dict(all_native_ticks_checked=True, substep_max_overlap_m=0.,
            substep_max_static_overlap_m=0., tick_evidence=[dict(
                relative_position_m=[0., 0., 0.], jaw_loads_n=[1., 1.])])) for i in range(count)]


def measurements(count=10):
    return dict(positions_m=[[0., 0., 0.]]*(count+1), table_gap_m=[0.]*(count+1),
        speeds_m_s=[0.]*(count+1), final_visible_target_pixels=100,
        final_visible_box_xyxy=[310, 230, 330, 250], camera_translation_m=.01,
        initial_visible_target_pixels=100, initial_visible_box_xyxy=[500, 300, 520, 320])


VIEW_GOAL = dict(center_uv=[.5, .5], maximum_normalized_radius=.08, minimum_visible_pixels=100)


def test_exact_history_and_full50_no_bootstrap():
    assert consumer_starts(rows(53), [True]*53)['starts'] == []
    result = consumer_starts(rows(54), [True]*54)
    assert result['starts'] == [4]
    assert result['complete_target_shape'] == [50, 6]
    assert result['training_ready_starts'] == 0


def test_mask_includes_previous_command_for_oldest_history_state():
    mask = [False]+[True]*54
    assert consumer_starts(rows(55), mask)['starts'] == [5]
    assert consumer_starts(rows(100), [False]*100)['starts'] == []
    with pytest.raises(ValueError, match='mask length'):
        consumer_starts(rows(10), [])


def test_view_requires_actual_visibility_camera_motion_and_lm_confirmation():
    r, m = rows(), measurements()
    assert completion('view', r, m, None, True, VIEW_GOAL)['status'] == 'success'
    assert completion('view', r, m, None, True)['status'] == 'failed'
    already_satisfied = {**m, 'initial_visible_box_xyxy': m['final_visible_box_xyxy']}
    assert completion('view', r, already_satisfied, None, True, VIEW_GOAL)['status'] == 'failed'
    assert completion('view', r, m, None, False)['status'] == 'failed'
    for key, value in [('final_visible_target_pixels', 0), ('final_visible_box_xyxy', None),
                       ('camera_translation_m', 0.)]:
        bad = {**m, key: value}
        assert completion('view', r, bad, None, True, VIEW_GOAL)['status'] == 'failed'
    result = completion('view', r, m, None, True)
    assert result['calibrated_force_grade'] == 'unresolved'
    assert result['generic_full_task_force_grade'] is False


def test_every_native_tick_safety_is_mandatory():
    r = rows()
    for key, value in [('all_native_ticks_checked', False), ('substep_max_overlap_m', .002),
                       ('substep_max_static_overlap_m', .0004)]:
        bad = deepcopy(r)
        bad[0]['diagnostics'][key] = value
        assert completion('view', bad, measurements(), None, True, VIEW_GOAL)['status'] == 'failed'


def test_grasp_no_lift_is_failure_not_hold_success():
    result = completion('grasp', rows(), measurements(), None, True)
    assert result['status'] == 'failed'
    assert result['checks']['lift_10mm'] is False
    assert result['checks']['sustained_geometric_air_gap'] is False


def test_push_needs_real_motion_and_measured_destination():
    r, m = rows(), measurements()
    assert completion('push', r, m, [0., 0., 0.], True)['status'] == 'failed'
    m['positions_m'][-1] = [.01, 0., 0.]
    assert completion('push', r, m, [.01, 0., 0.], True)['status'] == 'success'
    assert completion('push', r, m, None, True)['status'] == 'failed'


@pytest.mark.parametrize('height', [-.003, .127])
@pytest.mark.parametrize('angle', [0., .41])
def test_actual_transformed_compiled_table_support_and_air_gap(height, angle):
    import math
    import mujoco as mj
    import numpy as np

    # Static body translation + geom rotation must both enter the plane frame.
    model = mj.MjModel.from_xml_string(f'<mujoco><worldbody><body pos=".2 -.1 {height}">'
        f'<geom name="table" type="plane" size="1 1 .01" quat="{math.cos(angle/2)} 0 {math.sin(angle/2)} 0"/>'
        '</body></worldbody></mujoco>')
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    plane = table_plane(model, data)
    origin, normal = np.asarray(plane['position_m']), np.asarray(plane['normal_world'])
    tangent = np.array([math.cos(angle), 0., -math.sin(angle)])
    for expected in [0., .01, -.00002]:
        points = [origin+expected*normal-.004*tangent, origin+expected*normal+.004*tangent,
                  origin+(expected+.008)*normal]
        assert plane_clearance(points, plane) == pytest.approx(expected, abs=1e-12)


def test_place_never_waives_missing_release_evidence():
    m = measurements()
    m['table_gap_m'][0] = .01
    result = completion('place', rows(), m, [0., 0., 0.], True)
    assert result['checks']['released_from_both_jaws'] is None
    assert result['status'] == 'unresolved'
