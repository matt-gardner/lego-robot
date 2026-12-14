"""Pure contract tests; no dynamics, rendering, old data or admission changes."""
from copy import deepcopy
import json

import pytest

from so101.rust_behavior_collection import completion, consumer_starts, materialize_sample, plane_clearance, summarize_population, table_plane


def rows(count=10):
    return [dict(pre=dict(time_s=i*.1), post=dict(time_s=(i+1)*.1),
        action=dict(joint_targets_rad=[i*.001]*6),
        diagnostics=dict(all_native_ticks_checked=True, substep_max_overlap_m=0.,
            substep_max_static_overlap_m=0., tick_evidence=[dict(
                relative_position_m=[0., 0., 0.], jaw_loads_n=[1., 1.])])) for i in range(count)]


def measurements(count=10):
    return dict(positions_m=[[0., 0., 0.]]*(count+1), table_gap_m=[0.]*(count+1),
        speeds_m_s=[0.]*(count+1), final_visible_target_pixels=100,
        final_visible_box_xyxy=[310, 230, 330, 250], camera_translation_m=.01,
        initial_visible_target_pixels=100, initial_visible_box_xyxy=[500, 300, 520, 320])


VIEW_GOAL = dict(center_uv=[.5, .5], maximum_normalized_radius=.08, minimum_visible_pixels=100)


def test_population_counts_open_failed_and_smoke_in_denominator(tmp_path):
    for i, (phrase, status, goal) in enumerate([
        ('view', 'success', False), ('view', 'success', True),
        ('grasp', 'failed', False), ('push', None, False)]):
        folder = tmp_path/f'seed-{i}'/'command-001'
        folder.mkdir(parents=True)
        command = dict(command=dict(phrase=phrase))
        if goal:
            command['view_goal'] = VIEW_GOAL
        (folder/'command.json').write_text(json.dumps(command))
        if status:
            qualification = dict(status=status, consumer=dict(structurally_compatible_starts=7 if goal else 0,
                training_ready_starts=0))
            (folder/'qualification.json').write_text(json.dumps(qualification))
    p = summarize_population(tmp_path)['population']
    assert p['view']['attempts'] == 2
    assert p['view']['smoke_only'] == 1
    assert p['view']['success'] == 1
    assert p['view']['structurally_compatible_starts'] == 7
    assert p['grasp']['attempts'] == p['grasp']['failed'] == 1
    assert p['push']['attempts'] == p['push']['open'] == 1
    assert p['place']['attempts'] == 0


def test_exact_history_and_full50_no_bootstrap():
    assert consumer_starts(rows(53), [True]*53)['starts'] == []
    result = consumer_starts(rows(54), [True]*54)
    assert result['starts'] == [4]
    assert result['complete_target_shape'] == [50, 6]
    assert result['training_ready_starts'] == 0


def test_materialize_full50_and_actual_four_previous_commands():
    sample = materialize_sample(rows(54), 4)
    assert [r['previous_command_source_row'] for r in sample['history']] == [0, 1, 2, 3]
    assert [r['previous_command_rad'] for r in sample['history']] == [[i*.001]*6 for i in range(4)]
    assert sample['target_source_rows'] == list(range(4, 54))
    assert len(sample['action_targets_rad']) == 50
    assert sample['training_ready'] is False
    with pytest.raises(ValueError, match='incomplete'):
        materialize_sample(rows(53), 4)
    bad = rows(54)
    bad[0]['post']['time_s'] = -1.
    with pytest.raises(ValueError, match='discontinuous'):
        materialize_sample(bad, 4)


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
    for row in r:
        row['diagnostics']['tick_evidence'][0]['release_geometry'] = dict(target_table_plane_gap_m=0.)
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


def test_grasp_requires_native_air_gap_not_just_endpoint_lift():
    r, m = rows(20), measurements(20)
    m['positions_m'] = [[0., 0., 0.]]+[[0., 0., .02]]*20
    m['table_gap_m'] = [0.]+[.01]*20
    assert completion('grasp', r, m, None, True)['status'] == 'unresolved'
    for row in r:
        row['diagnostics']['tick_evidence'][0]['release_geometry'] = dict(target_table_plane_gap_m=.01)
    assert completion('grasp', r, m, None, True)['status'] == 'success'
    r[-1]['diagnostics']['tick_evidence'][0]['release_geometry']['target_table_plane_gap_m'] = 0.
    assert completion('grasp', r, m, None, True)['status'] == 'failed'


def test_place_requires_every_native_release_bound():
    r, m = rows(), measurements()
    m['table_gap_m'][0] = .01
    m['initial_hold_verified'] = True
    for row in r:
        row['diagnostics']['tick_evidence'][0]['release_geometry'] = dict(target_jaw_separation_lower_bounds_m=[.002, .003])
    assert completion('place', r, m, [0., 0., 0.], True)['status'] == 'success'
    del r[-1]['diagnostics']['tick_evidence'][0]['release_geometry']
    assert completion('place', r, m, [0., 0., 0.], True)['status'] == 'unresolved'
    r[-1]['diagnostics']['tick_evidence'][0]['release_geometry'] = dict(target_jaw_separation_lower_bounds_m=[0., .003])
    assert completion('place', r, m, [0., 0., 0.], True)['status'] == 'unresolved'


def test_place_never_waives_missing_release_evidence():
    m = measurements()
    m['table_gap_m'][0] = .01
    result = completion('place', rows(), m, [0., 0., 0.], True)
    assert result['checks']['released_from_both_jaws'] is None
    assert result['status'] == 'unresolved'
