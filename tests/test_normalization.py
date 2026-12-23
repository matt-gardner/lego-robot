"""Joint statistics come from training data only, count commands equally, and are watched for drift."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import publish_sft_view
import renormalize_sft_view
from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.dense_validation import action_error
from so101.sft_view import SftView, current, normalization, normalization_warnings, same_normalization, training_joints


def report_of(data):
    return SftView(data.root / 'sft/revisions' / current(data.root / 'sft')).report


def test_commands_count_equally_whatever_their_number_of_rows():
    joints = {'view': dict(state=np.full((900, 6), 0.), action=np.full((900, 6), 0.)), 'push': dict(state=np.full((10, 6), 20.), action=np.full((10, 6), 40.))}
    result = normalization(joints)
    np.testing.assert_allclose(result['state_mean'], [10.] * 6)
    np.testing.assert_allclose(result['action_std'], [20.] * 6)
    assert normalization(dict(view=joints['view']))['state_std'] == [1.] * 6  # A still joint must not divide by zero.


def test_held_out_recordings_do_not_enter_the_statistics(lego_data):  # noqa: F811
    lego_data.recording('a')
    lego_data.recording('wide', pile='pile_0002', scale=.02)
    lego_data.view(held=('wide',))
    held = training_joints(report_of(lego_data), lego_data.root / 'trajectories')
    assert len(held['grasp']['state']) == sum(high - low for key in report_of(lego_data)['train_segments'] for low, high in [report_of(lego_data)['segments'][key]['range']])
    lego_data.view()
    both = training_joints(report_of(lego_data), lego_data.root / 'trajectories')
    assert normalization(both)['action_std'][0] > normalization(held)['action_std'][0]


def test_drift_is_reported_in_the_view_and_ends_after_renormalizing(lego_data, monkeypatch, capsys):  # noqa: F811
    lego_data.recording('a')
    lego_data.view()
    monkeypatch.setattr(publish_sft_view, 'render', lambda root, names: {})
    monkeypatch.setattr(sys, 'argv', ['renormalize_sft_view.py', str(lego_data.root)])
    renormalize_sft_view.main()
    fixed = report_of(lego_data)['normalization']
    assert report_of(lego_data)['normalization_warnings'] == []
    lego_data.recording('wide', pile='pile_0002', scale=.02)
    publish_sft_view.update(lego_data.root)
    report = report_of(lego_data)
    assert report['normalization'] == fixed and any(w.startswith('base rotation action: spread is') for w in report['normalization_warnings'])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])['normalization_warnings'] == report['normalization_warnings']
    renormalize_sft_view.main()
    assert report_of(lego_data)['normalization_warnings'] == []


def test_far_values_are_reported_when_they_are_common():
    rows = np.random.default_rng(0).normal(size=(10000, 6)) * 10
    used = {f'{kind}_{name}': [value] * 6 for kind in ('state', 'action') for name, value in (('mean', 0.), ('std', 10.))}
    far = rows.copy()
    far[:50, 1] = 60
    assert normalization_warnings(used, {'view': dict(state=far, action=rows)}) == []
    far[:200, 1] = 60
    assert normalization_warnings(used, {'view': dict(state=far, action=rows)}) == ['shoulder lift state: 2.0% of values lie beyond 5 spreads']


def test_baselines_are_measured_in_joint_units():
    import torch
    from so101.control_model.dense_validation import baseline_errors
    statistics = dict(state_mean=[1.] * 6, state_std=[2.] * 6, action_mean=[-3.] * 6, action_std=[4.] * 6)
    state, command, actions = (np.tile(np.asarray(v, float)[None, :, None], (1, 1, 6)) for v in ([10., 11., 12., 14.], [0., 0., 0., 13.], 14. + 2 * np.arange(50)))
    batch = dict(history_state=torch.tensor((state - 1) / 2), history_action=torch.tensor((command + 3) / 4), actions=torch.tensor((actions + 3) / 4))
    errors = baseline_errors(batch, statistics)
    np.testing.assert_allclose(errors['keep last velocity'], 0., atol=1e-9)
    np.testing.assert_allclose(errors['hold still'].mean(1), 49.)
    np.testing.assert_allclose(errors['repeat last command'].mean(1), 50.)


def test_offset_targets_come_back_as_the_recorded_joint_targets(lego_data, monkeypatch):  # noqa: F811
    from torch.utils.data import default_collate
    from so101.control_model.dense_validation import baseline_errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.trajectory_data import decode_actions, encode_actions
    lego_data.recording('a')
    lego_data.recording('b', pile='pile_0002', phrase='view', scale=.01)
    lego_data.view()
    absolute = report_of(lego_data)['normalization']

    class Provider:
        def prepare(self, source, episode, rows, index, end):
            for row in rows[index:end + 1]:
                n = len(row['command_roles'])
                row.update(amodal_valid=[1.] * n, amodal_features=[(.5, .5, .1, 0., 0.)] * n, command_visibility=[1.] * n, command_depth_m=[.2] * n,
                           command_depth_valid=[1.] * n, command_center_valid=[1.] * n)

        def __call__(self, source, row):
            return np.zeros((240, 320, 3), np.uint8)

    def samples():
        root = lego_data.root / 'sft/revisions' / current(lego_data.root / 'sft')
        data = EntityTrajectoryDataset(root, 50, 4, normalization=report_of(lego_data)['normalization'], wrist_rgb_provider=Provider(), current_rgb_only=True)
        return data.normalization(), default_collate([data[i] for i in (0, 9, len(data) - 1)])

    def targets(statistics, batch):
        last = batch['history_action'].numpy()[:, -1] * statistics['action_std'] + statistics['action_mean']
        return decode_actions(batch['actions'].numpy()[..., :6], last, statistics)

    before = samples()
    monkeypatch.setattr(sys, 'argv', ['renormalize_sft_view.py', str(lego_data.root), '--offsets', 'step'])
    renormalize_sft_view.main()
    after = samples()
    # A checkpoint saves the dataset's statistics; they must still match the view when the run resumes.
    assert same_normalization(after[0], report_of(lego_data)['normalization']) and not same_normalization(before[0], after[0])
    assert 'offset_std' not in absolute and np.shape(after[0]['offset_std']) == (50, 6)
    np.testing.assert_allclose(targets(*after), targets(*before), atol=2e-3)
    for name, errors in baseline_errors(before[1], before[0]).items():
        np.testing.assert_allclose(baseline_errors(after[1], after[0])[name], errors, atol=4e-3)
    spread = np.array(after[0]['offset_std'])
    assert spread[49, 0] > 5 * spread[0, 0] and (spread >= .25).all()  # A moving joint strays further with time.
    actions, last = np.random.default_rng(0).normal(size=(2, 50, 6)).astype(np.float32), np.ones((2, 6), np.float32)
    for statistics in (before[0], after[0]):
        np.testing.assert_allclose(decode_actions(encode_actions(actions, last, statistics), last, statistics), actions, atol=1e-4)


def test_a_controller_for_absolute_targets_refuses_offset_weights():
    from types import SimpleNamespace
    from so101.evaluate_entity_sim import EntityPolicy
    with pytest.raises(ValueError, match='offsets'):
        EntityPolicy(None, 'cpu', False, loaded_policy=(SimpleNamespace(), SimpleNamespace(), dict(offset_std=[])))


def test_action_error_averages_commands_equally_and_leaves_out_the_gripper():
    errors = np.tile(np.array([[2.] * 5 + [90.]] * 3 + [[4.] * 5 + [90.]])[:, None], (1, 50, 1))
    commands = ['view'] * 3 + ['push']
    result = action_error(errors, commands)
    assert result['arm_degrees'] == pytest.approx(3.) and result['by_command']['view']['n'] == 3
    assert result['by_command']['push']['base rotation'] == 4. and result['by_command']['push']['gripper'] == 90.
    assert 'change_per_step' not in result
    errors[:, 15:, :5] = 0
    sampled = np.zeros_like(errors)
    sampled[3] = np.arange(50)[:, None] * 2.
    result = action_error(errors, commands, sampled)
    assert result['first_15_degrees'] == pytest.approx(3.) and result['arm_degrees'] == pytest.approx(.9)
    assert result['change_per_step'] == pytest.approx(1.)
