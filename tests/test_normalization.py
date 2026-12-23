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
from so101.sft_view import SftView, current, normalization, normalization_warnings, training_joints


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
    np.testing.assert_allclose(errors['hold still'], 49.)
    np.testing.assert_allclose(errors['repeat last command'], 50.)


def test_action_error_averages_commands_equally_and_leaves_out_the_gripper():
    errors = [[2.] * 5 + [90.]] * 3 + [[4.] * 5 + [90.]]
    result = action_error(errors, ['view'] * 3 + ['push'])
    assert result['arm_degrees'] == pytest.approx(3.) and result['by_command']['view']['n'] == 3
    assert result['by_command']['push']['base rotation'] == 4. and result['by_command']['push']['gripper'] == 90.
