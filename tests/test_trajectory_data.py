import json

import numpy as np
import pytest

from lego_data_fixture import lego_data  # noqa: F401
from so101.trajectory_data import BOX_GOAL, encode_joints, load_trajectory, policy_rows


def test_round_trip_resolves_pile_parts_and_robot(lego_data):
    folder = lego_data.recording('a', phrase='push')
    t = load_trajectory(folder).validate()
    assert (t.target_part, len(t.parts), t.command['goal_xy']) == ('3001', 2, [.2, 0.])
    assert t.joint_limits.shape == (6, 2)
    with pytest.raises(ValueError):
        t['time_s'][0] = 1
    assert lego_data.recording('a', phrase='push') == folder  # idempotent
    with pytest.raises(ValueError, match='different trajectory'):
        lego_data.recording('a', phrase='grasp')


def test_older_place_goals_are_converted_once_and_nothing_else_is(lego_data, monkeypatch):
    planner = pytest.importorskip('so101.arm_planner')
    monkeypatch.setattr(planner, 'resting_centre', lambda raw, pose: pose[:3] + [.01, -.02, 0.])
    command = dict(target_index=1, goal_xy=[.2, 0.])
    old = load_trajectory(lego_data.recording('old', phrase='place'))
    np.testing.assert_allclose(old.command['goal_xy'], [.21, -.02])
    assert old.doc['command']['goal_xy'] == [.2, 0.] and old.command['goal_point'] == BOX_GOAL['goal_point']
    again = load_trajectory(lego_data.recording('again', command=old.command))
    assert again.command == old.command
    push = load_trajectory(lego_data.recording('push', phrase='push'))
    assert push.command == dict(command, phrase='push')
    for wrong in (dict(command, phrase='place', goal_point='origin'), dict(command, phrase='push', **BOX_GOAL)):
        with pytest.raises(ValueError, match='meaning of the goal'):
            lego_data.recording('wrong', command=wrong)


def test_rows_keep_requested_and_applied_controls_apart(lego_data):
    t = load_trajectory(lego_data.recording('a'))
    rows = policy_rows(t, 0, 5)
    assert not rows[0]['prior_valid'] and rows[0]['previous_applied'] is None
    limits = t.joint_limits
    assert rows[2]['tick'] == 20
    np.testing.assert_array_equal(rows[2]['action'], encode_joints(t['requested_joint_targets_rad'][20], limits))
    np.testing.assert_array_equal(rows[2]['previous_applied'], encode_joints(t['applied_joint_targets_rad'][19], limits))


def test_jaw_uses_percent_of_robot_range():
    limits = np.asarray([[-2., 2.]] * 5 + [[-.2, 1.8]])
    encoded = encode_joints(np.asarray([[np.pi / 2] * 5 + [.8]]), limits)[0]
    np.testing.assert_allclose(encoded, [90.] * 5 + [50.], rtol=1e-6)


def test_missing_applied_controls_are_never_invented(lego_data):
    t = load_trajectory(lego_data.recording('a', drop=['applied_joint_targets_rad']))
    with pytest.raises(ValueError, match='no applied controls'):
        policy_rows(t, 0, 5)


@pytest.mark.parametrize('name', ['motion.npz', 'pile.json'])
def test_changed_bytes_are_rejected(lego_data, name):
    folder = lego_data.recording('a')
    path = folder / name if name == 'motion.npz' else lego_data.root / 'piles/pile_0001/pile.json'
    body = path.read_bytes()
    path.write_bytes(body + b' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        load_trajectory(folder).validate()


def test_rejects_legacy_schema_and_unbound_recordings(lego_data):
    folder = lego_data.recording('a')
    doc = json.loads((folder / 'trajectory.json').read_text())
    (folder / 'trajectory.json').write_text(json.dumps({**doc, 'pile_id': None}))
    with pytest.raises(ValueError, match='not a canonical'):
        load_trajectory(folder)
