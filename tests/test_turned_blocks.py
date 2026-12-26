"""A scene whose target is turned together with the pieces beside it, as one block."""
import json
import shutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_corrections import correct, main_view
from test_sft_view import lego_data  # noqa: F401

from so101.corrections import publish_corrections
from so101.trajectory_data import load_trajectory, save_trajectory

TARGET, BESIDE, OUTSIDE = 0, 1, 2


def lie(folder, angle, *, slip=0., twist=0., outside=0., tilt=0., drift=0.):
    """The recording with three pieces, target and neighbour turned by ``angle`` degrees about the vertical through the target; the rest are ways to break that."""
    recording = load_trajectory(folder)
    poses = np.array(recording['body_poses_xyz_wxyz'], float)
    poses = np.repeat(poses[:, :1], 3, axis=1)
    turn = Rotation.from_euler('zx', [angle, tilt], degrees=True)
    quaternion = lambda r: np.roll(r.as_quat(), 1)
    middle, way = np.array([.2, .05, .01]), np.array([.02 + slip, .003, .004])
    poses[:, TARGET] = np.r_[middle, quaternion(turn)]
    poses[:, BESIDE] = np.r_[middle + turn.apply(way), quaternion(turn * Rotation.from_euler('z', 25 + twist, degrees=True))]
    poses[:, OUTSIDE] = np.r_[.1 + outside, -.1, .01, 1., 0., 0., 0.]
    poses[1, BESIDE, 0] += drift
    channels = {key: np.array(recording[key]) for key in recording}
    channels['body_poses_xyz_wxyz'] = poses
    return recording.doc, channels


def scene(data, monkeypatch, lies, blocks):
    """A scene of recordings, one for each entry of ``lies``, and what became of them: ``(accepted, reasons)``."""
    monkeypatch.setattr('so101.trajectory_data._validate', lambda *_: None)  # The test pile has fewer pieces than these poses.
    root = data.root / 'corrections/first'
    for i, (changes, block) in enumerate(zip(lies, blocks)):
        turned = dict(id='s', angle_deg=changes['angle'], **({} if block is None else {'together': block}))
        folder = correct(data, f's{i}', f's-{i}', 2, state='s', entry=dict(turned=turned), command=dict(phrase='grasp', target_index=TARGET, goal_xy=None))
        doc, channels = lie(folder, **changes)
        shutil.rmtree(folder)
        save_trajectory(root / 'trajectories', json.loads(json.dumps({key: value for key, value in doc.items() if key not in ('schema', 'motion_sha256')})), channels)
    try:
        _, skipped = publish_corrections(root, main_view(data))
    except ValueError as error:  # Nobody was accepted.
        return 0, [str(error)]
    return len(lies) - len(skipped), list(skipped.values())


@pytest.mark.parametrize('second, block, reason', [
    ({}, [BESIDE], None),
    (dict(slip=5e-7), [BESIDE], None),
    (dict(slip=1e-4), [BESIDE], 'does not turn with the target'),
    (dict(twist=1.), [BESIDE], 'does not turn with the target'),
    (dict(outside=1e-4), [BESIDE], 'another piece than the target'),
    (dict(tilt=3.), [BESIDE], 'not turned about the vertical'),
    (dict(drift=1e-3), [BESIDE], 'moves before the decision'),
    ({}, None, 'another piece than the target'),  # A neighbour that turned, but nobody said so.
    ({}, [BESIDE, TARGET], 'not a list of other pieces'),
    ({}, [BESIDE, 3], 'not a list of other pieces'),
])
def test_a_block_turns_as_one_body(lego_data, monkeypatch, second, block, reason):  # noqa: F811
    accepted, reasons = scene(lego_data, monkeypatch, [dict(angle=0.), dict(angle=50., **second), dict(angle=-50.)], [block] * 3)
    if reason is None:
        assert (accepted, reasons) == (3, [])
    else:
        assert accepted < 3 and reason in reasons[0]


def test_every_lie_names_the_same_block(lego_data, monkeypatch):  # noqa: F811
    accepted, reasons = scene(lego_data, monkeypatch, [dict(angle=0.), dict(angle=50.), dict(angle=-50.)], [[BESIDE], [BESIDE], [BESIDE, OUTSIDE]])
    assert accepted == 2 and 'another block' in reasons[0]


def test_half_turns_and_an_empty_block(lego_data, monkeypatch):  # noqa: F811
    assert scene(lego_data, monkeypatch, [dict(angle=0.), dict(angle=180.), dict(angle=-170.)], [[BESIDE]] * 3) == (3, [])


def test_without_a_block_all_is_as_before(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('test_turned_blocks.lie', lambda folder, angle, original=lie: _alone(original(folder, angle)))
    assert scene(lego_data, monkeypatch, [dict(angle=0.), dict(angle=50.), dict(angle=-50.)], [None, [], None]) == (3, [])


def _alone(made):
    doc, channels = made
    channels['body_poses_xyz_wxyz'][:, BESIDE] = np.r_[.22, .053, .014, 1., 0., 0., 0.]  # Stays where it was.
    return doc, channels
