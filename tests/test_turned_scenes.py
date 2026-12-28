"""One scene with its target piece turned several ways: checked against each other, drawn together, with one noise."""
from collections import Counter
import json

import numpy as np
import pytest
import torch
from test_corrections import correct, main_view
from test_sft_view import lego_data  # noqa: F401

from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionBatches, CorrectionWindows, publish_corrections
from so101.trajectory_data import load_trajectory


def turn(folder, angle, other=0., drift=0.):
    """The target of a recording turned about the vertical; ``other`` moves another piece, ``drift`` the target before the decision."""
    t = load_trajectory(folder)
    poses, target = np.array(t['body_poses_xyz_wxyz'], float), t.command['target_index']
    poses[:, target, 3:] = np.cos(angle / 2), 0, 0, np.sin(angle / 2)
    poses[1, target, 0] += drift
    poses[:, (target + 1) % poses.shape[1], 0] += other
    changed = {key: np.array(t[key]) for key in t}
    changed['body_poses_xyz_wxyz'] = poses.astype(t['body_poses_xyz_wxyz'].dtype)
    return t.doc, changed


def scene(lego_data, name, angles, **changes):  # noqa: F811
    import shutil

    from so101.trajectory_data import save_trajectory

    for i, angle in enumerate(angles):
        folder = correct(lego_data, f'{name}{i}', f'{name}-{i}', 2, state=name, entry=dict(turned=dict(id=name, angle_deg=angle)))
        doc, channels = turn(folder, np.radians(angle), **(changes if i == 1 else {}))
        shutil.rmtree(folder)
        doc = {key: value for key, value in doc.items() if key not in ('schema', 'motion_sha256')}
        save_trajectory(lego_data.root / 'corrections/first/trajectories', json.loads(json.dumps(doc)), channels)


def published(lego_data):  # noqa: F811
    root = lego_data.root / 'corrections/first'
    _, skipped = publish_corrections(root, main_view(lego_data))
    return Snapshot(root / 'sft'), skipped


@pytest.mark.parametrize('changes, reason', [
    ({}, None), (dict(other=1e-7), None), (dict(other=1e-3), 'another piece'), (dict(drift=1e-3), 'moves before the decision'),
])
def test_only_the_targets_turn_may_differ(lego_data, changes, reason):  # noqa: F811
    scene(lego_data, 's', (0, 40, 80), **changes)
    snapshot, skipped = published(lego_data)
    assert len(snapshot.view.report['corrections']) == (3 if reason is None else 2)
    assert not skipped if reason is None else reason in next(iter(skipped.values()))


def test_a_rolled_hand_over_an_untouched_pile_is_a_scene_too():
    from types import SimpleNamespace

    from so101.corrections import hand_difference

    def made(roll, elbow=0., piece=0., pile='p', what='turned_hand'):
        poses, joints = np.zeros((4, 3, 7)), np.zeros((4, 6))
        poses[:, 1, 0], joints[:, 4], joints[:, 2] = piece, roll, elbow
        doc = dict(pile_sha256=pile, correction={what: dict(id='s'), 'decision_tick': 3})
        return SimpleNamespace(doc=doc, command=dict(target_index=0), observation_ticks=np.arange(4), channels=dict(body_poses_xyz_wxyz=poses, joint_positions_rad=joints))

    class Recording:
        def __init__(self, made):
            self.__dict__.update(vars(made))

        def __getitem__(self, name):
            return self.channels[name]

    first = Recording(made(0.))
    for other, reason in ((made(1.), ''), (made(1., elbow=.01), 'more than the roll'), (made(1., piece=1e-3), 'its pile differs'), (made(1., pile='q'), 'another command or pile'), (made(1., what='turned'), 'a piece and a hand')):
        found = hand_difference(first, Recording(other))
        assert reason in found and bool(reason) == bool(found)


def test_a_scene_replaces_singles_of_its_command_and_shares_its_noise(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)  # These pieces have no shape.
    for name in 'st':
        scene(lego_data, name, (0, 30, 60, 90, 120))
    place = dict(phrase='place', target_index=1, goal_xy=[.2, 0.], goal_point='resting box centre')
    for i in range(4):
        correct(lego_data, f'g{i}', f'g{i}', 2)
        correct(lego_data, f'p{i}', f'p{i}', 2, command=place)
    for i in range(3):
        correct(lego_data, f'q{i}', 'q', 2, state='q', entry=dict(same_state=dict(id='q')), command=place)
    snapshot, skipped = published(lego_data)
    assert not skipped
    shares = {}
    for turned in (0, 1):
        windows, commands = CorrectionWindows(snapshot, seed=3, groups=1, turned=turned), Counter()
        for _ in range(300):
            keys = windows.draw(16)
            assert len(set(keys)) == 16
            sizes = Counter(filter(None, map(windows.state_of.get, keys)))
            assert sizes['q'] == 3  # The state with several targets stays whole.
            if turned:
                assert max(sizes['turned s'], sizes['turned t']) >= 4
            commands.update(windows.command[key] for key in keys)
        shares[turned] = commands['grasp'] / commands.total()
    assert abs(shares[0] - shares[1]) < .03
    # Without turned scenes the order is what it was before there were any; and a continued run goes on in its order.
    windows = CorrectionWindows(snapshot, seed=3, groups=1, turned=1)
    windows.draw(16)
    state = json.loads(json.dumps(windows.state()))
    after = [windows.draw(16) for _ in range(5)]
    again = CorrectionWindows(snapshot, seed=9, groups=1, turned=1)
    again.restore(state)
    assert [again.draw(16) for _ in range(5)] == after
    batches = object.__new__(CorrectionBatches)
    batches.windows, batches.packets = windows, lambda keys: [dict(sample=dict(images=torch.zeros(1, 2, 2, 3, dtype=torch.uint8))) for _ in keys]
    keys, draw = [], windows.draw
    windows.draw = lambda count: keys.extend(draw(count)) or keys
    noise = batches.batch(16)['noise_of'].tolist()
    turned = [i for i, key in enumerate(keys) if (windows.state_of.get(key) or '').startswith('turned')]
    assert len({noise[i] for i in turned}) == len({windows.state_of[keys[i]] for i in turned}) < len(turned)
    entries = snapshot.view.report['corrections']
    for i in turned:
        rid = snapshot.segments[snapshot.data[keys[i]][2]][0]['recording_id']
        assert int(keys[i].rsplit(':', 1)[1]) == entries[rid]['decision_frame']


def test_the_jaws_follow_the_piece_or_not():
    from so101.same_state import compare_turns

    wanted = np.array([[0.], [40.], [80.], [170.], [20.]])
    scenes = ['a', 'a', 'a', 'b', 'b']
    exact, never, half = (compare_turns(scenes, plan, wanted) for plan in (wanted + 180., np.full((5, 1), 33.), np.array([[0.], [20.], [40.], [-5.], [10.]])))
    assert exact['follows'] == [1.] and exact['off_deg'] == [0.] and exact['scenes_compared'] == [2]
    assert never['follows'] == [0.] and half['follows'] == [.5]
    assert compare_turns(['a', 'a'], [[0.], [5.]], [[0.], [5.]])['follows'] == [None]  # Too little apart to say anything.


def test_a_set_without_turned_scenes_cannot_be_asked_for_them(lego_data):  # noqa: F811
    correct(lego_data, 'one')
    snapshot, _ = published(lego_data)
    with pytest.raises(ValueError, match='no turned scenes'):
        CorrectionWindows(snapshot, turned=1)
