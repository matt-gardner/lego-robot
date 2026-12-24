"""Derived examples beside the recorded path: consistent, smooth, in free space only, and nothing recorded is changed."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101 import off_path
from so101.arm_planner import TABLE_Z, Arm
from so101.off_path import FAR, HISTORY, HORIZON, NEAR, REASONS, RobotGeometry, Shift, shift_window, shifted

ROBOT = Path(__file__).resolve().parents[1] / 'rust/legophys/robot/so101.legophys-robot.json'
PART = json.dumps(dict(shapes=[dict(kind='box', half_extents_m=[.008, .008, .005], pose=dict(xyz=[0, 0, 0], quat=[1, 0, 0, 0]))])).encode()


@pytest.fixture(scope='module')
def robot():
    return RobotGeometry(ROBOT)


class Recording(dict):
    """A swing from the home pose to a hover, then a descent and closing jaws."""

    def __init__(self, robot, pieces=((.25, .1, .002),), phases=(('settle', 15), ('approach', 75), ('descend', 60), ('close', 60)), end=(.6, .1, .3, 1., .2, .3)):
        phase = np.concatenate([np.full(n, name) for name, n in phases])
        frames = len(phase)
        moved = np.clip((np.arange(frames) - 15) / 75, 0, 1)
        joints = (moved ** 2 * (3 - 2 * moved))[:, None] * np.array(end)
        poses = np.zeros((frames, len(pieces), 7))
        poses[..., 3], poses[..., :3] = 1, pieces
        ticks = np.arange(frames) * 17
        targets = np.stack([np.interp(np.arange(ticks[-1] + 60), ticks, column) for column in joints.T], 1) + .01
        super().__init__(phase=phase, time_s=np.arange(frames) / 30, joint_positions_rad=joints, body_poses_xyz_wxyz=poses, requested_joint_targets_rad=targets,
                         arm_poses_xyz_wxyz=np.array([robot.arm_fk(q) for q in joints]))
        self.observation_ticks, self.static_boxes, self.pile = ticks, [], SimpleNamespace(part_bytes=[PART] * len(pieces))


def tries(recording, robot, frames, seeds=6):
    return [shift_window(recording, f, [f, s], robot) for f in frames for s in range(seeds)]


def test_kinematics_match_the_robot_file(robot):
    doc = json.loads(ROBOT.read_text())
    home = robot.arm_fk(np.zeros(6))
    np.testing.assert_allclose(home[:, :3], doc['fk_reference']['link_xyz_m'], atol=1e-9)
    np.testing.assert_allclose(np.abs((home[:, 3:] * doc['fk_reference']['link_wxyz']).sum(1)), 1, atol=1e-9)
    mujoco = pytest.importorskip('mujoco')
    try:
        model = mujoco.MjModel.from_xml_string(doc['mjcf_source'])
    except ValueError:
        pytest.skip('robot meshes are elsewhere')
    data, rng = mujoco.MjData(model), np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(robot.limits[:, 0], robot.limits[:, 1])
        data.qpos[[model.joint(j['name']).qposadr[0] for j in doc['joints']]] = q
        mujoco.mj_kinematics(model, data)
        np.testing.assert_allclose(robot.arm_fk(q)[:, :3], [data.body(n).xpos for n in doc['links']], atol=1e-9)


def test_the_same_shift_reaches_history_picture_and_targets_and_fades_out(robot):
    recording = Recording(robot)
    found = [(f, shift) for f in range(20, 60, 4) for shift, why in tries(recording, robot, [f], 3) if shift]
    assert len(found) > 15
    for f, shift in found:
        before = recording['joint_positions_rad'][f - HISTORY + 1:f + HORIZON + 1]
        after = shifted(before, shift)
        np.testing.assert_allclose(after[:HISTORY] - before[:HISTORY], np.tile(shift.joints, (HISTORY, 1)), atol=1e-12)
        assert NEAR - .003 < np.linalg.norm(robot.hand(after[HISTORY - 1]) - robot.hand(before[HISTORY - 1])) < FAR + .003
        np.testing.assert_allclose(robot.hand(after[HISTORY - 1]) - robot.hand(before[HISTORY - 1]), shift.hand, atol=1e-9)
        assert shift.joints[5] == 0 and .7 <= shift.steps / 30 <= 1.6
        np.testing.assert_array_equal(after[HISTORY - 1 + shift.steps:], before[HISTORY - 1 + shift.steps:])
        apart = np.array([np.linalg.norm(robot.hand(a) - robot.hand(b)) for a, b in zip(after, before)])
        # One joint shift moves the hand a little differently as the arm swings, so allow a fraction of a millimetre.
        assert (np.diff(apart[HISTORY - 1:]) < 4e-4).all() and apart[HISTORY - 1:].max() < 1.05 * apart[HISTORY - 1] + 1e-4
        assert np.abs(np.diff(apart)).max() * 30 < .09  # Gentle, in metres per second.
        assert abs(apart[HISTORY] - apart[HISTORY - 1]) < 4e-4  # And starts without a jump.


def test_only_free_space_and_only_with_time_to_come_back(robot):
    recording = Recording(robot)
    assert {why for _, why in tries(recording, robot, [3, 12, 152, 170])} == {REASONS[0]}
    close = 15 + 75 + 60
    for f in range(20, close):
        for shift, why in tries(recording, robot, [f], 1):
            if shift:
                assert f + shift.steps <= close - 6
            elif f > close - 27:
                assert why == REASONS[1]
    holding = Recording(robot, phases=(('settle', 15), ('transport', 195)))
    assert {why for _, why in tries(holding, robot, range(20, 100, 20))} == {REASONS[0]}


def test_pieces_walls_table_and_camera_are_kept_clear(robot, monkeypatch):
    recording = Recording(robot)
    f = 60
    assert any(shift for shift, _ in tries(recording, robot, [f], 12))
    hand = robot.hand(recording['joint_positions_rad'][f])
    ring = [hand + .03 * np.array([np.cos(a), np.sin(a), h]) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) for h in (-.6, 0, .6)]
    blocked = tries(Recording(robot, pieces=ring), robot, [f], 12)
    assert not any(shift for shift, _ in blocked) and REASONS[6] in {why for _, why in blocked}
    walled = Recording(robot)
    walled.static_boxes = [[hand.tolist(), [.05, .05, .05], [1, 0, 0, 0]]]
    assert not any(shift for shift, _ in tries(walled, robot, [f], 12))
    monkeypatch.setattr(robot, 'camera_clear', lambda *_: False)
    assert {why for _, why in tries(recording, robot, [f], 6)} >= {REASONS[7]}
    monkeypatch.undo()
    low = Recording(robot, end=(.6, .75, .35, 1.1, .2, .3))
    assert robot.lowest(robot.frames(low['joint_positions_rad'][90])) < TABLE_Z + .01
    assert REASONS[5] in {why for _, why in tries(low, robot, [85, 88, 90], 20)}


def test_a_start_beside_the_path_has_the_asked_size_or_a_reason(robot):
    from so101.off_path import beside_path

    recording = Recording(robot)
    for size in (.005, .01, .02):
        change, why = beside_path(recording, 60, size, 3, robot=robot)
        assert why is None and change[4] == change[5] == 0
        q = recording['joint_positions_rad'][60]
        assert abs(np.linalg.norm(robot.hand(q + change) - robot.hand(q)) - size) <= .001
        assert np.array_equal(change, beside_path(recording, 60, size, 3, robot=robot)[0])
    assert beside_path(recording, 155, .01, 3, robot=robot) == (None, REASONS[0])  # The jaws are closing.
    assert beside_path(recording, 5, .01, 3, robot=robot) == (None, REASONS[0])  # No time to get there.
    recording.static_boxes = [[robot.hand(recording['joint_positions_rad'][60]).tolist(), [.05, .05, .05], [1, 0, 0, 0]]]
    assert beside_path(recording, 60, .01, 3, robot=robot) == (None, REASONS[6])


def test_a_seed_repeats_and_another_differs(robot):
    recording = Recording(robot)
    one, again, other = (shift_window(recording, 40, seed, robot)[0] for seed in (5, 5, 6))
    assert one == again and one != other


def test_rows_get_the_shift_in_policy_units_and_the_gripper_stays():
    pytest.importorskip('torch')
    pytest.importorskip('drjit')
    from so101.control_model.rolling_native_loader import off_path_counts, shift_rows

    rows = [dict(state=[float(i)] * 6, action=[i + 1.] * 6, previous_applied=[i + .5] * 6) for i in range(HISTORY + HORIZON)]
    shift = Shift((.1, -.2, 0., .05, .02, 0.), 30, (.01, 0., 0.))
    changed = [dict(row) for row in rows]
    shift_rows(changed, dict(joints=list(shift.joints), steps=shift.steps, hand=list(shift.hand)))
    for key in ('state', 'action', 'previous_applied'):
        gap = np.array([row[key] for row in changed]) - np.array([row[key] for row in rows])
        np.testing.assert_allclose(gap[:HISTORY], np.tile(np.degrees(shift.joints), (HISTORY, 1)))
        assert not gap[HISTORY - 1 + 30:].any() and not gap[:, 5].any()
    # The first target continues from the last applied one just as in the recording.
    now = HISTORY - 1
    np.testing.assert_allclose(np.subtract(changed[now]['action'], changed[now]['previous_applied']), .5)
    assert rows[0]['state'] == [0.] * 6
    with pytest.raises(ValueError):
        shift_rows(changed, dict(joints=[0.] * 5 + [.1], steps=30, hand=[0., 0., 0.]))
    packets = [dict(off_path=None, sparse_task='view'), dict(off_path=dict(steps=30), sparse_task='view'), dict(off_path=dict(reason=REASONS[0]), sparse_task='grasp')]
    assert off_path_counts(packets) == {'derived': {'view': 1}, 'as recorded': {REASONS[0]: 1}}


def test_the_render_worker_shows_the_shifted_arm_and_then_the_recording_again(robot, monkeypatch):
    pytest.importorskip('drjit')
    from test_dense_label_window import StubOwner

    owner, recording = StubOwner(), Recording(robot)
    seen, scene = [], owner.p.scene
    scene._links = recording['arm_poses_xyz_wxyz']
    label = scene.label
    monkeypatch.setattr(scene, 'label', lambda f: seen.append(scene._links[f].copy()) or label(f))
    monkeypatch.setattr(owner, 'check', None)
    owner.admit = SimpleNamespace(check=lambda q: (*StubOwner.check(owner, q)[:3], recording))
    monkeypatch.setattr(off_path, 'robot_of', lambda _: robot)
    request = dict(offset=40, roles=['object'], pile_sha256='pile')
    plain = owner(request)
    assert plain['off_path'] is None
    np.testing.assert_array_equal(seen, recording['arm_poses_xyz_wxyz'][40:91])
    seen.clear()
    seed = next(s for s in range(20) if shift_window(recording, 40, s, robot)[0])
    result = owner(dict(request, off_path_seed=seed))
    shift = shift_window(recording, 40, seed, robot)[0]
    assert result['off_path']['steps'] == shift.steps
    want = [robot.arm_fk(q) for q in shifted(recording['joint_positions_rad'][37:91], shift)][3:]
    np.testing.assert_allclose(seen, want)
    assert scene._links is recording['arm_poses_xyz_wxyz']
    refused = owner(dict(request, offset=100, off_path_seed=seed))
    assert 'steps' not in refused['off_path'] or refused['off_path']['steps'] <= 44
    with pytest.raises(ValueError):
        owner(dict(request, off_path_seed=seed, reuse_label_window=True))


def test_a_continued_run_may_start_or_change_derived_examples(tmp_path):
    """Also a run from before the setting existed, whose checkpoint does not name it."""
    pytest.importorskip('torch')
    from so101.control_model.files import sha, write
    from so101.control_model.rolling_native_admission import transition
    from so101.train_entity_sim import resume_training_log

    normalization = dict(state_mean=[0.])
    view = SimpleNamespace(held_digest='h', report=dict(normalization=normalization, replaces=dict(identity={}, validation_sources=[])))
    from so101.control_model.rolling_native_admission import identity
    config = dict(dense_data_identity=identity(view), validation_sources=['v'], validation_interval=150, gradient_accumulation=False, micro_batch_size=32, device='mps')
    blob = tmp_path / 'state.pt'
    blob.write_bytes(b'x')
    write(tmp_path / 'receipt.json', dict(training_state_sha256=sha(blob), step=5, dense_data_identity=identity(view)))
    for before, wanted in ((None, 0.), (None, .5), (.5, .25)):
        saved = dict(config) if before is None else dict(config, off_path=before)
        state = dict(step=5, optimizer=dict(state={0: dict(step=5)}), log=dict(run_config=saved, steps=[dict(step=5, batch_size=32)], pile_consumed_cursor=32, dataset=dict(normalization=normalization)))
        requested = dict(run_config=dict(config, off_path=wanted), dataset=dict(normalization=normalization))
        transition(state, requested, view, blob, tmp_path / 'receipt.json')
        assert resume_training_log(state['log'], requested['run_config'], 5)['run_config']['off_path'] == wanted
        assert state['log']['rolling_transitions'][-1]['changes']['off_path'] == {'from': before, 'to': wanted}


def test_shape_setup_is_shared_with_the_planner():
    assert RobotGeometry.collision_shapes is Arm.collision_shapes
