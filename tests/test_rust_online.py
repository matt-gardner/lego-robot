"""CPU tests: executed-action history, cold-contact IDs, replay and unit contracts."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from so101.control_model.rust_online import RetainedLiftGrade, OnlineTeacherDataset, restore_same_build


def poses(z=0):
    return [[0, 0, z, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0]]


def test_grade_native_ids_are_not_pose_indices_and_requires_retention():
    grade = RetainedLiftGrade(["target", "other"], poses(), "target", 10, [1, 2])
    # Native ID zero is static table, not first dynamic body.
    table_contacts = [(4, 0, -.001), (5, 0, -.001)]
    assert grade.update(poses(.06), table_contacts)["retained_observations"] == 0
    contacts = [(4, 1, -.001), (5, 1, -.001)]
    for _ in range(9):
        assert not grade.update(poses(.06), contacts)["success"]
    assert grade.update(poses(.06), contacts)["success"]


def test_positive_near_contacts_not_grip_and_wrong_object_veto():
    grade = RetainedLiftGrade(["target", "other"], poses(), "target", 1, [1, 2])
    assert not grade.update(poses(.06), [(4, 1, .001), (5, 1, -.001)])["success"]
    raised = poses(.06); raised[1][2] = .06
    result = grade.update(raised, [(4, 1, -.001), (5, 1, -.001), (4, 2, -.001), (5, 2, -.001)])
    assert result["wrong_object"] and not result["success"]
    assert not grade.update(poses(.06), [(4, 1, -.001), (5, 1, -.001)])["success"]


def test_reset_rejects_foreign_native_build(monkeypatch):
    monkeypatch.setattr("so101.control_model.rust_online.runtime_identity", lambda: {"package_version": "0.2", "native_sha256": "a"})
    with pytest.raises(ValueError, match="exact recorded"):
        restore_same_build(b"never passed to native", {"package_version": "0.3", "native_sha256": "b"})


def test_online_teacher_history_never_uses_unexecuted_teacher_actions(monkeypatch):
    monkeypatch.setattr("so101.pathtrace_recordings.restore_pose", lambda model, data, row: None)
    renderer = SimpleNamespace(render=lambda data, frame: np.zeros((2, 3, 3), dtype=np.uint8))
    data = SimpleNamespace(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3))
    rows = [dict(index=i, qpos=[i], state_id=str(i), physics_time_s=i*.1,
                 state=[i]*6, action=[99]*6, executed_action=[i+10]*6,
                 command_roles=["object"], command_boxes=[[.5, .5, .1, .1, 0]],
                 command_visibility=[1], command_depth_m=[.2], command_depth_valid=[1]) for i in range(4)]
    norm = {"state_mean": [0]*6, "state_std": [1]*6, "action_mean": [0]*6, "action_std": [1]*6}
    dataset = OnlineTeacherDataset(rows, renderer, None, data, 50, norm, [-1]*6)
    item = dataset[3]
    torch.testing.assert_close(item["history_action"][:, 0], torch.tensor([-1., 10., 11., 12.]))
    assert item["actions"][0, 0] == 99
    assert not item["action_is_pad"][0] and item["action_is_pad"][1:].all()
    assert dataset.action_mean.tolist() == [0]*6  # never fit normalization to visited/eval rows


def test_real_samebuild_world_replay():
    """Use actual installed native dynamics; no MuJoCo dynamics or Metal required."""
    World = pytest.importorskip("legophys").World
    from so101.control_model.rust_online import runtime_identity
    world = World.primitive_3001()
    world.add([0, 0, 1], [1, 0, 0, 0])
    assert world.mapping()["body_ids"] == [1]
    identity = runtime_identity()
    snap = world.save()
    world.step(2)
    replay = restore_same_build(snap, identity)
    replay.step(2)
    np.testing.assert_array_equal(world.poses(), replay.poses())
    assert world.tick == replay.tick


def test_advance_uses_bounded_absolute_radians_and_requires_fresh_observation():
    from so101.control_model.rust_online import RustOnlineLoop
    class Native:
        tick = 0
        def control(self, targets):
            self.target = targets
        def step(self, ticks):
            self.tick += ticks
        def current_arm_contacts(self):
            return [(4, 1, -.001)]
        def poses(self):
            return poses()
        def mapping(self):
            return {"body_ids": [1, 2]}
        def joints(self):
            return [0]*6
        def jaw_loads(self, body):
            assert body == 1
            return [.1, 0]
    world = Native()
    loop = RustOnlineLoop.__new__(RustOnlineLoop)
    loop.world, loop.names, loop.target, loop.ticks = world, ["target", "other"], "target", 200
    loop.sim = SimpleNamespace(bounded_policy_action=lambda x: (np.deg2rad(x), .25),
                               encode=lambda x: np.rad2deg(x))
    loop.observations = [{"tick": 0, "state_id": "fresh-state"}]
    loop.transitions = []
    loop.grade = RetainedLiftGrade(loop.names, poses(), "target", 10, [1, 2])
    result = loop.advance(np.asarray([1., 2, 3, 4, 5, 6]))
    np.testing.assert_array_equal(world.target, np.deg2rad([1, 2, 3, 4, 5, 6]))
    assert result["pre_tick"] == 0 and result["post_tick"] == 200
    assert result["boundary_correction"] == .25
    with pytest.raises(RuntimeError, match="fresh current Rust observation"):
        loop.advance(np.ones(6))
