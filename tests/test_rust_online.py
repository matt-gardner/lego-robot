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


def test_explicit_cpu_state_observation_cannot_supply_fake_or_stale_policy_rgb(monkeypatch):
    from so101.control_model.rust_online import RustOnlineLoop
    loop = RustOnlineLoop.__new__(RustOnlineLoop)
    loop.world = SimpleNamespace(tick=200, time=.1, joints=lambda: [0.]*6)
    loop.sim = SimpleNamespace(model=None, data=SimpleNamespace(time=0), encode=lambda x: np.asarray(x))
    loop.names, loop.observations, loop.renderer = ["body"], [], None
    loop.pixels = np.ones((2, 3, 3), dtype=np.uint8)  # Old RGB must be invalidated.
    monkeypatch.setattr("so101.control_model.rust_online.map_rust_state", lambda *a: np.asarray([1., 2.]))
    row = loop.observe_state()
    assert row["tick"] == 200 and "state-only" in row["observation_scope"]
    assert "image_u8_sha256" not in row and loop.pixels is None
    with pytest.raises(RuntimeError, match="observe"):
        loop.image()
    with pytest.raises(RuntimeError, match="actual renderer"):
        loop.observe()


@pytest.fixture
def entrypoint(monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("train_rust_online")


def test_entrypoint_existing_output_refusal_preserves_evidence(entrypoint, monkeypatch, tmp_path):
    monkeypatch.setattr(entrypoint, "__file__", str(tmp_path/"scripts"/"train_rust_online.py"))
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    output = tmp_path/"outputs"/"existing"
    output.mkdir(parents=True)
    evidence = output/"live_input_training.json"
    original = '{"status":"completed","do_not_overwrite":true}'
    evidence.write_text(original)
    args = SimpleNamespace(benchmark_only_allow_unadmitted=True, output=output,
                           decisions=4, eval_decisions=1, samples=64,
                           output_created_this_process=False)
    with pytest.raises(FileExistsError):
        entrypoint.run(args)
    assert not args.output_created_this_process
    assert evidence.read_text() == original


def test_sampler_telemetry_keeps_normalized_and_denormalized_prediction(entrypoint, monkeypatch):
    import hashlib
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    image = torch.from_numpy(pixels).permute(2, 0, 1).float()/255
    prepared = [image.unsqueeze(0)]
    normalized = torch.tensor([[[1., -2, 3, -4, 5, 6]]])
    model = SimpleNamespace(sample_actions_entity=lambda *args: (normalized,))
    controller = SimpleNamespace(
        command_inputs=lambda *args: (prepared,), images=[pixels],
        config=SimpleNamespace(history_steps=1), policy=SimpleNamespace(model=model),
        action_mean=np.asarray([10., 20, 30, 40, 50, 60]),
        action_std=np.asarray([1., 2, 3, 4, 5, 6]))
    loop = SimpleNamespace(target="target", observations=[{
        "image_u8_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}])
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    encoded, telemetry = entrypoint.policy_decision(controller, loop)
    np.testing.assert_array_equal(encoded, [11, 16, 39, 24, 75, 96])
    assert telemetry["normalized_policy_prediction"] == [1, -2, 3, -4, 5, 6]
    assert telemetry["denormalized_policy_target_encoded"] == encoded.tolist()
    assert telemetry["sampler_image_devices"] == ["cpu"]
    # Provenance refusal happens before a fake sampler could hide substituted RGB.
    controller.images = [pixels+1]
    with pytest.raises(AssertionError, match="history differs"):
        entrypoint.policy_decision(controller, loop)
