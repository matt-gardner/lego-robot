"""No GPU needed: production history assembly must consume only freshly returned RGB."""
import hashlib

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from so101.control_model.live_rust_input import LiveRustDataset, verify_consumed_images


def make_rows():
    return [dict(index=i, qpos=[i, 0], state_id=f"rust-{i}", physics_time_s=i*.1,
                 state=[float(i)]*6, action=[float(i+1)]*6,
                 command_roles=["object"], command_boxes=[[.5, .5, .1, .1, 0]],
                 command_visibility=[1], command_depth_m=[.2], command_depth_valid=[1])
            for i in range(6)]


class Renderer:
    def __init__(self):
        self.calls = []

    def render(self, data, frame):
        self.calls.append((frame, data.qpos.copy()))
        return np.full((2, 3, 3), frame, dtype=np.uint8)


class Data:
    qpos = np.zeros(2)
    cam_xpos = np.zeros((1, 3))
    cam_xmat = np.eye(3)


@pytest.fixture
def dataset(monkeypatch):
    def restore(model, data, row):
        data.qpos = np.asarray(row["qpos"])
    monkeypatch.setattr("so101.pathtrace_recordings.restore_pose", restore)
    return LiveRustDataset(make_rows(), Renderer(), None, Data(), horizon=3, history_steps=4)


def test_fresh_image_history_pose_and_action_alignment(dataset):
    batch = default_collate([dataset[1], dataset[4]])
    records = dataset.render_records
    assert [r["state_id"] for r in records] == ["rust-0", "rust-0", "rust-0", "rust-1",
                                                   "rust-1", "rust-2", "rust-3", "rust-4"]
    assert [frame for frame, _ in dataset.renderer.calls] == [0,0,0,1,1,2,3,4]
    for frame, qpos in dataset.renderer.calls:
        np.testing.assert_array_equal(qpos, [frame, 0])
    verify_consumed_images(batch, records)
    # Model sees the rendered RGB values, not unrelated stored images.
    torch.testing.assert_close(batch["images"][1, -1], torch.full((3,2,3), 4/255))
    torch.testing.assert_close(batch["actions"][0,0],
                               torch.from_numpy((np.full(6,2)-dataset.action_mean)/dataset.action_std).float())
    # Every demand gets a new render ID, even a repeated clipped initial history slot.
    assert len({r["render_id"] for r in records}) == 8
    dataset[1]
    assert dataset.render_records[-1]["render_id"] == 12


def test_reject_substituted_pixels_or_missing_provenance(dataset):
    batch = default_collate([dataset[3]])
    batch["images"][0,0,0,0,0] += .1
    with pytest.raises(AssertionError, match="differs"):
        verify_consumed_images(batch, dataset.render_records)
    with pytest.raises(AssertionError, match="Missing"):
        verify_consumed_images(batch, [])


def test_no_stored_file_fallback(dataset):
    with pytest.raises(AssertionError, match="fallback forbidden"):
        dataset.read_bytes(None, "wrist/000000.png")
    with pytest.raises(ValueError, match="explicit Rust"):
        LiveRustDataset([{}], None, None, None, 3)


def test_explicit_world_mapping_and_fk_parity_without_old_dynamics(monkeypatch):
    import mujoco as mj
    from types import SimpleNamespace
    from so101.control_model.live_rust_input import map_rust_state
    links = ''.join(f'<body name="link{i}" pos="0 0 .1"><joint name="j{i}" type="hinge"/><geom type="sphere" size=".01" mass="1"/>' for i in range(6))
    xml = '<mujoco><worldbody>' + links + '</body>'*6 + '<body name="brick"><freejoint/><geom type="box" size=".01 .02 .03" mass="1"/></body></worldbody></mujoco>'
    model = mj.MjModel.from_xml_string(xml)
    reference = mj.MjData(model)
    reference.qpos[:6] = np.arange(6)*.01
    reference.qpos[6:13] = [.2, .3, .04, 1, 0, 0, 0]
    mj.mj_forward(model, reference)
    mapping = {"body_names": ["brick"], "joint_names": [f"j{i}" for i in range(6)],
               "link_names": [f"link{i}" for i in range(6)], "qpos_offsets": [6]}
    world = SimpleNamespace(
        mapping=lambda: mapping, joints=lambda: reference.qpos[:6],
        poses=lambda: [reference.qpos[6:13]],
        arm_poses=lambda: [np.r_[reference.xpos[model.body(f"link{i}").id],
                                reference.xquat[model.body(f"link{i}").id]] for i in range(6)])
    monkeypatch.setattr(mj, "mj_step", lambda *a, **k: (_ for _ in ()).throw(AssertionError("old physics")))
    output = map_rust_state(world, model, mj.MjData(model), ["brick"])
    np.testing.assert_array_equal(output, reference.qpos)
    mapping["qpos_offsets"] = [7]
    with pytest.raises(ValueError, match="qpos address"):
        map_rust_state(world, model, mj.MjData(model), ["brick"])
    mapping["body_names"] = ["other"]
    with pytest.raises(ValueError, match="body-name"):
        map_rust_state(world, model, mj.MjData(model), ["brick"])


def test_history_coalescing_is_batch_bounded_and_preserves_every_slot(dataset):
    dataset.begin_batch(reuse_history=True)
    batch = default_collate([dataset[3], dataset[5]])
    records = dataset.render_records.copy()
    verify_consumed_images(batch, records)
    assert len(records) == 8 and len(dataset.renderer.calls) == 6
    assert sum(r["reused_in_batch"] for r in records) == 2
    assert len({r["request_id"] for r in records}) == 8
    assert len({r["render_id"] for r in records}) == 6
    dataset.begin_batch(reuse_history=True)
    # Next optimizer batch must rerender; no indefinite cache of old images.
    before = len(dataset.render_records)
    repeated = default_collate([dataset[3], dataset[5]])
    verify_consumed_images(repeated, dataset.render_records[before:])
    assert len(dataset.renderer.calls) == 12
    assert dataset.render_records[before]["render_id"] == 7
    torch.testing.assert_close(batch["images"], repeated["images"])


def test_coalescing_never_trusts_state_id_alone(dataset):
    dataset.begin_batch(reuse_history=True)
    source = dataset.episodes[0][0]
    row = dataset.rows[2]
    dataset._image(source, row)
    # A bad external ID must not permit returning pixels for a different pose/seed.
    dataset._image(source, {**row, "qpos": [99, 0]})
    dataset._image(source, {**row, "index": 3})
    assert len(dataset.renderer.calls) == 3
    assert not any(r["reused_in_batch"] for r in dataset.render_records)


def test_provenance_observes_actual_forward_entity_not_module_forward_hook():
    from so101.control_model.live_rust_input import observe_entity_forward, tensor_hash
    class Model:
        calls = 0
        def forward_entity(self, images, label):
            self.calls += 1
            assert images[0] is image  # no hidden image replacement/copy in observer
            return label
    model = Model()
    image = torch.ones(2, 3, 4, 5)
    original = model.forward_entity
    boundary = {}
    with observe_entity_forward(model, boundary):
        assert model.forward_entity([image], 42) == 42
    assert model.forward_entity == original and model.calls == 1
    assert boundary["forward_image_sha256"] == [tensor_hash(image)]
    assert boundary["model_input_boundary"] == "policy.model.forward_entity"
    assert boundary["forward_image_devices"] == ["cpu"]
    with pytest.raises(RuntimeError):
        with observe_entity_forward(model, {}):
            raise RuntimeError("early stop")
    assert model.forward_entity == original
