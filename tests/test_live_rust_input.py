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
