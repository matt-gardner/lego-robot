"""Deterministic learned-input boundary checks; not a renderer qualification."""
import numpy as np
import pytest
import torch

from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.simulation_dataset import EntityTrajectoryDataset


class FakeWrist:
    def __init__(self):
        self.calls, self.private = [], .5

    def prepare(self, source, episode, rows, index, end):
        for row in rows[index:end + 1]:
            row.update(amodal_features=[[.4, .6, .1, .01, .02]], amodal_valid=[1.], command_visibility=[1.], command_boxes=[[.12, .88, .1, .01, .02]],
                       command_depth_m=[self.private], command_depth_valid=[1.], command_center_valid=[1.])

    def __call__(self, source, row):
        self.calls.append(row['source_frame'])
        return np.full((240, 320, 3), row['source_frame'], np.uint8)


def test_one_current_image_and_private_depth_never_reach_the_actor(lego_data):
    lego_data.recording('a')
    view, _ = lego_data.view()
    wrist = FakeWrist()
    data = EntityTrajectoryDataset(view.root, 50, 4, wrist_rgb_provider=wrist, current_rgb_only=True)
    before = data[0]
    assert wrist.calls == [4] and tuple(before['images'].shape) == (1, 3, 240, 320)
    assert before['history_state'].shape == before['history_action'].shape == (4, 6)
    wrist.private = .9
    after = data[0]
    for key in ('images', 'entity_box', 'entity_visibility', 'entity_camera_position', 'entity_depth_m', 'entity_depth_valid', 'history_state', 'history_action', 'actions'):
        torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
    assert not after['entity_depth_m'].any() and not torch.equal(before['future_depth_m'], after['future_depth_m'])


def test_episode_indices_partition_only_eligible_starts(lego_data):
    lego_data.recording('a', frames=60)
    lego_data.recording('b', frames=66)
    view, _ = lego_data.view()
    data = EntityTrajectoryDataset(view.root, 50, 4, wrist_rgb_provider=object(), current_rgb_only=True)
    assert sorted(map(len, data.episode_sample_indices)) == [5, 11]
    assert [i for group in data.episode_sample_indices for i in group] == list(range(len(data)))


def test_dense_folder_without_a_view_is_rejected(tmp_path):
    (tmp_path / 'collection.json').write_text('{"kind": "dense-wrist-entity-v1", "successful_episodes": []}')
    with pytest.raises(ValueError, match='only through an SFT view'):
        EntityTrajectoryDataset(tmp_path, 50, 4, wrist_rgb_provider=object(), current_rgb_only=True)
