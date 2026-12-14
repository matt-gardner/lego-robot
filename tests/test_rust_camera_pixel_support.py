"""Read-only public RGB-D support; no hidden object-pose or dynamics query."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from so101.rust_camera_pixel_support import pixel_support
from so101.rust_demonstrations import digest


def test_actual_pixel_support_matches_frozen_destination_without_dynamics(tmp_path, monkeypatch):
    root = Path('/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2/seed-102')
    if not (root/'command-003/command.json').exists():
        pytest.skip('optional real held-object PLACE pixel fixture not mounted')
    import mujoco as mj

    def forbidden(*args, **kwargs):
        raise AssertionError('public pixel support must not advance dynamics')
    monkeypatch.setattr(mj, 'mj_step', forbidden)
    sources = [root/'observation-025.json', root/'observation-025-wrist-depth.npy', root/'command-003/command.json']
    before = {str(p): digest(p) for p in sources}
    result = pixel_support(root, 'observation-025', [340, 360], root/'command-003', tmp_path/'support.json')
    assert result['native_tick'] == 40400
    assert result['motor_action_chosen'] is False
    assert result['dynamics_advanced'] is False
    assert .01 < result['selected_visible_object_pixel_depth_m'] < .4
    assert 0. < result['destination_minus_selected_surface_world_m'][1] < .0256
    assert {str(p): digest(p) for p in sources} == before
    with pytest.raises(ValueError, match='valid pixel'):
        pixel_support(root, 'observation-025', [-1, 0], root/'command-003', tmp_path/'invalid.json')


def test_teacher_rejects_stale_pixel_support_before_decision_or_motion(tmp_path, monkeypatch):
    from so101 import rust_camera_teacher as teacher

    image = tmp_path/'test-image'
    image.write_bytes(b'unit-only-hash-input-not-real-RGB')
    metadata = dict(wrist=image.name, wrist_sha256=digest(image))
    (tmp_path/'observation-000.json').write_text(json.dumps(metadata))
    (tmp_path/'stale-support.json').write_text(json.dumps(dict(source_frame='observation-old', native_tick=0)))
    world = SimpleNamespace(tick=100)
    monkeypatch.setattr(teacher, '_load', lambda _: ({}, [], world, None, None))
    with pytest.raises(ValueError, match='freshly inspected state'):
        teacher.act(tmp_path, 'observation-000', 'hold',
            dict(selected_rgbd_support='stale-support.json'), 'unit test only')
    assert not list(tmp_path.glob('decision-*'))
    assert not (tmp_path/'teacher-events.jsonl').exists()
