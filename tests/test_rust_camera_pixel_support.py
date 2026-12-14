"""Read-only public RGB-D support; no hidden object-pose or dynamics query."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from so101.rust_camera_pixel_support import SUPPORT_SCHEMA, pixel_support, validate_support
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


def support_fixture(root):
    image, depth = root/'test-image', root/'test-depth'
    image.write_bytes(b'unit-only-hash-input-not-real-RGB')
    depth.write_bytes(b'unit-only-depth-hash-input')
    metadata = dict(tick=100, wrist=image.name, wrist_sha256=digest(image), depth=depth.name)
    metadata_path = root/'observation-000.json'
    metadata_path.write_text(json.dumps(metadata))
    command = root/'command-001'/'command.json'
    command.parent.mkdir()
    command.write_text(json.dumps(dict(destination_world_m=[0., 0., 0.])))
    support = dict(schema=SUPPORT_SCHEMA, source_frame='observation-000', native_tick=100,
        source_metadata_sha256=digest(metadata_path), source_wrist_sha256=digest(image), depth_sha256=digest(depth),
        frozen_destination_command=dict(path=str(command), sha256=digest(command)))
    path = root/'support.json'
    path.write_text(json.dumps(support))
    return path, support


@pytest.mark.parametrize('name,error', [('observation-000.json', 'metadata'), ('test-depth', 'depth'),
                                      ('test-image', 'wrist image'), ('command-001/command.json', 'destination command')])
def test_v2_rechecks_every_current_input_before_use(tmp_path, name, error):
    path, _ = support_fixture(tmp_path)
    assert validate_support(tmp_path, path, 'observation-000', 100)['schema'] == SUPPORT_SCHEMA
    (tmp_path/name).write_bytes(b'after-support-creation mutation')
    with pytest.raises(ValueError, match=error):
        validate_support(tmp_path, path, 'observation-000', 100)


@pytest.mark.parametrize('missing', ['source_metadata_sha256', 'source_wrist_sha256', 'depth_sha256',
                                     'frozen_destination_command'])
def test_v2_missing_full_pin_fails_closed(tmp_path, missing):
    path, support = support_fixture(tmp_path)
    del support[missing]
    path.write_text(json.dumps(support))
    with pytest.raises(ValueError, match='missing required full pins'):
        validate_support(tmp_path, path, 'observation-000', 100)


def test_v1_is_historical_only_and_never_rewritten(tmp_path):
    path, support = support_fixture(tmp_path)
    support['schema'] = 'lm-selected-rgbd-action-support-v1'
    path.write_text(json.dumps(support))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='legacy pixel support is historical only'):
        validate_support(tmp_path, path, 'observation-000', 100)
    assert path.read_bytes() == before


def test_valid_old_command_same_frame_is_rejected_before_intent(tmp_path, monkeypatch):
    from so101 import rust_camera_teacher as teacher

    path, support = support_fixture(tmp_path)
    old = tmp_path/'command-000'/'command.json'
    old.parent.mkdir()
    old.write_text(json.dumps(dict(command=dict(command_id='old-place', phrase='place'), destination_world_m=[.1, 0., 0.])))
    (old.parent/'qualification.json').write_text('{}')
    # These are genuine fresh frame/input hashes; ONLY the destination command is wrong.
    support['frozen_destination_command'] = dict(path=str(old), sha256=digest(old))
    path.write_text(json.dumps(support))
    monkeypatch.setattr(teacher, '_load', lambda _: ({}, [], SimpleNamespace(tick=100), None, None))
    with pytest.raises(ValueError, match='CURRENT open command'):
        teacher.act(tmp_path, 'observation-000', 'hold', dict(selected_rgbd_support=path.name), 'unit test only')
    assert not list(tmp_path.glob('decision-*'))
    assert not (tmp_path/'teacher-events.jsonl').exists()


def test_ambiguous_open_commands_are_not_guessed(tmp_path):
    path, _ = support_fixture(tmp_path)
    other = tmp_path/'command-002'/'command.json'
    other.parent.mkdir()
    other.write_text('{}')
    with pytest.raises(ValueError, match='CURRENT open command'):
        validate_support(tmp_path, path, 'observation-000', 100)


def test_teacher_rejects_stale_pixel_support_before_decision_or_motion(tmp_path, monkeypatch):
    from so101 import rust_camera_teacher as teacher

    path, support = support_fixture(tmp_path)
    support['source_frame'] = 'observation-old'
    path.write_text(json.dumps(support))
    world = SimpleNamespace(tick=100)
    monkeypatch.setattr(teacher, '_load', lambda _: ({}, [], world, None, None))
    with pytest.raises(ValueError, match='freshly inspected state'):
        teacher.act(tmp_path, 'observation-000', 'hold',
            dict(selected_rgbd_support=path.name), 'unit test only')
    assert not list(tmp_path.glob('decision-*'))
    assert not (tmp_path/'teacher-events.jsonl').exists()
