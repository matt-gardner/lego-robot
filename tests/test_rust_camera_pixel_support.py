"""Read-only public RGB-D support; no hidden object-pose or dynamics query."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from so101.rust_camera_pixel_support import SUPPORT_SCHEMA, pixel_support, validate_support
from so101.rust_demonstrations import digest
from so101.rust_wrist_labels import unproject_pixel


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


def test_v3_uses_actual_raster_center_on_oblique_plane(tmp_path):
    angle = .4
    camera = dict(width=4, height=4, intrinsic_matrix=[[100., 0., 2.], [0., 100., 2.], [0., 0., 1.]],
        position_m=[0., 0., .2], right=[1., 0., 0.],
        up=[0., math.cos(angle), -math.sin(angle)], forward=[0., -math.sin(angle), -math.cos(angle)])
    depth = np.empty((4, 4))
    for y in range(4):
        for x in range(4):
            ray = unproject_pixel(camera, [x+.5, y+.5], 1.)-camera['position_m']
            depth[y, x] = -.2/ray[2]
    np.save(tmp_path/'depth.npy', depth)
    image = tmp_path/'unit-image'
    image.write_bytes(b'unit-only-plane-fixture-not-a-collected-image')
    metadata = dict(tick=0, time_s=0., camera=camera, wrist=image.name,
                    wrist_sha256=digest(image), depth='depth.npy')
    (tmp_path/'observation-000.json').write_text(json.dumps(metadata))
    folder = tmp_path/'command-001'
    folder.mkdir()
    destination = [.1, .2, 0.]
    (folder/'command.json').write_text(json.dumps(dict(destination_world_m=destination)))
    output = tmp_path/'center-support.json'
    result = pixel_support(tmp_path, 'observation-000', [1, 2], folder, output)
    assert result['sample_center_uv_px'] == [1.5, 2.5]
    actual_point = np.asarray(destination)-result['destination_minus_selected_surface_world_m']
    assert actual_point[2] == pytest.approx(0., abs=1e-14)
    old_edge_point = unproject_pixel(camera, [1, 2], depth[2, 1])
    assert abs(old_edge_point[2]) > .0001  # This control would fail the old integer-as-UV implementation.
    assert validate_support(tmp_path, output, 'observation-000', 0)['schema'] == SUPPORT_SCHEMA


def test_actual_public_table_center_control_without_target_pose(tmp_path):
    root = Path('/mnt/dockyard/lego-robot-data/outputs/rust-lm-behavior-v2/seed-102')
    if not (root/'command-003/command.json').exists():
        pytest.skip('optional real public raster/depth fixture not mounted')
    import mujoco as mj
    from so101.rust_behavior_collection import table_plane

    result = pixel_support(root, 'observation-025', [500, 180], root/'command-003', tmp_path/'table.json')
    command = json.loads((root/'command-003/command.json').read_text())
    metadata = json.loads((root/'observation-025.json').read_text())
    model = mj.MjModel.from_xml_path(str(root/'model.xml'))
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    plane = table_plane(model, data)
    normal, origin = np.asarray(plane['normal_world']), np.asarray(plane['position_m'])
    point = np.asarray(command['destination_world_m'])-result['destination_minus_selected_surface_world_m']
    old = unproject_pixel(metadata['camera'], [500, 180], result['selected_visible_object_pixel_depth_m'])
    assert abs(float((point-origin)@normal)) < 1e-7
    assert abs(float((old-origin)@normal)) > 1e-5


def support_fixture(root):
    image, depth = root/'test-image', root/'test-depth'
    image.write_bytes(b'unit-only-hash-input-not-real-RGB')
    depth.write_bytes(b'unit-only-depth-hash-input')
    metadata = dict(tick=100, wrist=image.name, wrist_sha256=digest(image), depth=depth.name,
                    camera=dict(width=640, height=480))
    metadata_path = root/'observation-000.json'
    metadata_path.write_text(json.dumps(metadata))
    command = root/'command-001'/'command.json'
    command.parent.mkdir()
    command.write_text(json.dumps(dict(destination_world_m=[0., 0., 0.])))
    support = dict(schema=SUPPORT_SCHEMA, source_frame='observation-000', native_tick=100,
        selected_visible_object_pixel_xy=[20, 30], sample_center_uv_px=[20.5, 30.5],
        source_metadata_sha256=digest(metadata_path), source_wrist_sha256=digest(image), depth_sha256=digest(depth),
        frozen_destination_command=dict(path=str(command), sha256=digest(command)))
    path = root/'support.json'
    path.write_text(json.dumps(support))
    return path, support


@pytest.mark.parametrize('name,error', [('observation-000.json', 'metadata'), ('test-depth', 'depth'),
                                      ('test-image', 'wrist image'), ('command-001/command.json', 'destination command')])
def test_v3_rechecks_every_current_input_before_use(tmp_path, name, error):
    path, _ = support_fixture(tmp_path)
    assert validate_support(tmp_path, path, 'observation-000', 100)['schema'] == SUPPORT_SCHEMA
    (tmp_path/name).write_bytes(b'after-support-creation mutation')
    with pytest.raises(ValueError, match=error):
        validate_support(tmp_path, path, 'observation-000', 100)


@pytest.mark.parametrize('missing', ['source_metadata_sha256', 'source_wrist_sha256', 'depth_sha256',
                                     'frozen_destination_command', 'selected_visible_object_pixel_xy',
                                     'sample_center_uv_px'])
def test_v3_missing_full_pin_fails_closed(tmp_path, missing):
    path, support = support_fixture(tmp_path)
    del support[missing]
    path.write_text(json.dumps(support))
    with pytest.raises(ValueError, match='missing required full pins'):
        validate_support(tmp_path, path, 'observation-000', 100)


@pytest.mark.parametrize('legacy', ['lm-selected-rgbd-action-support-v1', 'lm-selected-rgbd-action-support-v2'])
def test_legacy_is_historical_only_and_never_rewritten(tmp_path, legacy):
    path, support = support_fixture(tmp_path)
    support['schema'] = legacy
    path.write_text(json.dumps(support))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='legacy pixel support is historical only'):
        validate_support(tmp_path, path, 'observation-000', 100)
    assert path.read_bytes() == before


def test_v3_rejects_edge_coordinates_disguised_as_pixel_centers(tmp_path):
    path, support = support_fixture(tmp_path)
    support['sample_center_uv_px'] = support['selected_visible_object_pixel_xy']
    path.write_text(json.dumps(support))
    with pytest.raises(ValueError, match='actual pixel-center UV'):
        validate_support(tmp_path, path, 'observation-000', 100)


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
