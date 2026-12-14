"""CPU calibration/visual twin guards; actual dataset segmentation audited separately."""
import copy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from so101.rust_wrist_bridge import (verify_visual_twin, verify_compiled_twin, wrist_camera,
    verify_wrist_camera, project_world_point, camera_point_from_calibration)


@pytest.fixture
def twin(tmp_path):
    source = '<mujoco><worldbody><geom name="table" type="plane" size="1 1 .01"/><body name="camera_mount"><camera name="wrist_cam" pos="0 -.3 .4" xyaxes="1 0 0 0 .8 .6" fovy="61"/></body><body name="target" pos="0 0 .03"><freejoint/><geom name="target_cell" type="box" size=".02 .02 .02" group="3" rgba=".2 .7 .3 1"/></body></worldbody></mujoco>'
    original, derived = tmp_path/"original.xml", tmp_path/"visual.xml"
    original.write_text(source)
    derived.write_text(source.replace('group="3"', 'group="2"'))
    return original, derived


def test_only_explicit_target_visibility_group_may_change(twin):
    original, derived = twin
    result = verify_visual_twin(original, derived, "target")
    assert len(result["changes"]) == 1
    first, second = mj.MjModel.from_xml_path(str(original)), mj.MjModel.from_xml_path(str(derived))
    assert verify_compiled_twin(first, second, "target")["target_visible_group_changes"] == [1]
    for key, value in (("rgba", ".3 .7 .3 1"), ("size", ".03 .02 .02"), ("contype", "0")):
        tree = ET.parse(derived)
        tree.find('.//geom[@name="target_cell"]').set(key, value)
        tree.write(derived)
        with pytest.raises(ValueError, match="hidden in visual group"):
            verify_visual_twin(original, derived, "target")
        derived.write_text(original.read_text().replace('group="3"', 'group="2"'))
    tree = ET.parse(derived); tree.find('.//geom[@name="table"]').set("group", "2"); tree.write(derived)
    with pytest.raises(ValueError, match="Non-allowlisted"):
        verify_visual_twin(original, derived, "target")


def test_actual_wrist_projection_roundtrip_uses_declared_intrinsics_not_fixed61(twin):
    model = mj.MjModel.from_xml_path(str(twin[1])); data = mj.MjData(model); mj.mj_forward(model, data)
    for fovy in (61., 52.):
        model.cam_fovy[0] = fovy
        camera = wrist_camera(model, data)
        projection = project_world_point(data.xpos[model.body("target").id], camera)
        assert projection["center_valid"]
        xyz = camera_point_from_calibration(projection["center_uv_normalized"], projection["depth_m"], camera)
        np.testing.assert_allclose(xyz, projection["camera_xyz_right_up_back_m"], atol=1e-12, rtol=0)
        assert verify_wrist_camera(camera, camera)["max_abs_delta"] == 0


@pytest.mark.parametrize("field,value", [("width", 640), ("height", 480), ("fovy_deg", 45.),
    ("camera_name", "static_camera"), ("width", True), ("crop", "center_crop"), ("distortion", "radial")])
def test_wrist_static_fov_resolution_and_image_pipeline_mismatches_fail(twin, field, value):
    model = mj.MjModel.from_xml_path(str(twin[1])); data = mj.MjData(model); mj.mj_forward(model, data)
    actual = wrist_camera(model, data); recorded = copy.deepcopy(actual); recorded[field] = value
    with pytest.raises(ValueError):
        verify_wrist_camera(recorded, actual)


def test_wrist_numeric_equivalence_keeps_original_hash_and_reports_field(twin):
    model = mj.MjModel.from_xml_path(str(twin[1])); data = mj.MjData(model); mj.mj_forward(model, data)
    actual = wrist_camera(model, data); recorded = copy.deepcopy(actual)
    recorded["intrinsic_matrix"][0][0] = float(np.nextafter(actual["intrinsic_matrix"][0][0], np.inf))
    result = verify_wrist_camera(recorded, actual)
    assert 0 < result["max_abs_delta"] <= 1e-12
    assert result["recorded_camera_canonical_sha256"] != result["actual_camera_canonical_sha256"]
    recorded["local_position_m"][0] += .001
    with pytest.raises(ValueError, match="exceeds1e-12"):
        verify_wrist_camera(recorded, actual)


def test_gl_label_phase_barrier_rejects_late_render_callbacks():
    from types import SimpleNamespace
    from so101.control_model.rust_hold_input import close_gl_phase
    sim = SimpleNamespace(renderer=SimpleNamespace(render=lambda: "would render"),
                          _segmentation_image=lambda: "would segment")
    close_gl_phase(sim)
    assert sim._gl_label_phase_closed
    for callback in (sim.renderer.render, sim._segmentation_image):
        with pytest.raises(RuntimeError, match="interleaved GL/Metal not validated"):
            callback()


def test_gl_activation_restores_context_and_offscreen_framebuffer(monkeypatch):
    from types import SimpleNamespace
    from so101.control_model import rust_hold_input
    calls = []
    renderer = SimpleNamespace(_gl_context=SimpleNamespace(make_current=lambda: calls.append("current")),
                               _mjr_context="owned-offscreen")
    monkeypatch.setattr(mj, "mjr_setBuffer", lambda buffer, context: calls.append((buffer, context)))
    rust_hold_input.activate_gl(renderer)
    assert calls == ["current", (mj.mjtFramebuffer.mjFB_OFFSCREEN, "owned-offscreen")]


def test_hold_dataset_uses_actual_calibration_and_terminal_post_not_dummy_action(monkeypatch):
    from types import SimpleNamespace
    import torch
    from so101.control_model.rust_hold_input import WristHoldDataset
    monkeypatch.setattr("so101.pathtrace_recordings.restore_pose", lambda *a: None)
    focal = 240/(2*np.tan(np.deg2rad(52.)/2))
    camera = {"width": 320, "height": 240, "intrinsic_matrix": [[focal, 0, 160.], [0, focal, 120.], [0, 0, 1.]]}
    rows = [dict(index=i, qpos=[i], state_id=f"rust{i}", physics_time_s=i*.1, camera=camera,
        state=[float(i)]*6, action=[float(i+10)]*6, command_roles=["object"],
        command_boxes=[[.6 if i<5 else .7, .4, .1, .1, 0]], command_visibility=[1],
        command_depth_m=[.2], command_depth_valid=[1], command_center_valid=[1]) for i in range(6)]
    renderer = SimpleNamespace(render=lambda *a: np.zeros((2, 3, 3), dtype=np.uint8))
    data = SimpleNamespace(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3))
    norm = {"state_mean": [0]*6, "state_std": [1]*6, "action_mean": [0]*6, "action_std": [1]*6}
    dataset = WristHoldDataset(rows, renderer, None, data, 50, norm)
    value = dataset[4]
    assert len(dataset) == 5
    assert not value["action_is_pad"][0] and value["action_is_pad"][1:].all()
    assert float(value["future_box"][0, 0, 0]) == pytest.approx(.7)  # actual terminal post label
    expected = camera_point_from_calibration([.6, .4], .2, camera)
    np.testing.assert_allclose(value["entity_camera_position"][0], expected, atol=1e-8, rtol=0)
    from so101.control_model.command import camera_point_from_projection
    assert np.linalg.norm(expected-camera_point_from_projection(.6, .4, .2)) > .001
    torch.testing.assert_close(value["actions"][0], torch.full((6,), 14.))


def test_exact_input_preview_is_from_batch_not_separate_sensor_render(monkeypatch, tmp_path):
    import importlib
    from pathlib import Path
    import torch
    from so101.control_model.live_rust_input import tensor_hash
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    entrypoint = importlib.import_module("train_rust_hold_imitation")
    byte_image = torch.arange(18, dtype=torch.uint8).reshape(3, 2, 3)
    images = byte_image.float()[None, None]/255
    result = entrypoint.persist_batch_preview({"images": images},
        [{"render_id": 9, "state_id": "recorded-rust-state"}], tmp_path/"exact.png")
    assert result["actual_image_tensor_sha256"] == tensor_hash(images[0, 0])
    assert result["render_id"] == 9 and (tmp_path/"exact.png").is_file()
