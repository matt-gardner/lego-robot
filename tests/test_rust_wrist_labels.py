"""CPU calibration/FK/visual-identity checks, not fake segmentation visibility."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from so101.rust_wrist_labels import (calibration, derive_visual_xml, verify_visual_only,
    verify_camera_contract, project_world, unproject_pixel, effective_profile, state_labels)


def test_contract_rejects_static_fov_resolution_camera_mismatch():
    import mujoco as mj
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="wrist_cam" fovy="61"/></worldbody></mujoco>')
    original = calibration(model)
    verify_camera_contract(original, deepcopy(original))
    for field, value in (("width", 640), ("height", 480), ("fovy_deg", 45.),
                         ("camera_name", "static_overview"), ("kind", "orthographic")):
        changed = deepcopy(original); changed[field] = value
        with pytest.raises(ValueError, match="camera contract mismatch"):
            verify_camera_contract(changed, original)
    changed = deepcopy(original)
    changed["intrinsic_matrix"][0][0] = np.nextafter(changed["intrinsic_matrix"][0][0], np.inf)
    verify_camera_contract(changed, original)  # 1 ULP is roundoff, not a camera change.


def test_actual_mjcf_fov_not_assumed_61():
    import mujoco as mj
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><camera name="wrist_cam" fovy="47"/></worldbody></mujoco>')
    contract = calibration(model)
    assert contract["fovy_deg"] == 47.
    assert contract["intrinsic_matrix"][0][0] == pytest.approx(120/np.tan(np.deg2rad(47)/2))


def test_project_backproject_and_opengl_sign_conventions():
    camera = {"position_m": [1., 2., 3.], "right": [0., 1., 0.], "up": [0., 0., 1.],
              "forward": [-1., 0., 0.], "intrinsic_matrix": [[200., 0, 160.], [0, 200., 120.], [0, 0, 1.]]}
    points = [[0., 2., 3.], [0., 2.2, 3.1], [-1., 1.8, 2.9]]
    xyz, uv, depth = project_world(camera, points)
    assert np.allclose(xyz[0], [0., 0., -1.])
    assert np.allclose(uv[0], [160., 120.])
    assert uv[1, 0] > 160 and uv[1, 1] < 120
    for index, point in enumerate(points):
        assert np.allclose(unproject_pixel(camera, uv[index], depth[index]), point, rtol=0, atol=1e-14)


def test_only_allowlisted_visibility_group_changes():
    xml = '<mujoco><worldbody><body name="target"><geom name="target__solid_0" group="3" contype="1" conaffinity="1" rgba="1 0 0 1"/></body></worldbody></mujoco>'
    twin, changes = derive_visual_xml(xml, "target")
    assert changes == [{"geom_name": "target__solid_0", "from_group": 3, "to_group": 2,
                        "reason": "FrameRenderer default visibility excludes group 3; appearance-only twin"}]
    verify_visual_only(xml, twin, changes)
    for bad in (twin.replace('contype="1"', 'contype="0"'), twin.replace('rgba="1 0 0 1"', 'rgba="0 1 0 1"')):
        with pytest.raises(ValueError, match="more than declared"):
            verify_visual_only(xml, bad, changes)
    already_visible, changes = derive_visual_xml(twin, "target")
    assert not changes  # Correct future producers do not need a repair.
    verify_visual_only(twin, already_visible, changes)


def test_material_profile_matches_renderer_declared_values():
    result = effective_profile()
    assert result["effective"]["samples"] == 64
    assert result["effective"]["threads"] == 1
    assert result["effective"]["width"] == 320 and result["effective"]["height"] == 240
    assert result["source_sha256"] == "0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79"
    assert result["implementation_sha256"] == "e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8"


def test_actual_tape_wrist_fk_and_exact_visual_identity_when_requested(monkeypatch):
    import os
    location = os.environ.get("LEGO_RUST_DEMO_EPISODE")
    if not location:
        pytest.skip("set LEGO_RUST_DEMO_EPISODE for actual wrist/FK integration")
    import mujoco as mj
    folder = Path(location)
    episode = json.loads((folder/"episode.json").read_text())
    source_xml = Path(episode["scene"]["xml_path"]).read_text()
    twin, changes = derive_visual_xml(source_xml, episode["task"]["target_body_name"])
    verify_visual_only(source_xml, twin, changes)
    source, model = mj.MjModel.from_xml_string(source_xml), mj.MjModel.from_xml_string(twin)
    # Full appearance delta does not alter any geometry transform, material/color,
    # mass/inertia, contact flags, body/joint/camera mapping or timestep.
    for field in ("body_pos", "body_quat", "body_mass", "body_ipos", "body_iquat", "body_inertia",
                  "geom_pos", "geom_quat", "geom_size", "geom_rgba", "geom_matid", "mat_rgba",
                  "geom_contype", "geom_conaffinity", "geom_friction", "geom_bodyid", "mesh_vert", "mesh_face",
                  "cam_pos", "cam_quat", "cam_fovy", "jnt_qposadr", "jnt_range", "actuator_gainprm"):
        assert np.array_equal(getattr(source, field), getattr(model, field)), field
    visible = mj.MjvOption().geomgroup
    target = model.body(episode["task"]["target_body_name"]).id
    target_geoms = np.flatnonzero(model.geom_bodyid == target)
    assert len(target_geoms) == 64
    assert not any(visible[source.geom_group[index]] for index in target_geoms)
    assert all(visible[model.geom_group[index]] for index in target_geoms)
    data = mj.MjData(model)
    def forbidden(*args, **kwargs):
        raise AssertionError("no dynamics are permitted during wrist derivation")
    monkeypatch.setattr(mj, "mj_step", forbidden)
    rows = [json.loads(line) for line in (folder/"frames.jsonl").read_text().splitlines()]
    for index in (0, 30, 60, 109):
        label = state_labels(model, data, rows[index]["post"], episode, calibration(model))
        assert label["camera"]["camera_name"] == "wrist_cam"
        assert label["camera"]["fovy_deg"] == 61.  # Verified fixture value, not global assumption.
        assert label["projection_roundtrip_error_m"] < 1e-12
        assert label["fk_link_max_error"] < 1e-7
        assert label["visibility"] == "not_established_without_live_segmentation"
        assert -label["target_camera_xyz_m"][2] == label["depth_m"]
