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


def test_actual_wrist_render_segmentation_and_ray_reprojection_when_requested():
    import os
    location = os.environ.get("LEGO_RUST_WRIST_REVISION")
    if not location:
        pytest.skip("set LEGO_RUST_WRIST_REVISION and software EGL environment for tiny render checks")
    import mujoco as mj
    from so101.rust_wrist_labels import apply_state, unproject_pixel
    from so101.rust_demonstrations import write_new, digest
    root = Path(location)
    manifest = json.loads((root/"manifest.json").read_text())
    results = []
    for identifier in manifest["positive_sft_candidates"]["train"] + manifest["positive_sft_candidates"]["validation"]:
        entry = manifest["episodes"][identifier]
        metadata = json.loads((root/entry["metadata"]["path"]).read_text())
        physical = json.loads(Path(metadata["physical_source_artifacts"]["episode.json"]["path"]).read_text())
        states = [json.loads(line) for line in Path(metadata["physical_source_artifacts"]["frames.jsonl"]["path"]).read_text().splitlines()]
        labels = [json.loads(line) for line in (root/entry["labels"]["path"]).read_text().splitlines()]
        row = labels[74]["post"]
        counts = []
        for path in (Path(physical["scene"]["xml_path"]), root/entry["visual_model"]["path"]):
            model = mj.MjModel.from_xml_path(str(path)); data = mj.MjData(model)
            model.vis.quality.offsamples = 0
            apply_state(model, data, states[74]["post"], physical["mapping"])
            renderer = mj.Renderer(model, height=240, width=320)
            try:
                renderer.enable_segmentation_rendering()
                renderer.update_scene(data, camera="wrist_cam")
                segmentation = renderer.render()
                target = model.body(physical["task"]["target_body_name"]).id
                geoms = np.flatnonzero(model.geom_bodyid == target)
                mask = np.isin(segmentation[:, :, 0], geoms) & (segmentation[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM))
                counts.append(int(mask.sum()))
                if len(counts) == 1:
                    assert not mask.any(), "original group3 target should be hidden in this historical fixture"
                    continue
                assert mask.any(), "derived group2 target must have actual rendered segmentation pixels"
                ys, xs = np.nonzero(mask)
                box = row["unoccluded_projected_bbox_xyxy_px"]
                assert box[0]-1 <= xs.min() <= xs.max() <= box[2]+1
                assert box[1]-1 <= ys.min() <= ys.max() <= box[3]+1
                # Independent *rendered pixel* -> calibrated ray -> actual nearest
                # mesh identity, not merely an algebraic projection roundtrip.
                groups = mj.MjvOption().geomgroup
                checked = 0
                for index in np.linspace(0, len(xs)-1, 16, dtype=int):
                    uv = [xs[index]+.5, ys[index]+.5]
                    point = unproject_pixel(row["camera"], uv, 1.)
                    direction = point-np.array(row["camera"]["position_m"])
                    direction /= np.linalg.norm(direction)
                    hit = np.array([-1], dtype=np.int32)
                    # Match the renderer's optical near plane; camera housing
                    # closer than it is intentionally clipped from the image.
                    origin = unproject_pixel(row["camera"], uv, row["camera"]["near_clip_m"])
                    distance = mj.mj_ray(model, data, origin, direction, groups, 1, -1, hit)
                    assert distance > 0 and hit[0] in geoms, (uv, hit[0])
                    checked += 1
                results.append({"episode_id": identifier, "frame_index": 74, "state": "post",
                    "original_hidden_target_pixels": counts[0], "derived_target_pixels": counts[1],
                    "rendered_bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                    "fk_unoccluded_bbox_xyxy": box, "calibrated_ray_identity_checks": checked,
                    "actual_camera": "wrist_cam", "film": [320, 240], "fovy_deg": row["camera"]["fovy_deg"]})
            finally:
                renderer.close()
    report_path = os.environ.get("LEGO_RUST_WRIST_RENDER_REPORT")
    if report_path:
        write_new(Path(report_path), {"schema": "rust-wrist-render-reprojection-v1", "manifest_sha256": digest(root/"manifest.json"),
            "renderer": "MuJoCo software EGL segmentation, not Mitsuba appearance certification", "dynamics_advanced": False,
            "results": results})
