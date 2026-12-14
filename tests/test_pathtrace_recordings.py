from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.pathtrace_recordings import (
    MAXIMUM_NEAR_CLIP_M, FrameRenderer, cad_render_xml, eligible, near_clip, restore_pose, visible_geoms,
)


def test_date_selection_uses_pacific_midnight_not_utc_date():
    cutoff = datetime(2026, 11, 8, 8, tzinfo=timezone.utc)
    assert not eligible({"generated_at": "2026-11-08T07:59:59+00:00"}, cutoff)
    assert eligible({"generated_at": "2026-11-08T00:00:00-08:00"}, cutoff)
    with pytest.raises(ValueError, match="generated_at"):
        eligible({}, cutoff)
    with pytest.raises(ValueError, match="time zones"):
        eligible({"generated_at": "2026-11-08T12:00:00"}, cutoff)


@pytest.mark.parametrize("available, expected", [
    (["scalar_rgb", "llvm_ad_rgb", "cuda_ad_rgb"], "cuda_ad_rgb"),
    (["scalar_rgb", "llvm_ad_rgb", "metal_ad_rgb"], "metal_ad_rgb"),
    (["scalar_rgb", "llvm_ad_rgb"], None),
])
def test_gpu_variant_uses_the_gpu_backend_the_build_provides(monkeypatch, available, expected):
    monkeypatch.setitem(sys.modules, "mitsuba", type("M", (), {"variants": staticmethod(lambda: available)}))
    if expected is None:
        with pytest.raises(RuntimeError, match="No GPU Mitsuba variant"):
            FrameRenderer.gpu_variant()
    else:
        assert FrameRenderer.gpu_variant() == expected


def test_cad_restore_changes_only_visual_jaws():
    xml = """<mujoco><worldbody>
    <body name="gripper">
      <geom class="visual" material="wrist_roll_follower_so101_v1_material" mesh="sleeve"/>
      <geom name="contact" type="box" size=".01 .01 .01"/>
    </body>
    <body name="moving_jaw_so101_v1">
      <geom class="visual" material="moving_jaw_so101_v1_material" mesh="moving_sleeve"/>
    </body></worldbody></mujoco>"""
    original = xml.replace('mesh="sleeve"', 'mesh="cad" pos=".1 0 0"').replace(
        'mesh="moving_sleeve"', 'mesh="moving_cad"',
    )
    result = ET.fromstring(cad_render_xml(xml, original))
    assert result.find(".//body[@name='gripper']/geom").get("mesh") == "cad"
    assert result.find(".//geom[@name='contact']").attrib == ET.fromstring(xml).find(
        ".//geom[@name='contact']",
    ).attrib


def test_pose_restoration_preserves_saved_objects_without_simulation():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".01"/>'
        '</body></worldbody></mujoco>',
    )
    data = mujoco.MjData(model)
    pose = [.2, .3, .04, 1, 0, 0, 0]
    restore_pose(model, data, {"qpos": pose})
    np.testing.assert_array_equal(data.qpos, pose)
    np.testing.assert_allclose(data.xpos[1], pose[:3])
    assert data.time == 0
    with pytest.raises(ValueError, match="pose"):
        restore_pose(model, data, {"qpos": pose[:-1]})


def test_render_geometry_excludes_all_hidden_collision_groups():
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="sphere" size=".01" group="2"/>'
        '<geom type="sphere" size=".01" group="3"/>'
        '<geom type="sphere" size=".01" group="4" rgba="1 0 0 1"/>'
        '</worldbody></mujoco>',
    )
    assert visible_geoms(model) == [0]


@pytest.mark.parametrize("variant", ["llvm_ad_rgb", "metal_ad_rgb", "cuda_ad_rgb"])
def test_reused_mesh_render_matches_rebuild_after_motion_and_material_changes(variant):
    mi = pytest.importorskip("mitsuba")
    if variant not in mi.variants():
        pytest.skip(f"{variant} is not installed")
    try:
        mi.set_variant(variant)
    except ImportError as error:
        pytest.skip(str(error))
    model = mujoco.MjModel.from_xml_string("""
    <mujoco><asset><mesh name="piece" vertex="
      -.08 -.08 -.08 .08 -.08 -.08 .08 .08 -.08 -.08 .08 -.08
      -.08 -.08 .08 .08 -.08 .08 .08 .08 .08 -.08 .08 .08"/></asset>
      <worldbody><camera name="wrist_cam" pos="0 0 1"/>
        <geom name="table" type="plane" size="1 1 .01"/>
        <body name="piece" pos="0 0 .12">
          <geom name="piece" type="mesh" mesh="piece" rgba=".7 .2 .1 1"/>
        </body>
        <body name="primitives" pos="-.3 0 .12">
          <geom type="box" size=".04 .04 .04"/>
          <geom type="sphere" pos="0 .12 0" size=".04"/>
          <geom type="cylinder" pos="0 -.12 0" size=".04 .04"/>
        </body></worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    profile = json.loads(DEFAULT_PROFILE.read_bytes())
    profile.update(samples=1, threads=1)
    reference = FrameRenderer(model, profile, variant=variant)
    cached = FrameRenderer(model, profile, variant=variant, reuse_meshes=True)
    geom = model.geom("piece").id
    mesh_object = None
    previous = None
    previous_scene = None
    for frame in range(5):
        if frame:
            model.body("piece").pos[0] += .08
            model.body("primitives").pos[0] += .03
            model.body("primitives").quat[:] = [.98, .1, .1, .1]
            model.cam_pos[0, 0] += .01
            model.geom("piece").rgba[:3] = [.1, .7, .2]
            profile["plastic_roughness"] = .1
            profile["plastic_ior"] = 1.6
        if frame >= 3:
            model.geom("piece").rgba[3] = 0 if frame == 3 else 1
            model.geom_size[model.geom_bodyid == model.body("primitives").id] *= 1.1
            model.cam_fovy[0] += 3
            profile["environment_radiance"] *= 1.1
        reference.visible = cached.visible = visible_geoms(model)
        mujoco.mj_forward(model, data)
        expected = reference.render(data, frame)
        actual = cached.render(data, frame)
        error = np.mean((actual.astype(float) - expected.astype(float)) ** 2)
        assert error == 0 or 10 * np.log10(255**2 / error) >= 95
        scene = cached.scene
        assert scene is not None
        if previous_scene is not None:
            if frame < 3:
                assert scene is previous_scene
            else:
                assert scene is not previous_scene
        if mesh_object is not None:
            assert cached.mesh_objects[geom][0] is mesh_object
            assert not np.array_equal(actual, previous)
        mesh_object = cached.mesh_objects[geom][0]
        previous = actual
        previous_scene = scene
        cached.render(data, frame)
        assert cached.scene is scene
    assert reference.mesh_objects == {}


def test_near_clip_caps_parked_body_extent_but_keeps_workspace_value():
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    model.vis.map.znear = .01
    model.stat.extent = 1.375
    assert near_clip(model) == pytest.approx(.01375)
    model.stat.extent = 89.3
    assert near_clip(model) == MAXIMUM_NEAR_CLIP_M


@pytest.mark.skipif(not os.environ.get("SO101_TEST_PATHTRACE_PILE"),
                    reason="requires an immutable native pile fixture and Metal")
def test_metal_native_pile_reuse_preserves_appearance():
    mi = pytest.importorskip("mitsuba")
    if "metal_ad_rgb" not in mi.variants():
        pytest.skip("Metal is not installed")
    root = Path(os.environ["SO101_TEST_PATHTRACE_PILE"])
    model = mujoco.MjModel.from_binary_path(str(root / "model.mjb"))
    data = mujoco.MjData(model)
    pose = np.asarray(json.loads((root / "integration_state.json").read_text())["qpos"])
    pose[:5] = [.134, -1.650, 1.154, 1.335, -2.134]
    profile = json.loads(DEFAULT_PROFILE.read_text())
    profile.update(samples=64, threads=1)
    reference = FrameRenderer(model, profile, variant="metal_ad_rgb")
    cached = FrameRenderer(model, profile, variant="metal_ad_rgb", reuse_meshes=True)
    for frame in range(3):
        shifted = pose.copy()
        shifted[0] += frame * .003
        restore_pose(model, data, {"qpos": shifted.tolist()})
        expected, actual = reference.render(data, frame), cached.render(data, frame)
        error = np.mean((expected.astype(float) - actual.astype(float)) ** 2)
        # Metal's Float32 transforms differ slightly from NumPy's Float64 arithmetic.
        assert error == 0 or 10 * np.log10(255**2 / error) >= 60
