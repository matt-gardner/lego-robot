import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/render_pile_videos.py"
    spec = importlib.util.spec_from_file_location("render_pile_videos_rim", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_static_boxes_are_world_fixed_appearance_only_geoms():
    mod = module()
    root = ET.fromstring("<mujoco><worldbody/></mujoco>")
    walls = [{"pos": [0, 0.2, 0.0045], "half_size": [0.2, 0.0025, 0.0075], "name": "rim_n"},
             {"pos": [0.2, 0, 0.0045], "half_size": [0.0025, 0.2, 0.0075], "quat": [1, 0, 0, 0]}]
    mod.append_static_boxes(root.find("worldbody"), walls)
    geoms = root.findall("worldbody/geom")
    assert [g.get("name") for g in geoms] == ["rim_n", "static_box_1"]
    assert all(g.get("type") == "box" and g.get("contype") == "0" for g in geoms)
    assert geoms[0].get("size") == "0.2 0.0025 0.0075" and geoms[1].get("quat") == "1 0 0 0"


def test_pile_static_geometry_is_drawn_exactly_and_unknown_types_rejected():
    mod = module()
    import mujoco
    rim = [{"name": "rim_px", "type": "box", "pos": [0.3975, 0, 0.0045], "half_size": [0.0025, 0.4, 0.0075],
            "quat": [1, 0, 0, 0]},
           {"name": "rim_ny", "type": "box", "pos": [0, -0.3975, 0.0045], "half_size": [0.4, 0.0025, 0.0075],
            "quat": [1, 0, 0, 0]}]
    c, e = np.zeros(3), np.array([0, -0.3, 0.35])
    model = mujoco.MjModel.from_xml_string(mod.build_scene({"plan": [], "static_geometry": rim}, {}, c, e)[0])
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)]
    assert names == ["table", "rim_px", "rim_ny"]
    i = names.index("rim_px")
    assert model.geom_pos[i] == pytest.approx([0.3975, 0, 0.0045])
    assert model.geom_size[i] == pytest.approx([0.0025, 0.4, 0.0075])
    assert mod.build_scene({"plan": [], "static_geometry": []}, {}, c, e)[0] == mod.build_scene({"plan": []}, {}, c, e)[0]
    with pytest.raises(ValueError, match="unsupported static_geometry"):
        mod.build_scene({"plan": [], "static_geometry": [{"type": "mesh"}]}, {}, c, e)


def test_build_scene_without_rim_is_unchanged_and_with_rim_compiles():
    mod = module()
    import mujoco
    pile = {"plan": []}
    c, e = np.zeros(3), np.array([0, -0.3, 0.35])
    xml0, _ = mod.build_scene(pile, {}, c, e)
    assert "static_box" not in xml0 and "type=\"box\"" not in xml0
    xml1, _ = mod.build_scene(pile, {}, c, e, static_boxes=[{"pos": [0, 0, 0.005], "half_size": [0.1, 0.002, 0.0075]}])
    model = mujoco.MjModel.from_xml_string(xml1)
    assert model.ngeom == 2 and model.geom_type[1] == mujoco.mjtGeom.mjGEOM_BOX
    assert model.geom_size[1] == pytest.approx([0.1, 0.002, 0.0075])
