"""native_pile_scene: default-off merge flag keeps per-cell output; scenes compile for FK."""
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from so101.catalog_curved_cells import append_native_catalog_body
from so101.native_pile_scene import build_arm_pile_scene

DATA = Path(os.environ.get("LEGO_DATA_ROOT", "/no-lego-data"))
PILE = DATA/"lego-canonical/piles-rust-v7-065rc1/pile_0009"
BASE = DATA/"outputs/rust-lm-behavior-v2/seed-101/model.xml"
needs_data = pytest.mark.skipif(not (PILE.exists() and BASE.exists()), reason="real pile/base scene not on this host")


def assets():
    packet = json.loads((DATA/"outputs/rust-lm-behavior-v2/seed-101/render-repeatability-audit-v1/inputs.json").read_bytes())
    local = lambda r: DATA/r[len("/mnt/dockyard/lego-robot-data/"):]
    return {local(i["path"]).name: local(i["path"]).read_bytes() for i in packet["immutable_source_references"] if i["path"].endswith(".stl")}


@needs_data
def test_default_is_per_cell_and_byte_identical_to_manual_unmerged_build():
    xml, mapping, poses = build_arm_pile_scene(BASE.read_bytes(), PILE)
    explicit, _, _ = build_arm_pile_scene(BASE.read_bytes(), PILE, merge_cells=False)
    assert xml == explicit
    # Independent manual construction with the unmodified per-cell builder.
    root = ET.fromstring(BASE.read_bytes()); world, asset = root.find("worldbody"), root.find("asset")
    world.remove(world.find("body[@name='target_0']"))
    for m in list(asset):
        if m.get("name", "").startswith("target_0__"): asset.remove(m)
    pile = json.loads((PILE/"pile.json").read_bytes())
    for n, (step, pose) in enumerate(zip(pile["plan"], poses)):
        part = json.loads((PILE.parent/"pieces"/f"{step['part_id']}.json").read_bytes())
        append_native_catalog_body(world, asset, f"pile_{n:03d}", part, pose[:3], pose[3:])
    assert xml == ET.tostring(root)


@needs_data
@pytest.mark.parametrize("merge", [False, "all"])
def test_scene_compiles_with_complete_fk_mapping_and_noncontact_parts(merge):
    xml, mapping, poses = build_arm_pile_scene(BASE.read_bytes(), PILE, merge_cells=merge)
    model = mj.MjModel.from_xml_string(xml.decode(), assets=assets())
    m = json.loads(mapping)
    assert model.njnt == 6+len(m["body_names"]) and model.nq == 6+7*len(m["body_names"])
    pile_geoms = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("pile_")]
    assert pile_geoms and not model.geom_contype[pile_geoms].any() and not model.geom_conaffinity[pile_geoms].any()
    if merge == "all":
        assert len(pile_geoms) == len(m["body_names"])


@needs_data
def test_merge_flag_validated():
    with pytest.raises(ValueError):
        build_arm_pile_scene(BASE.read_bytes(), PILE, merge_cells=1)
