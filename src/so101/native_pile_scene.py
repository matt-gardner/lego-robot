"""Arm + settled pile scene builder for the live render provider (native contact).

Builds MJCF bytes, an FK mapping and the pile's body poses from:
- a base SO-101 scene XML that contains a single catalog target body ``target_0``
  (e.g. outputs/rust-lm-behavior-v2/seed-101/model.xml), which is removed;
- a settled pile JSON and its immutable catalog; no drop recording is needed.

Parts are appended with so101.catalog_curved_cells.append_native_catalog_body, so all
part geoms are contype=0 (contact is owned by the native engine). ``merge_cells``
is an explicit opt-in and defaults to False, giving the per-cell geometry; pass
``"all"`` for one appearance mesh per part (render-speed path; adoption for
policy/collection requires coordinator review).
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from so101.catalog_curved_cells import append_native_catalog_body
from so101.pile_state import load_pile

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LINKS = ["shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1"]


def build_arm_pile_scene(base_xml: bytes, pile_dir: Path, *, merge_cells=False, centre_xy=None):
    """Return (xml_bytes, mapping_json_bytes, body_poses[N,7]) for the final settled pile.

    The pile is translated in xy so its part-origin centroid sits at ``centre_xy``
    (default: the removed target_0 position); z and orientations are unchanged.
    """
    if not (type(merge_cells) is bool or merge_cells == "all"):
        raise ValueError("merge_cells must be False, True or 'all'")
    pile = load_pile(pile_dir)
    root = ET.fromstring(base_xml)
    world, asset = root.find("worldbody"), root.find("asset")
    target = world.find("body[@name='target_0']")
    if target is None:
        raise ValueError("base scene has no target_0 body")
    target_xy = np.array([float(v) for v in target.get("pos").split()[:2]])
    world.remove(target)
    for mesh in list(asset):
        if mesh.get("name", "").startswith("target_0__"):
            asset.remove(mesh)
    centre = target_xy if centre_xy is None else np.asarray(centre_xy, float)
    poses = pile.poses.copy()
    poses[:, :2] += centre - poses[:, :2].mean(0)
    names = []
    for n, (part, pose) in enumerate(zip(pile.parts, poses, strict=True)):
        name = f"pile_{n:03d}"
        append_native_catalog_body(world, asset, name, part, pose[:3], pose[3:], merge_cells=merge_cells)
        names.append(name)
    mapping = dict(body_names=names, body_ids=list(range(1, len(names)+1)), joint_names=JOINTS, link_names=LINKS,
                   qpos_offsets=[6+7*n for n in range(len(names))], static_body_id=0)
    return (ET.tostring(root), json.dumps(mapping, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
            poses)
