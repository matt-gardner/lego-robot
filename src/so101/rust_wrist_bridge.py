"""Explicit wrist-view bridge over recorded Rust states, never new dynamics.

Physical qualification remains attached to its original hash-pinned episode.
A derived visual twin may change ONLY declared target rendering groups. Actual
renderer visibility must still be measured with segmentation, not FK boxes.
"""
from __future__ import annotations

import math
import hashlib

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from so101.rust_state_dataset import camera_equivalence, canonical, CAMERA_FIELDS


def verify_visual_twin(original_xml, visual_xml, target_name):
    """Allowlist ONLY target geom group3→2; reject every other XML change."""
    original, derived = ET.parse(original_xml).getroot(), ET.parse(visual_xml).getroot()
    changes = []
    def compare(first, second, path, body=None):
        if first.tag != second.tag or len(first) != len(second):
            raise ValueError(f"Visual twin structure changed: {path}")
        if first.tag == "body":
            body = first.get("name")
        if (first.text or "").strip() != (second.text or "").strip():
            raise ValueError(f"Visual twin text changed: {path}")
        a, b = dict(first.attrib), dict(second.attrib)
        if a != b:
            if not (first.tag == "geom" and body == target_name
                    and a.get("group") == "3" and b.get("group") == "2"):
                raise ValueError(f"Non-allowlisted visual twin change: {path}")
            a.pop("group"); b.pop("group")
            if a != b:
                raise ValueError(f"Geometry/appearance/contact change hidden in visual group update: {path}")
            changes.append({"path": path, "geom_name": first.get("name"), "from_group": 3, "to_group": 2})
        for i, (child, twin) in enumerate(zip(first, second, strict=True)):
            compare(child, twin, f"{path}/{child.tag}[{i}]", body)
    compare(original, derived, "mujoco")
    if not changes:
        raise ValueError("Expected explicit target-group visual revision, not an implicit identical XML alias")
    return {"only_target_render_group_changed": True, "changes": changes,
            "geometry_transforms_colors_inertia_contact_flags_unchanged": True,
            "appearance_scope": "verified solid-cell representation, NOT original CAD photoreal identity"}


def verify_compiled_twin(original, derived, target_name):
    """Independent same-host compiled arrays must match except target geom groups."""
    for key in ("nq", "nv", "nbody", "ngeom", "njnt", "nu"):
        if getattr(original, key) != getattr(derived, key):
            raise ValueError(f"Compiled visual twin dimension differs: {key}")
    fields = ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_bodyid",
              "geom_contype", "geom_conaffinity", "geom_friction", "geom_solref", "geom_solimp",
              "body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat",
              "jnt_range", "jnt_pos", "jnt_axis", "jnt_type", "jnt_qposadr", "jnt_bodyid",
              "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")
    for field in fields:
        if not np.array_equal(getattr(original, field), getattr(derived, field)):
            raise ValueError(f"Compiled physical/appearance field differs: {field}")
    changed = np.flatnonzero(original.geom_group != derived.geom_group)
    if not len(changed):
        raise ValueError("Compiled visual twin has no target visibility delta")
    target = original.body(target_name).id
    if (not np.all(original.geom_bodyid[changed] == target) or not np.all(original.geom_group[changed] == 3)
            or not np.all(derived.geom_group[changed] == 2)):
        raise ValueError("Compiled visual groups changed outside the target allowlist")
    return {"compiled_fields_exact": list(fields), "target_visible_group_changes": changed.tolist()}


def qpos_from_state(state, mapping, nq):
    offsets = mapping["qpos_offsets"]
    if max(offsets)+7 != nq:
        raise ValueError("Recorded state mapping and visual model nq differ")
    qpos = np.zeros(nq, dtype=np.float64)
    qpos[:6] = state["joint_positions_rad"]
    for offset, pose in zip(offsets, state["body_poses_xyz_wxyz"], strict=True):
        qpos[offset:offset+7] = pose
    return qpos


def wrist_camera(model, data, *, width=320, height=240):
    """Actual FrameRenderer camera; no static-camera or FOV61 substitution."""
    if (width, height) != (320, 240):
        raise ValueError("Current FrameRenderer contract is wrist_cam320x240")
    camera = model.camera("wrist_cam").id
    rotation = data.cam_xmat[camera].reshape(3, 3)
    fovy = float(model.cam_fovy[camera])
    focal = height/(2*math.tan(math.radians(fovy)/2))
    return {"camera_name": "wrist_cam", "kind": "pinhole", "width": width, "height": height,
            "position_m": data.cam_xpos[camera].tolist(), "right": rotation[:, 0].tolist(),
            "up": rotation[:, 1].tolist(), "forward": (-rotation[:, 2]).tolist(),
            "fovy_deg": fovy, "intrinsic_matrix": [[focal, 0., width/2], [0., focal, height/2], [0., 0., 1.]],
            "pixel_convention": "continuous UV from top-left; u right, v down; pixel centers at i+0.5,j+0.5",
            "camera_body_name": model.body(int(model.cam_bodyid[camera])).name,
            "camera_coordinate_convention": "OpenGL: +X right, +Y up, +Z back; optical forward is -Z",
            "crop": "none", "distortion": "none", "fov_axis": "y",
            "local_position_m": model.cam_pos[camera].tolist(),
            "local_quaternion_wxyz": model.cam_quat[camera].tolist(),
            "near_clip_m": min(float(model.vis.map.znear*model.stat.extent), .02),
            "far_clip_m": float(model.vis.map.zfar*model.stat.extent)}


def camera_point_from_calibration(center_uv_normalized, depth_m, camera):
    """Pixel/depth→production OpenGL camera xyz (right, UP, BACK), actual intrinsics."""
    center = np.asarray(center_uv_normalized, dtype=np.float64)
    matrix = np.asarray(camera["intrinsic_matrix"], dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all() or not np.isfinite(depth_m) or depth_m <= 0:
        raise ValueError("Finite projected center and positive depth required")
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0
            or matrix[0, 1] != 0 or matrix[1, 0] != 0 or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError("Unsupported camera intrinsic matrix")
    pixels = center*np.asarray([camera["width"], camera["height"]])
    return np.asarray([(pixels[0]-matrix[0, 2])*depth_m/matrix[0, 0],
                       -(pixels[1]-matrix[1, 2])*depth_m/matrix[1, 1], -depth_m], dtype=np.float64)


def project_world_point(world_point, camera):
    delta = np.asarray(world_point)-camera["position_m"]
    xyz = np.asarray([np.dot(delta, camera["right"]), np.dot(delta, camera["up"]), -np.dot(delta, camera["forward"])])
    depth = float(-xyz[2])
    if not np.isfinite(xyz).all() or depth <= 0:
        return {"center_valid": False, "depth_m": depth, "camera_xyz_right_up_back_m": xyz.tolist()}
    k = np.asarray(camera["intrinsic_matrix"])
    pixels = np.asarray([k[0, 0]*xyz[0]/depth+k[0, 2], -k[1, 1]*xyz[1]/depth+k[1, 2]])
    normalized = pixels/[camera["width"], camera["height"]]
    np.testing.assert_allclose(camera_point_from_calibration(normalized, depth, camera), xyz, atol=1e-12, rtol=0)
    return {"center_valid": True, "depth_m": depth, "camera_xyz_right_up_back_m": xyz.tolist(),
            "target_center_uv_px": pixels.tolist(), "center_uv_normalized": normalized.tolist()}


def verify_wrist_camera(recorded, actual):
    extra_float_units = {"near_clip_m": "metre", "far_clip_m": "metre",
                         "local_position_m": "metre", "local_quaternion_wxyz": "dimensionless"}
    expected_extras = {"camera_name", "camera_body_name", "camera_coordinate_convention", "crop",
                       "distortion", "fov_axis", *extra_float_units}
    if (type(recorded) is not dict or set(recorded) != set(actual)
            or set(recorded) != CAMERA_FIELDS | expected_extras):
        raise ValueError("Wrist camera contract keys differ")
    if recorded["camera_name"] != "wrist_cam" or actual["camera_name"] != "wrist_cam":
        raise ValueError("Expected actual wrist camera, not static calibration")
    if recorded["width"] != 320 or recorded["height"] != 240:
        raise ValueError("Current FrameRenderer wrist resolution must be320x240")
    evidence = camera_equivalence({k:v for k,v in recorded.items() if k in CAMERA_FIELDS},
                                  {k:v for k,v in actual.items() if k in CAMERA_FIELDS})
    def compare(first, second, path, key):
        if type(first) is not type(second):
            raise ValueError(f"Wrist camera contract type differs: {path}")
        if type(first) is float:
            if key not in extra_float_units or not np.isfinite(first) or not np.isfinite(second):
                raise ValueError(f"Unsupported/nonfinite extra calibration field: {path}")
            delta = abs(first-second)
            if delta > 1e-12:
                raise ValueError(f"Wrist camera contract change exceeds1e-12: {path}")
            if delta:
                evidence["changed_fields"].append({"field": path, "abs_delta": delta, "units": extra_float_units[key]})
        elif type(first) is list:
            if len(first) != len(second):
                raise ValueError(f"Wrist camera list length differs: {path}")
            for i, (a, b) in enumerate(zip(first, second, strict=True)):
                compare(a, b, f"{path}[{i}]", key)
        elif type(first) is not str or first != second:
            raise ValueError(f"Wrist camera exact string contract differs: {path}")
    for key in expected_extras:
        compare(recorded[key], actual[key], f"camera.{key}", key)
    evidence.update(max_abs_delta=max((c["abs_delta"] for c in evidence["changed_fields"]), default=0.),
                    recorded_camera_canonical_sha256=hashlib.sha256(canonical(recorded).encode()).hexdigest(),
                    actual_camera_canonical_sha256=hashlib.sha256(canonical(actual).encode()).hexdigest())
    evidence["tolerance_scope"].update(extra_float_units)
    return evidence
