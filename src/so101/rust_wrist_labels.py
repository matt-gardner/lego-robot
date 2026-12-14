"""Immutable FK-only wrist view revisions of Rust state/action tapes.

No physics reset, dynamics step, qualification change, RGB generation or admission.
The original static-camera physical dataset remains untouched. Target cell groups
are changed in an explicitly hashed visual twin only, so FrameRenderer sees them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from so101.rust_demonstrations import canonical, digest, write_new

SCHEMA = "rust-demonstrations-wrist-labels-v1"
WIDTH, HEIGHT = 320, 240  # Actual FrameRenderer film dimensions, not profile defaults.


def require_hash(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise ValueError(f"artifact checksum mismatch: {path}")


def effective_profile() -> dict:
    path = Path(__file__).with_name("renderer_profiles") / "pile_pathtrace_v1.json"
    profile = json.loads(path.read_text())
    profile.update(samples=64, threads=1, width=WIDTH, height=HEIGHT)
    return {"source_path": str(path), "source_sha256": digest(path), "effective": profile,
            "effective_sha256": hashlib.sha256(canonical(profile).encode()).hexdigest(),
            "intended_variant": "metal_ad_rgb", "film_filter": "tent", "film_pixel_format": "rgb",
            "implementation_path": str(Path(__file__).with_name("pathtrace_recordings.py")),
            "implementation_sha256": digest(Path(__file__).with_name("pathtrace_recordings.py")),
            "dependency_sha256": {"pathtrace_pile.py": digest(Path(__file__).with_name("pathtrace_pile.py"))},
            "implementation": "FrameRenderer.render/_update_scene, wrist_cam, actual 320x240 film"}


def _text(values):
    return " ".join(format(float(value), ".17g") for value in values)


def derive_visual_xml(source_xml: str, target_name: str) -> tuple[str, list[dict]]:
    """Only target collision-cell group 3 -> visible group 2 is allowed."""
    tree = ET.fromstring(source_xml)
    body = tree.find(f".//body[@name='{target_name}']")
    if body is None:
        raise ValueError("missing requested visual target body")
    changes = []
    cell_count = 0
    for geom in body.findall("geom"):
        if "__solid_" not in geom.get("name", ""):
            continue
        cell_count += 1
        if geom.get("group") == "2":
            continue  # Correct future producer: already render-visible cells.
        if geom.get("group") != "3":
            raise ValueError("expected explicit source catalog cell group 2 or 3")
        changes.append({"geom_name": geom.get("name"), "from_group": 3, "to_group": 2,
                        "reason": "FrameRenderer default visibility excludes group 3; appearance-only twin"})
        geom.set("group", "2")
    if not cell_count:
        raise ValueError("no explicit target catalog cells")
    return ET.tostring(tree, encoding="unicode"), changes


def verify_visual_only(source_xml: str, derived_xml: str, changes: list[dict]) -> None:
    """Structural exactness, not a permissive image/geometry tolerance."""
    source, derived = ET.fromstring(source_xml), ET.fromstring(derived_xml)
    expected = {item["geom_name"]: item for item in changes}
    found = set()
    for geom in derived.findall(".//geom"):
        name = geom.get("name")
        if name in expected:
            item = expected[name]
            if geom.get("group") != str(item["to_group"]):
                raise ValueError("derived target visibility operation mismatch")
            geom.set("group", str(item["from_group"]))
            found.add(name)
    if found != set(expected) or ET.tostring(source) != ET.tostring(derived):
        raise ValueError("visual twin changes more than declared target groups")


def calibration(model) -> dict:
    camera = model.camera("wrist_cam").id
    fovy = float(model.cam_fovy[camera])
    if not 0 < fovy < 180:
        raise ValueError("invalid actual MJCF wrist field of view")
    focal = (HEIGHT/2) / math.tan(math.radians(fovy)/2)
    return {"camera_name": "wrist_cam", "kind": "pinhole", "width": WIDTH, "height": HEIGHT,
            "fovy_deg": fovy, "fov_axis": "y", "intrinsic_matrix":
            [[focal, 0., WIDTH/2], [0., focal, HEIGHT/2], [0., 0., 1.]],
            "local_position_m": model.cam_pos[camera].tolist(),
            "local_quaternion_wxyz": model.cam_quat[camera].tolist(),
            "camera_body_name": model.body(int(model.cam_bodyid[camera])).name,
            "near_clip_m": min(float(model.vis.map.znear*model.stat.extent), .02),
            "far_clip_m": float(model.vis.map.zfar*model.stat.extent),
            "pixel_convention": "continuous UV from top-left; u right, v down; pixel centers at i+0.5,j+0.5",
            "camera_coordinate_convention": "OpenGL: +X right, +Y up, +Z back; optical forward is -Z",
            "distortion": "none", "crop": "none"}


def verify_camera_contract(actual: dict, expected: dict) -> None:
    """Reject camera-kind, resolution and FOV changes; only float roundoff allowed."""
    import numpy as np
    for key in ("camera_name", "kind", "width", "height", "fov_axis", "distortion", "crop"):
        if actual.get(key) != expected.get(key):
            raise ValueError(f"camera contract mismatch: {key}")
    for key in ("fovy_deg", "intrinsic_matrix", "near_clip_m", "far_clip_m",
                "local_position_m", "local_quaternion_wxyz"):
        if key not in actual or key not in expected or not np.allclose(
                actual[key], expected[key], rtol=0., atol=1e-12):
            raise ValueError(f"camera contract mismatch: {key}")


def project_world(camera: dict, points):
    """Return OpenGL camera XYZ and continuous UV pixels from actual wrist pose."""
    import numpy as np
    relative = np.asarray(points, dtype=float)-camera["position_m"]
    xyz = np.stack((relative @ camera["right"], relative @ camera["up"],
                    -(relative @ camera["forward"])), axis=-1)
    depth = -xyz[..., 2]
    k = np.asarray(camera["intrinsic_matrix"])
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack((k[0, 0]*xyz[..., 0]/depth+k[0, 2],
                       -k[1, 1]*xyz[..., 1]/depth+k[1, 2]), axis=-1)
    return xyz, uv, depth


def unproject_pixel(camera: dict, uv, depth: float):
    import numpy as np
    k = np.asarray(camera["intrinsic_matrix"])
    x, y = (uv[0]-k[0, 2])/k[0, 0], -(uv[1]-k[1, 2])/k[1, 1]
    return (np.asarray(camera["position_m"])+depth*(x*np.asarray(camera["right"])
            + y*np.asarray(camera["up"])+np.asarray(camera["forward"])))


def material_mapping(model, profile: dict) -> list[dict]:
    import mujoco as mj
    from so101.pathtrace_pile import linear_rgb
    groups = mj.MjvOption().geomgroup
    mapping = []
    for index in range(model.ngeom):
        material = int(model.geom_matid[index])
        rgb = model.mat_rgba[material, :3] if material >= 0 else model.geom_rgba[index, :3]
        table = model.geom(index).name == "table"
        linear = linear_rgb(rgb).tolist()
        mapping.append({"geom_name": model.geom(index).name, "body_name": model.body(int(model.geom_bodyid[index])).name,
            "group": int(model.geom_group[index]), "visible": bool(groups[model.geom_group[index]] and model.geom_rgba[index, 3] > 0),
            "material_name": model.mat(material).name if material >= 0 else None,
            "rgba": model.geom_rgba[index].tolist(), "source_rgb": rgb.tolist(),
            "effective_linear_rgb": profile["table_linear_rgb"] if table else linear,
            "bsdf": "roughplastic", "distribution": "ggx", "external_ior": 1.,
            "internal_ior": profile["plastic_ior"],
            "roughness": profile["table_roughness"] if table else profile["plastic_roughness"]})
    return mapping


def apply_state(model, data, state: dict, mapping: dict) -> float:
    import mujoco as mj
    import numpy as np
    if len(mapping["body_names"]) != len(state["body_poses_xyz_wxyz"]):
        raise ValueError("state body population mismatch")
    if [model.joint(i).name for i in range(6)] != mapping["joint_names"]:
        raise ValueError("FK joint identity mismatch")
    data.qpos[:6] = state["joint_positions_rad"]
    for name, adr, pose in zip(mapping["body_names"], mapping["qpos_offsets"], state["body_poses_xyz_wxyz"], strict=True):
        body = model.body(name)
        if int(model.jnt_qposadr[int(model.body_jntadr[body.id])]) != adr:
            raise ValueError("FK body/qpos identity mismatch")
        data.qpos[adr:adr+7] = pose
    before = data.qpos.copy()
    mj.mj_kinematics(model, data)
    mj.mj_fwdPosition(model, data)
    if not np.array_equal(before, data.qpos):
        raise ValueError("FK changed recorded state")
    worst = 0.
    for name, pose in zip(mapping["link_names"], state["arm_poses_xyz_wxyz"], strict=True):
        body = model.body(name).id
        position_error = float(np.linalg.norm(data.xpos[body]-pose[:3]))
        quaternion_error = min(np.linalg.norm(data.xquat[body]-pose[3:]), np.linalg.norm(data.xquat[body]+pose[3:]))
        worst = max(worst, position_error, float(quaternion_error))
    if worst > 1e-7:
        raise ValueError(f"recorded Rust/FK link mismatch: {worst}")
    return worst


def state_labels(model, data, state: dict, episode: dict, contract: dict) -> dict:
    import numpy as np
    error = apply_state(model, data, state, episode["mapping"])
    index = model.camera("wrist_cam").id
    rotation = data.cam_xmat[index].reshape(3, 3)
    camera = {**contract, "position_m": data.cam_xpos[index].tolist(), "right": rotation[:, 0].tolist(),
              "up": rotation[:, 1].tolist(), "forward": (-rotation[:, 2]).tolist()}
    body = model.body(episode["task"]["target_body_name"]).id
    center = data.xpos[body]
    xyz, uv, depth = project_world(camera, center)
    depth = float(depth)
    finite = bool(np.isfinite(uv).all() and math.isfinite(depth) and depth > 0)
    center_uv = uv.tolist() if finite else None
    center_valid = finite and contract["near_clip_m"] <= depth <= contract["far_clip_m"] and 0 <= uv[0] < WIDTH and 0 <= uv[1] < HEIGHT
    roundtrip = float(np.linalg.norm(unproject_pixel(camera, uv, depth)-center)) if finite else None
    if finite and roundtrip > 1e-10:
        raise ValueError("wrist projection/backprojection disagreement")
    vertices = []
    for geom in np.flatnonzero(model.geom_bodyid == body):
        if model.geom_type[geom] == 7:  # mjGEOM_MESH: compiled explicit convex cell.
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            local = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
        elif model.geom_type[geom] == 6:  # mjGEOM_BOX: exact corners, not a proxy replacement.
            from so101.rust_demonstrations import catalog_cell_vertices
            local = catalog_cell_vertices({"kind": "box", "half_extents_m": model.geom_size[geom].tolist()})
        else:
            raise ValueError("wrist geometric bbox requires explicit target convex/box cells")
        vertices.extend((local @ data.geom_xmat[geom].reshape(3, 3).T+data.geom_xpos[geom]).tolist())
    _, projected, z = project_world(camera, vertices)
    box = clipped = None
    status = "near_or_far_plane_crossing_requires_live_segmentation"
    if len(vertices) and np.isfinite(projected).all() and np.all(z >= contract["near_clip_m"]) and np.all(z <= contract["far_clip_m"]):
        low, high = projected.min(0), projected.max(0)
        box = [float(low[0]), float(low[1]), float(high[0]), float(high[1])]
        clipped = [max(0., box[0]), max(0., box[1]), min(float(WIDTH), box[2]), min(float(HEIGHT), box[3])]
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            clipped = None
        status = "unoccluded_geometry_bound_only"
    return {"tick": state["tick"], "time_s": state["time_s"], "camera": camera,
            "target_body_id": episode["task"]["target_body_id"], "target_body_name": episode["task"]["target_body_name"],
            "target_body_origin_world_m": center.tolist(), "target_com_world_m": data.xipos[body].tolist(),
            "target_camera_xyz_m": xyz.tolist(), "target_camera_coordinate_convention": "OpenGL right/up/back",
            "center_uv_px": center_uv, "center_uv_normalized": (uv/[WIDTH, HEIGHT]).tolist() if finite else None,
            "depth_m": depth, "depth_convention": "optical forward depth = -OpenGL camera Z, not Euclidean range",
            "center_valid": bool(center_valid),
            "center_valid_scope": "finite geometric projection inside declared frustum only, NOT segmentation visibility",
            "visibility": "not_established_without_live_segmentation",
            "unoccluded_projected_bbox_xyxy_px": box, "image_clipped_geometry_bbox_xyxy_px": clipped,
            "bounds_status": status, "fk_link_max_error": error, "projection_roundtrip_error_m": roundtrip}


def derive_wrist_revision(source_root: Path, subset_path: Path, expected_subset_sha256: str, output: Path) -> dict:
    import mujoco as mj
    require_hash(subset_path, expected_subset_sha256)
    source = json.loads(subset_path.read_text())
    if not source["benchmark_only"] or source["admitted"]:
        raise ValueError("expected explicit benchmark-only source")
    output.mkdir(parents=True, exist_ok=False, mode=0o755)
    renderer = effective_profile()
    manifest = {"schema": SCHEMA, "benchmark_only": True, "admitted": False,
        "derivation": "FK-only actual wrist view; original static camera tapes and physical qualifications unchanged",
        "physical_source_subset": {"path": str(subset_path.resolve()), "sha256": expected_subset_sha256},
        "positive_sft_candidates": source["positive_sft_candidates"], "source_family_split": source["source_family_split"],
        "failed_attempts_for_evaluation_recovery": source["failed_attempts_for_evaluation_recovery"],
        "preflight_rejected_not_usable_tasks": source["preflight_rejected_not_usable_tasks"],
        "quarantined_episode_ids": source.get("quarantined_episode_ids", []), "exclusions": source.get("exclusions", {}),
        "producer_sha256": digest(Path(__file__)), "renderer": renderer, "episodes": {}}
    for identifier, artifacts in sorted(source["artifacts"].items()):
        # Preserve every attempt and exact denominator, not only positive labels.
        for entry in artifacts.values():
            require_hash(source_root/entry["path"], entry["sha256"])
        episode = json.loads((source_root/artifacts["episode.json"]["path"]).read_text())
        for entry in episode["scene"]["assets"]:
            require_hash(Path(entry["path"]), entry["sha256"])
        xml_path = Path(episode["scene"]["xml_path"])
        require_hash(xml_path, episode["scene"]["xml_sha256"])
        original_xml = xml_path.read_text()
        visual_xml, changes = derive_visual_xml(original_xml, episode["task"]["target_body_name"])
        verify_visual_only(original_xml, visual_xml, changes)
        folder = output / "episodes" / identifier
        folder.mkdir(parents=True, mode=0o755)
        visual_path = folder / "visual_model.xml"
        with visual_path.open("x") as stream:
            stream.write(visual_xml)
        visual_path.chmod(0o644)
        model = mj.MjModel.from_xml_string(visual_xml)
        data = mj.MjData(model)
        contract = calibration(model)
        materials = material_mapping(model, renderer["effective"])
        target_materials = [item for item in materials if item["body_name"] == episode["task"]["target_body_name"]]
        if not target_materials or not all(item["visible"] for item in target_materials):
            raise ValueError("derived visual target remains hidden")
        metadata = {"schema": SCHEMA, "episode_id": identifier, "family_id": episode["family_id"],
            "task": episode["task"], "benchmark_only": True, "admitted": False,
            "physical_source_artifacts": {name: {"path": str((source_root/item["path"]).resolve()), "sha256": item["sha256"]}
                                          for name, item in artifacts.items()},
            "physical_qualification": "unchanged source qualification; no new dynamics or admission",
            "physics": episode["physics"], "mapping": episode["mapping"],
            "source_static_camera": episode["camera"], "source_visual_mapping": episode["visual_mapping"],
            "source_scene": episode["scene"], "visual_only_changes": changes,
            "visual_model": {"path": "visual_model.xml", "sha256": digest(visual_path)},
            "camera_contract": contract, "renderer": renderer, "material_mapping": materials,
            "fk_compiler": {"name": "mujoco", "version": mj.__version__, "operation": "kinematics/fwdPosition ONLY"},
            "target_geometry": "same explicit compiled catalog cells, now visible; no CAD substitution",
            "label_scope": "FK body-origin center/depth and unoccluded geometry bounds, NOT segmentation/occlusion visibility"}
        write_new(folder / "episode.json", metadata)
        labels_path = folder / "labels.jsonl"
        count = 0
        with (source_root/artifacts["frames.jsonl"]["path"]).open() as source_frames, labels_path.open("x") as stream:
            for line in source_frames:
                row = json.loads(line)
                labels = {"index": row["index"], "phase": row["phase"],
                    "pre": state_labels(model, data, row["pre"], episode, contract),
                    "post": state_labels(model, data, row["post"], episode, contract)}
                stream.write(canonical(labels)+"\n")
                count += 1
        labels_path.chmod(0o644)
        manifest["episodes"][identifier] = {"metadata": {"path": str((folder/"episode.json").relative_to(output)), "sha256": digest(folder/"episode.json")},
            "labels": {"path": str(labels_path.relative_to(output)), "sha256": digest(labels_path)},
            "visual_model": {"path": str(visual_path.relative_to(output)), "sha256": digest(visual_path)},
            "family_id": episode["family_id"], "labelled_action_intervals": count}
    manifest["counts"] = {"episodes": len(manifest["episodes"]),
        "action_intervals": sum(item["labelled_action_intervals"] for item in manifest["episodes"].values()),
        "state_views": 2*sum(item["labelled_action_intervals"] for item in manifest["episodes"].values()),
        "positive_train": len(manifest["positive_sft_candidates"]["train"]),
        "positive_validation": len(manifest["positive_sft_candidates"]["validation"])}
    write_new(output/"manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--expected-subset-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = derive_wrist_revision(args.source_root, args.subset, args.expected_subset_sha256, args.output)
    print(json.dumps({"manifest": str(args.output/"manifest.json"), "sha256": digest(args.output/"manifest.json"),
                      "episodes": len(manifest["episodes"]), "positives": manifest["positive_sft_candidates"]}, indent=2))


if __name__ == "__main__":
    main()
