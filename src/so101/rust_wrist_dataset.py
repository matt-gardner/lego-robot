"""Pinned derived-wrist consumption; original Rust dynamics/qualification unchanged."""
from __future__ import annotations

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from so101.rust_state_dataset import canonical, contained, digest, load_json, parse_json
from so101.rust_wrist_bridge import (verify_visual_twin, verify_compiled_twin, qpos_from_state,
                                     wrist_camera, verify_wrist_camera, project_world_point)


def local_data_path(path, data_root):
    """Explicit host relocation only; every relocated file must still match its hash."""
    path, root = Path(path), Path(data_root).resolve()
    prefix = Path("/mnt/dockyard/lego-robot-data")
    if path.is_relative_to(prefix):
        path = root/path.relative_to(prefix)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Foreign source path is not inside the explicit data root")
    return path.resolve()


def compile_visual(xml_path, assets):
    import mujoco as mj
    tree = ET.parse(xml_path)
    tree.find("compiler").set("meshdir", str(assets))
    return mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))


def verify_material_mapping(model, declared, profile):
    import mujoco as mj
    from so101.pathtrace_pile import linear_rgb
    if len(declared) != model.ngeom:
        raise ValueError("Material mapping population differs from compiled visual model")
    groups = mj.MjvOption().geomgroup
    for i, record in enumerate(declared):
        material = int(model.geom_matid[i])
        rgb = model.mat_rgba[material, :3] if material >= 0 else model.geom_rgba[i, :3]
        table = model.geom(i).name == "table"
        actual = {"geom_name": model.geom(i).name, "body_name": model.body(int(model.geom_bodyid[i])).name,
                  "group": int(model.geom_group[i]), "visible": bool(groups[model.geom_group[i]] and model.geom_rgba[i, 3] > 0),
                  "material_name": model.material(material).name if material >= 0 else None,
                  "rgba": model.geom_rgba[i].tolist(), "source_rgb": rgb.tolist(),
                  "effective_linear_rgb": profile["table_linear_rgb"] if table else linear_rgb(rgb).tolist(),
                  "bsdf": "roughplastic", "distribution": "ggx", "external_ior": 1.,
                  "internal_ior": profile["plastic_ior"],
                  "roughness": profile["table_roughness"] if table else profile["plastic_roughness"]}
        if canonical(actual) != canonical(record):
            raise ValueError(f"Declared material mapping differs from actual FrameRenderer appearance: geom{i}")
    return {"verified_material_geoms": model.ngeom, "material_and_visibility_mapping_exact": True}


class RustWristCorpus:
    def __init__(self, path, expected_sha256, physical, *, data_root, renderer_source, profile_source):
        self.path = Path(path).resolve(); self.root = self.path.parent
        if digest(self.path) != expected_sha256:
            raise ValueError("Derived wrist manifest SHA256 mismatch")
        self.sha256 = expected_sha256
        self.manifest = load_json(self.path)
        self.physical = physical
        m = self.manifest
        if (m["schema"] != "rust-demonstrations-wrist-labels-v1" or m["benchmark_only"] is not True
                or m["admitted"] is not False):
            raise ValueError("Only explicit unadmitted benchmark wrist derivatives supported")
        if m["physical_source_subset"]["sha256"] != physical.manifest_sha256:
            raise ValueError("Derived wrist physical source revision mismatch")
        if local_data_path(m["physical_source_subset"]["path"], data_root) != physical.path:
            raise ValueError("Derived wrist physical source location mismatch")
        for field in ("positive_sft_candidates", "source_family_split", "failed_attempts_for_evaluation_recovery",
                      "preflight_rejected_not_usable_tasks"):
            if canonical(m[field]) != canonical(physical.manifest[field]):
                raise ValueError(f"Derived wrist changed physical population/split: {field}")
        for field in ("quarantined_episode_ids", "exclusions"):
            if canonical(m.get(field, [] if field.endswith("ids") else {})) != canonical(physical.manifest.get(field, [] if field.endswith("ids") else {})):
                raise ValueError("Derived wrist changed quarantine/exclusion population")
        renderer = m["renderer"]
        if digest(renderer_source) != renderer["implementation_sha256"] or digest(profile_source) != renderer["source_sha256"]:
            raise ValueError("Actual renderer implementation/profile source hash mismatch")
        if hashlib.sha256(canonical(renderer["effective"]).encode()).hexdigest() != renderer["effective_sha256"]:
            raise ValueError("Effective render profile hash mismatch")
        profile = load_json(profile_source)
        profile.update(samples=64, threads=1, width=320, height=240)
        if canonical(profile) != canonical(renderer["effective"]) or renderer["intended_variant"] != "metal_ad_rgb":
            raise ValueError("Unsupported effective renderer settings; no hidden quality/camera tradeoff")
        self.profile, self.episodes = profile, {}
        if set(m["episodes"]) != set(physical.episodes):
            raise ValueError("Derived wrist missing original attempt population")
        self.audit = {"manifest_sha256": expected_sha256, "physical_source_sha256": physical.manifest_sha256,
                      "benchmark_only": True, "admitted": False, "episodes": {}}
        for episode_id, entry in m["episodes"].items():
            paths = {}
            for field in ("metadata", "labels", "visual_model"):
                info = entry[field]; p = contained(self.root, info["path"])
                if digest(p) != info["sha256"]:
                    raise ValueError(f"Derived wrist artifact changed: {episode_id}/{field}")
                paths[field] = p
            meta = load_json(paths["metadata"])
            original = physical.episodes[episode_id]["episode"]
            if (meta["episode_id"] != episode_id or meta["family_id"] != original["family_id"]
                    or meta["benchmark_only"] is not True or meta["admitted"] is not False):
                raise ValueError("Derived wrist identity/admission mismatch")
            for field in ("mapping", "task", "physics"):
                if canonical(meta[field]) != canonical(original[field]):
                    raise ValueError(f"Derived wrist changed physical metadata: {field}")
            for field, source_field in (("source_static_camera", "camera"), ("source_visual_mapping", "visual_mapping"), ("source_scene", "scene")):
                if canonical(meta[field]) != canonical(original[source_field]):
                    raise ValueError("Derived wrist erased/changed original visual provenance")
            if canonical(meta["renderer"]) != canonical(renderer):
                raise ValueError("Per-episode renderer differs from pinned manifest")
            for name, info in physical.manifest["artifacts"][episode_id].items():
                old = meta["physical_source_artifacts"][name]
                if (old["sha256"] != info["sha256"] or local_data_path(old["path"], data_root)
                        != contained(physical.root, info["path"])):
                    raise ValueError("Derived wrist substituted physical source artifact")
            original_xml = local_data_path(original["scene"]["xml_path"], data_root)
            if digest(original_xml) != original["scene"]["xml_sha256"]:
                raise ValueError("Original physics scene XML changed")
            pinned_assets = set()
            for asset in original["scene"]["assets"]:
                asset_path = local_data_path(asset["path"], data_root)
                if digest(asset_path) != asset["sha256"]:
                    raise ValueError("Actual compiled mesh asset changed")
                pinned_assets.add(asset_path)
            tree = ET.parse(original_xml)
            declared_meshdir = Path(tree.find("compiler").get("meshdir", "."))
            if not declared_meshdir.is_absolute():
                declared_meshdir = original_xml.parent/declared_meshdir
            asset_root = local_data_path(declared_meshdir, data_root)
            for element in tree.findall(".//asset/*"):
                filename = element.get("file")
                if filename and (asset_root/filename).resolve() not in pinned_assets:
                    raise ValueError("Compiled asset dependency is not hash-pinned in source scene")
            target = original["task"]["target_body_name"]
            xml_proof = verify_visual_twin(original_xml, paths["visual_model"], target)
            old_model = compile_visual(original_xml, asset_root)
            model = compile_visual(paths["visual_model"], asset_root)
            compiled_proof = verify_compiled_twin(old_model, model, target)
            material_proof = verify_material_mapping(model, meta["material_mapping"], self.profile)
            if {r["geom_name"] for r in xml_proof["changes"]} != {r["geom_name"] for r in meta["visual_only_changes"]}:
                raise ValueError("Declared visual changes differ from actual allowlisted delta")
            if meta["visual_model"]["sha256"] != entry["visual_model"]["sha256"]:
                raise ValueError("Per-episode visual model SHA disagrees")
            labels = [parse_json(line) for line in paths["labels"].read_text().splitlines()]
            self.episodes[episode_id] = {"metadata": meta, "model": model, "original_model": old_model,
                                         "labels": labels, "visual_path": paths["visual_model"]}
            # Failed attempts are source-audited, never presented as positive examples.
            if episode_id not in physical.rows:
                continue
            source_rows = physical.rows[episode_id]
            if len(labels) != len(source_rows):
                raise ValueError("Derived wrist label interval count mismatch")
            import mujoco as mj
            data = mj.MjData(model)
            target_id = model.body(target).id
            camera_delta = projection_delta = 0.
            for row, label in zip(source_rows, labels, strict=True):
                if label["index"] != row["index"] or label["phase"] != row["phase"]:
                    raise ValueError("Derived wrist interval identity mismatch")
                for moment in ("pre", "post"):
                    state, view = row[moment], label[moment]
                    if view["tick"] != state["tick"] or view["time_s"] != state["time_s"]:
                        raise ValueError("Derived wrist observation clock mismatch")
                    data.qpos[:] = qpos_from_state(state, original["mapping"], model.nq)
                    data.qvel[:] = 0
                    mj.mj_forward(model, data)  # Visual FK ONLY; never mj_step.
                    actual = wrist_camera(model, data)
                    comparison = verify_wrist_camera(view["camera"], actual)
                    camera_delta = max(camera_delta, comparison["max_abs_delta"])
                    for key, value in meta["camera_contract"].items():
                        # Merge static declaration with independently measured dynamic pose,
                        # then verify through the same complete strict calibration checker.
                        declared = dict(actual); declared[key] = value
                        verify_wrist_camera(declared, actual)
                    point = data.xpos[target_id]
                    projected = project_world_point(point, actual)
                    if projected["center_valid"] != view["center_valid"]:
                        raise ValueError("Derived wrist target projection validity mismatch")
                    if view["visibility"] != "not_established_without_live_segmentation":
                        raise ValueError("FK cannot establish target pixel visibility")
                    np.testing.assert_allclose(point, view["target_body_origin_world_m"], atol=1e-12, rtol=0)
                    np.testing.assert_allclose(data.xipos[target_id], view["target_com_world_m"], atol=1e-12, rtol=0)
                    expected_xyz = np.asarray(view["target_camera_xyz_m"])
                    error = float(np.max(np.abs(np.asarray(projected["camera_xyz_right_up_back_m"])-expected_xyz)))
                    projection_delta = max(projection_delta, error)
                    np.testing.assert_allclose(projected["camera_xyz_right_up_back_m"], expected_xyz, atol=1e-12, rtol=0)
                    if projected["center_valid"]:
                        np.testing.assert_allclose(projected["center_uv_normalized"], view["center_uv_normalized"], atol=1e-12, rtol=0)
                        np.testing.assert_allclose(projected["depth_m"], view["depth_m"], atol=1e-12, rtol=0)
            self.audit["episodes"][episode_id] = {"intervals": len(labels), "view_states": 2*len(labels),
                "max_calibration_delta": camera_delta, "max_target_camera_xyz_delta_m": projection_delta,
                "xml_visibility_delta": xml_proof, "compiled_twin": compiled_proof, "material_proof": material_proof,
                "segmentation_visibility": "NOT YET CHECKED; must measure target pixels at consumption",
                "native_dynamics": "recorded source0.3 only; no new local stepping/reset equivalence claimed"}
