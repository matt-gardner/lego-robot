"""Prospective bounded qualification EXPERIMENT, never production adoption.

CPU-only mode freezes THREE actual VIEW states/one TRAIN family held out from
old renderer diagnostics only. Managed GPU mode uses balanced stock/packed
repeats, independent primary-ray geometry, source-material checks and explicit
wrong-camera/material/stale negatives. No old gate, quality or admission change.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
import torch

from so101.camera_geometry_audit import GeometryAudit
from so101.cloud_checkpoint import atomic_json
from so101.pathtrace_recordings import FrameRenderer, near_clip, restore_pose, visible_geoms
from so101.render_repeatability_audit import (EXPERIMENTAL_CEILINGS, ReferenceScene, image_metrics,
                                              pinhole_ray, primary_pixels, target_roi)
from check_guarded_perspective import check as camera_check

ROOT = Path(__file__).resolve().parents[1]
INPUT_SHA = "5554fdcb338ab6e52630fb5028dfe77a7febac48ca5afdca9f8c69d466fe94d0"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def tensor_hash(value):
    return hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()


def assign(model, data, state, mapping):
    assert len(state["joint_positions_rad"]) == 6
    assert [model.joint(i).name for i in range(6)] == mapping["joint_names"]
    data.qpos[:6] = state["joint_positions_rad"]
    covered = set(range(6))
    for name, address, pose in zip(mapping["body_names"], mapping["qpos_offsets"], state["body_poses_xyz_wxyz"], strict=True):
        body = model.body(name).id
        joint = int(model.body_jntadr[body])
        assert model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE and model.jnt_qposadr[joint] == address
        data.qpos[address:address+7] = pose
        covered.update(range(address, address+7))
    assert covered == set(range(model.nq))
    qpos = data.qpos.copy()
    restore_pose(model, data, {"qpos": qpos.tolist()})
    assert data.qpos.tobytes() == qpos.tobytes()
    return qpos


def prepare(args):
    root = args.data.resolve()
    pins = []
    def local(value):
        text = str(value)
        assert text.count("/lego-robot-data/") == 1
        path = (root / text.split("/lego-robot-data/", 1)[1]).resolve()
        assert path.is_relative_to(root)
        return path
    def pin(path, expected=None):
        actual = digest(path)
        if expected is not None:
            assert actual == expected, str(path)
        pins.append(dict(path=str(path), sha256=actual))
        return Path(path)
    source = pin(root / "outputs/rust-lm-behavior-v2/seed-101/render-repeatability-audit-v1/inputs.json", INPUT_SHA)
    inputs = json.loads(source.read_text())
    assert inputs["split"] == "train" and len(inputs["states"]) == 3
    frame_path = pin(source.with_name("frame-index-contract.json"))
    frame_contract = json.loads(frame_path.read_text())
    assert frame_contract["inputs_sha256"] == INPUT_SHA
    frames = {row["state_id"]: row for row in frame_contract["mapping"]}
    references = {}
    assets = {}
    for item in inputs["immutable_source_references"]:
        path = pin(local(item["path"]), item["sha256"])
        references[str(path)] = path
        if path.suffix.lower() == ".stl":
            assert path.name not in assets
            assets[path.name] = path.read_bytes()
    xml = pin(local(inputs["source_geometry_xml"]["path"]), inputs["source_geometry_xml"]["sha256"])
    assert len(assets) == 17
    model = mj.MjModel.from_xml_string(xml.read_text(), assets=assets)
    model.vis.quality.offsamples = 0
    data = mj.MjData(model)
    reference = GeometryAudit(80)
    profile_path = pin(root / "outputs/packed-perspective-render-v1/runtime-output/live_input_training.json")
    profile = json.loads(profile_path.read_text())["preflight"]["renderer_profile"]
    assert (profile["width"], profile["height"], profile["samples"], profile["max_depth"], profile["seed"]) == (320, 240, 64, 12, 1108)
    camera_id = model.camera("wrist_cam").id
    target_body = model.body(inputs["mapping"]["body_names"][0]).id
    states = []
    for source_state in inputs["states"]:
        state = source_state["state"]
        assert hashlib.sha256(canonical(state).encode()).hexdigest() == source_state["portable_state_sha256"]
        record_source = source_state["source"]
        path = pin(local(record_source["source_path"]), record_source["source_sha256"])
        with path.open() as stream:
            actual = next(json.loads(line) for i, line in enumerate(stream) if i == record_source["local_row"])
        assert actual[source_state["endpoint"]] == state
        qpos = assign(model, data, state, inputs["mapping"])
        independent = reference.forward(model, qpos)
        geometry_errors = []
        for poses, positions, matrices in ((independent["bodies"], data.xpos, data.xmat),
                                           (independent["geoms"], data.geom_xpos, data.geom_xmat),
                                           (independent["cameras"], data.cam_xpos, data.cam_xmat)):
            for pose, position, matrix in zip(poses, positions, matrices, strict=True):
                delta = tuple(a-b for a, b in zip(pose.position, reference.numbers(position)))
                geometry_errors.append(dict(translation_m=float(reference.norm(delta)),
                                            **reference.matrix_metrics(pose, matrix.reshape(3, 3))))
        maxima = {key: max(value[key] for value in geometry_errors) for key in geometry_errors[0]}
        # Experimental CPU geometry prerequisite, not a production tolerance.
        assert (maxima["translation_m"] < 1e-9 and maxima["rotation_angle_rad"] < 1e-8 and
                maxima["rotation_entry_max_abs"] < 1e-9 and maxima["orthogonality_max_abs"] < 1e-9)
        native_arm_errors = []
        for name, actual_pose in zip(inputs["mapping"]["link_names"], state["arm_poses_xyz_wxyz"], strict=True):
            pose = independent["bodies"][model.body(name).id]
            delta = tuple(a-b for a, b in zip(pose.position, reference.numbers(actual_pose[:3])))
            native_arm_errors.append(dict(link=name, translation_m=float(reference.norm(delta)),
                                          rotation_angle_rad=float(reference.relative_angle(pose, actual_pose[3:]))))
        assert all(r["translation_m"] < 1e-9 and r["rotation_angle_rad"] < 1e-8 for r in native_arm_errors)
        roi = target_roi(model, independent, target_body, camera_id, reference)
        pixels = primary_pixels(roi["xyxy"])
        scene = ReferenceScene(model, independent, profile, reference)
        camera = independent["cameras"][camera_id]
        expected = []
        for pixel in pixels:
            origin, direction = pinhole_ray(reference, camera, pixel, model.cam_fovy[camera_id])
            forward = reference.rotate(camera.quaternion, reference.numbers([0, 0, -1]))
            cosine = sum(float(forward[i])*direction[i] for i in range(3))
            hit = scene.intersect(origin, direction, near_clip(model)/cosine,
                                  float(model.vis.map.zfar*model.stat.extent)/cosine)
            expected.append(dict(pixel=list(pixel), camera_origin=origin.tolist(),
                                 near_origin=(origin+direction*(near_clip(model)/cosine)).tolist(),
                                 direction=direction.tolist(), **hit))
        assert any(hit["body_id"] == target_body for hit in expected), "Predeclared primary population missed target"
        frame = frames[source_state["state_id"]]
        assert frame["seed"] == 1108 + frame["frame_index"]
        states.append(dict(state_id=source_state["state_id"], frame_index=frame["frame_index"], seed=frame["seed"],
                           portable_state_sha256=source_state["portable_state_sha256"], qpos=qpos.tolist(),
                           qpos_sha256=hashlib.sha256(qpos.tobytes()).hexdigest(),
                           camera_sha256=hashlib.sha256(data.cam_xpos.tobytes()+data.cam_xmat.tobytes()).hexdigest(),
                           geometry_errors=maxima, source_native_arm_comparison=native_arm_errors,
                           native_arm_poses_are_comparison_only_not_reference_inputs=True, target_roi=roi, primary_rays=expected))
    build = json.loads((args.plugin_root / "build_identity.json").read_text())
    for name, expected in build["products"].items():
        pin(args.plugin_root / "plugins" / name, expected)
    mi_root = Path(importlib.util.find_spec("mitsuba").origin).parent
    dr_root = Path(importlib.util.find_spec("drjit").origin).parent
    pin(mi_root/"libmitsuba.dylib", build["wheel_core_sha256"])
    pin(mi_root/"plugins/perspective.dylib", build["installed_perspective_sha256"])
    for path in (mi_root/"plugins/hdrfilm.dylib", mi_root/"plugins/path.dylib", mi_root/"python/util.py",
                 dr_root/"libdrjit-core.dylib", dr_root/"libdrjit-extra.dylib",
                 Path(mj.__file__).parent/f"libmujoco.{mj.__version__}.dylib"):
        pin(path)
    source_files = [Path(__file__), ROOT/"src/so101/camera_geometry_audit.py", ROOT/"src/so101/render_repeatability_audit.py",
                    ROOT/"src/so101/pathtrace_recordings.py", ROOT/"src/so101/native/packed_perspective.cpp", ROOT/"scripts/check_guarded_perspective.py"]
    protocol = dict(schema="prospective-forward-RGB-repeatability-qualification-experiment-v1", status="frozen CPU protocol",
                    source_pins=pins, source_files={str(p.relative_to(ROOT)): digest(p) for p in source_files},
                    build_identity_sha256=digest(args.plugin_root/"build_identity.json"),
                    scene=dict(family_id=inputs["family_id"], split=inputs["split"], target_body_id=target_body,
                               source_physics_identity=inputs["physics_source"], local_native_dynamics_used=False),
                    scope="Three actual VIEW states/one originalTRAIN family held out ONLY from prior renderer benchmark. Not task-held-out or VAL.",
                    profile=profile, states=states, order=["stock_A0", "packed_B1", "packed_B2", "stock_A3"],
                    warmup_order=[0, 1, 2, 0], prepass_prime_state=2,
                    fresh_pathtrace_image_budget=27, primary_ray_count_per_image=18,
                    comparisons=["A3_vs_A0 stock repeat", "B1_vs_A0", "B2_vs_A3", "B2_vs_B1 packed repeat"],
                    experimental_ceiling=EXPERIMENTAL_CEILINGS,
                    image_rule="EVERY image AND fixed unoccluded targetROI must meet ALL ceilings; ANY violation falsifies this experiment, never drop a subset.",
                    primary_rule=dict(exact_geom_and_body_ids=True, direction_max_abs=2e-6, near_origin_max_abs_m=2e-6, world_hit_max_error_m=1e-5,
                                      material_parameters="Exact typedfloat32 source roughplastic RGB/alpha/eta for EVERY visible geom and caps; not only whole-image MSE."),
                    negative_controls=["FIRST actualcamera+x0.01m (no qpos change)", "FINAL targetsourceRGBA allblack", "FINAL actualtargetgeomworld_x+0.01m (no qpos change)", "FIRST freshRGB substituted only in diagnostic comparison for FINAL"],
                    unqualified_requirements=["Near-clip/occlusion/target-boundary adversarial populations not covered by these three states.",
                                              "Other tasks/families/seeds/platforms and model/optimizer boundary not qualified.",
                                              "Old projection warning cause and historical exact-label gate remain unresolved."],
                    adoption=False, historical_gates_changed=False,
                    runtime=dict(python=sys.version, numpy=np.__version__, mujoco=mj.__version__, mpmath=importlib.metadata.version("mpmath")))
    return model, data, protocol


def material_checks(renderer):
    model, profile = renderer.model, renderer.profile
    parameters = renderer.scene_parameters
    records = []
    for geom in renderer.visible:
        material = int(model.geom_matid[geom])
        rgb = model.mat_rgba[material, :3] if material >= 0 else model.geom_rgba[geom, :3]
        table = model.geom(geom).name == "table"
        expected_color = profile["table_linear_rgb"] if table else [float(v)/12.92 if float(v) <= .04045 else ((float(v)+.055)/1.055)**2.4 for v in rgb]
        expected = {"diffuse_reflectance.value": np.asarray(expected_color, dtype=np.float32),
                    "alpha": np.asarray([profile["table_roughness"] if table else profile["plastic_roughness"]], dtype=np.float32),
                    "eta": np.asarray([profile["plastic_ior"]], dtype=np.float32)}
        names = [f"geom_{geom}"]
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_CYLINDER:
            names += [f"cap_{geom}_{side}" for side in (-1, 1)]
        for name in names:
            for key, value in expected.items():
                actual = np.asarray(parameters[f"{name}.bsdf.{key}"]).reshape(-1)
                equal = actual.dtype == value.dtype and actual.tobytes() == value.tobytes()
                records.append(dict(name=name, parameter=key, expected=value.tolist(), actual=actual.tolist(), typed_raw_equal=equal))
    return dict(records=records, all_equal=all(r["typed_raw_equal"] for r in records))


def primary_checks(renderer, record):
    import mitsuba as mi
    rays = record["primary_rays"]
    pixels = np.array([r["pixel"] for r in rays])
    sample = mi.Point2f((pixels/np.array([320, 240])).T)
    ray, _ = renderer.scene.sensors()[0].sample_ray(0., .5, sample, mi.Point2f(.5))
    si = renderer.scene.ray_intersect(ray)
    origins, directions = np.asarray(ray.o).T, np.asarray(ray.d).T
    positions = np.asarray(si.p).T
    valid = np.asarray(si.is_valid()).reshape(-1)
    names = [None]*len(rays)
    for shape in renderer.scene.shapes():
        mask = np.asarray(si.shape == mi.ShapePtr(shape)).reshape(-1)
        for index in np.flatnonzero(mask):
            names[int(index)] = shape.id()
    observed = []
    for index, expected in enumerate(rays):
        name = names[index]
        geom = -1
        if valid[index]:
            if name == "key": geom = -2
            elif name and name.startswith("geom_"): geom = int(name.split("_")[1])
            elif name and name.startswith("cap_"): geom = int(name.split("_")[1])
            else: raise ValueError(f"Unknown actual shape{name}")
        error = float(np.max(np.abs(directions[index]-np.asarray(expected["direction"]))))
        hit_error = None
        if valid[index] and expected["world_hit"] is not None:
            hit_error = float(np.sqrt(np.sum((positions[index]-np.asarray(expected["world_hit"]))**2)))
        actual_body = int(renderer.model.geom_bodyid[geom]) if geom >= 0 else geom
        origin_error = float(np.max(np.abs(origins[index]-np.asarray(expected["near_origin"]))))
        same = bool(geom == expected["geom_id"] and actual_body == expected["body_id"] and bool(valid[index]) == (expected["geom_id"] != -1))
        okay = same and error <= 2e-6 and origin_error <= 2e-6 and (hit_error is None or hit_error <= 1e-5)
        observed.append(dict(pixel=expected["pixel"], expected_geom=expected["geom_id"], actual_geom=geom,
                             expected_body=expected["body_id"], actual_body=actual_body,
                             actual_shape=name, direction_max_abs_error=error, near_origin_max_abs_error_m=origin_error, world_hit_error_m=hit_error,
                             actual_origin=origins[index].tolist(), actual_direction=directions[index].tolist(),
                             actual_hit=positions[index].tolist() if valid[index] else None, within_experimental_geometry=okay))
    return dict(rays=observed, all_equal=all(r["within_experimental_geometry"] for r in observed))


def run(args, model, data, protocol):
    import mitsuba as mi
    from PIL import Image
    started = time.perf_counter()
    output = args.output / "live_input_training.json"
    result = dict(kind=protocol["schema"], status="starting", protocol=protocol, steps=[], renders=[], passes=[], negatives=[],
                  policy_calls=0, optimizer_updates=0, native_steps=0, adoption=False, historical_gates_changed=False)
    atomic_json(output, result)
    result["camera_raw_controls"] = camera_check(args.plugin_root, variant="metal_ad_rgb", candidate="packed")
    mi.file_resolver().prepend(str(args.plugin_root.resolve()))
    renderers = {mode: FrameRenderer(model, dict(protocol["profile"]), variant="metal_ad_rgb", reuse_meshes=True, sensor_plugin=plugin)
                 for mode, plugin in (("stock", "perspective"), ("packed", "so101_perspective_packed"))}
    actual_pixels, actual_tensors = {}, {}
    def fresh(mode, state_index, label, *, camera_wrong=False, target_wrong=False):
        state = protocol["states"][state_index]
        restore_pose(model, data, {"qpos": state["qpos"]})
        assert hashlib.sha256(data.qpos.tobytes()).hexdigest() == state["qpos_sha256"]
        assert hashlib.sha256(data.cam_xpos.tobytes()+data.cam_xmat.tobytes()).hexdigest() == state["camera_sha256"]
        if camera_wrong:
            data.cam_xpos[model.camera("wrist_cam").id, 0] += .01
        if target_wrong:
            data.geom_xpos[model.geom_bodyid == protocol["scene"]["target_body_id"], 0] += .01
        before = time.perf_counter()
        pixels = renderers[mode].render(data, state["frame_index"])
        wall = time.perf_counter()-before
        tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float()/255
        name = f"{label}.png"
        Image.fromarray(pixels).save(args.output/name)
        result["renders"].append(dict(label=label, mode=mode, state_index=state_index, state_id=state["state_id"],
                                      frame_index=state["frame_index"], seed=state["seed"], file=name, render_wall_s=wall,
                                      rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(), tensor_sha256=tensor_hash(tensor),
                                      qpos_sha256=hashlib.sha256(data.qpos.tobytes()).hexdigest(),
                                      actual_camera_sha256=hashlib.sha256(data.cam_xpos.tobytes()+data.cam_xmat.tobytes()).hexdigest(),
                                      actual_geom_pose_sha256=hashlib.sha256(data.geom_xpos.tobytes()+data.geom_xmat.tobytes()).hexdigest(),
                                      intentionally_wrong_camera=camera_wrong, intentionally_wrong_target_transform=target_wrong))
        atomic_json(output, result)  # Preserve real fresh-output ledger even if a later control raises.
        return pixels, tensor
    for mode in ("stock", "packed"):
        for position, state_index in enumerate(protocol["warmup_order"]):
            fresh(mode, state_index, f"warmup-{mode}-{position}")
    for label in protocol["order"]:
        mode = "stock" if label.startswith("stock") else "packed"
        fresh(mode, protocol["prepass_prime_state"], f"prime-{label}")
        images, tensors, controls = [], [], []
        for state_index, state in enumerate(protocol["states"]):
            pixels, tensor = fresh(mode, state_index, f"{label}-state{state_index}")
            images.append(pixels)
            tensors.append(tensor)
            controls.append(dict(state_index=state_index, primary=primary_checks(renderers[mode], state),
                                 materials=material_checks(renderers[mode])))
        consumed = torch.stack(tensors)
        assert [tensor_hash(row) for row in consumed] == [tensor_hash(row) for row in tensors]
        actual_pixels[label], actual_tensors[label] = images, tensors
        result["passes"].append(dict(label=label, controls=controls, consumed_slot_sha256=[tensor_hash(row) for row in consumed],
                                     boundary="Actual fresh CHWfloat32/255 stacked tensor assembly, NOT model/optimizer"))
        atomic_json(output, result)
    comparisons = []
    for left, right in (("stock_A0", "stock_A3"), ("stock_A0", "packed_B1"), ("stock_A3", "packed_B2"), ("packed_B1", "packed_B2")):
        for state_index, state in enumerate(protocol["states"]):
            comparisons.append(dict(reference=left, candidate=right, state_index=state_index,
                                    full=image_metrics(actual_pixels[left][state_index], actual_pixels[right][state_index]),
                                    target=image_metrics(actual_pixels[left][state_index], actual_pixels[right][state_index], state["target_roi"]["xyxy"])))
    result["comparisons"] = comparisons
    wrong_pixels, _ = fresh("stock", 0, "negative-wrong-camera", camera_wrong=True)
    result["negatives"].append(dict(name="wrong_camera_x_plus_0.01m", full=image_metrics(actual_pixels["stock_A0"][0], wrong_pixels),
                                    target=image_metrics(actual_pixels["stock_A0"][0], wrong_pixels, protocol["states"][0]["target_roi"]["xyxy"]),
                                    primary=primary_checks(renderers["stock"], protocol["states"][0])))
    target_body = protocol["scene"]["target_body_id"]
    original_rgba, original_mat = model.geom_rgba.copy(), model.mat_rgba.copy()
    try:
        for geom in range(model.ngeom):
            if model.geom_bodyid[geom] == target_body:
                material = int(model.geom_matid[geom])
                if material >= 0: model.mat_rgba[material, :3] = 0
                else: model.geom_rgba[geom, :3] = 0
        wrong_pixels, _ = fresh("stock", 2, "negative-wrong-material")
        # Expected materials must be compared to immutable ORIGINAL source, not
        # to the intentionally corrupted model that generated the negative.
        model.geom_rgba[:], model.mat_rgba[:] = original_rgba, original_mat
        result["negatives"].append(dict(name="wrong_target_material_black", full=image_metrics(actual_pixels["stock_A3"][2], wrong_pixels),
                                        target=image_metrics(actual_pixels["stock_A3"][2], wrong_pixels, protocol["states"][2]["target_roi"]["xyxy"]),
                                        material_source_control=material_checks(renderers["stock"])))
    finally:
        model.geom_rgba[:], model.mat_rgba[:] = original_rgba, original_mat
    wrong_pixels, _ = fresh("stock", 2, "negative-wrong-target-transform", target_wrong=True)
    result["negatives"].append(dict(name="wrong_target_world_x_plus_0.01m", full=image_metrics(actual_pixels["stock_A3"][2], wrong_pixels),
                                    target=image_metrics(actual_pixels["stock_A3"][2], wrong_pixels, protocol["states"][2]["target_roi"]["xyxy"]),
                                    primary=primary_checks(renderers["stock"], protocol["states"][2])))
    result["negatives"].append(dict(name="stale_FIRST_for_FINAL_diagnostic_comparison_only",
                                    full=image_metrics(actual_pixels["stock_A0"][2], actual_pixels["stock_A0"][0]),
                                    target=image_metrics(actual_pixels["stock_A0"][2], actual_pixels["stock_A0"][0], protocol["states"][2]["target_roi"]["xyxy"])))
    result["experimental_hypotheses"] = dict(
        every_image_and_target_within_ceiling=all(c[region]["within_experimental_ceiling"] for c in comparisons for region in ("full", "target")),
        independent_primary_and_material_controls=all(c["primary"]["all_equal"] and c["materials"]["all_equal"] for p in result["passes"] for c in p["controls"]),
        all_wrong_controls_rejected=(all(not n["full"]["within_experimental_ceiling"] or not n["target"]["within_experimental_ceiling"] for n in result["negatives"]) and
                                     not result["negatives"][0]["primary"]["all_equal"] and
                                     not result["negatives"][1]["material_source_control"]["all_equal"] and
                                     not result["negatives"][2]["primary"]["all_equal"]))
    result["new_population_exact_images"] = all(c["full"]["exact_bytes"] for c in comparisons)
    result["historical_exact_failures_preserved"] = True
    # Rehash frozen inputs/source/backends after the bounded run. No uncertain
    # installed-library or source change is silently accepted as the same cohort.
    for item in protocol["source_pins"]:
        assert digest(item["path"]) == item["sha256"], item["path"]
    for path, expected in protocol["source_files"].items():
        assert digest(ROOT/path) == expected, path
    result["all_frozen_source_and_backend_pins_rechecked"] = True
    assert len(result["renders"]) == protocol["fresh_pathtrace_image_budget"]
    result.update(status="completed", whole_job_s=time.perf_counter()-started,
                  experimental_qualification_supported=all(result["experimental_hypotheses"].values()),
                  limits=protocol["unqualified_requirements"])
    atomic_json(output, result)
    print(json.dumps({k:result[k] for k in ("status", "experimental_hypotheses", "experimental_qualification_supported", "whole_job_s", "adoption", "historical_gates_changed")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--plugin-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--protocol", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model, data, protocol = prepare(args)
    if args.cpu_only:
        atomic_json(args.output/"frozen_protocol.json", protocol)
        print(json.dumps(dict(status="frozen CPU protocol", states=len(protocol["states"]), rays=sum(len(r["primary_rays"]) for r in protocol["states"]), images=0, adoption=False)))
        return
    assert args.protocol and json.loads(args.protocol.read_text()) == protocol, "Frozen protocol changed"
    try:
        run(args, model, data, protocol)
    except BaseException as error:
        path = args.output/"live_input_training.json"
        if path.exists():
            value = json.loads(path.read_text())
            value.update(status="failed", error_type=type(error).__name__, error=str(error))
            atomic_json(path, value)
        raise


if __name__ == "__main__":
    main()
