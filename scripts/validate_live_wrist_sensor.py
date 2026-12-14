"""CPU-only NEW local-R3 rows on original13 + real VIEW/GRASP/PLACE states.

No old label helper, NumPy BLAS/norm, RGB, native restore/step or old output edit.
Every original/candidate state is retained, including any unresolved boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import sys
import time
import warnings

import mujoco as mj

from so101.camera_geometry_audit import GeometryAudit
from so101.cloud_checkpoint import atomic_json
from so101.live_wrist_sensor import BoundaryUncertainty, LiveWristSensor, SCHEMA

PACKETS = (
    ("VIEW", "rust-lm-behavior-v2/seed-101/render-repeatability-audit-v1/inputs.json", "5554fdcb338ab6e52630fb5028dfe77a7febac48ca5afdca9f8c69d466fe94d0"),
    ("GRASP", "rust-lm-behavior-v2/seed-102/render-audit-grasp-v1/inputs.json", "748b8bb01a7f7ca67e4257e91b40063a0c275bf0ef8e066b31930f6343bd1fff"),
    ("PLACE", "rust-lm-behavior-v2/seed-102/render-audit-place-v1/inputs.json", "e173b67308ad330397a2aebdd99c87c750959cc49dccdd848fb46bb9d5499d28"),
)

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_populations(root, *, include_push=False):
    pins = []
    def local(value):
        text = str(value)
        if text.count("/lego-robot-data/") != 1: raise ValueError("Explicit source path required")
        path = (root/text.split("/lego-robot-data/", 1)[1]).resolve()
        if not path.is_relative_to(root.resolve()): raise ValueError("Source path escape")
        return path
    def pin(path, expected=None):
        path = Path(path)
        actual = digest(path)
        if expected is not None and actual != expected: raise ValueError("Immutable source hash changed: "+str(path))
        pins.append(dict(path=str(path), sha256=actual))
        return path
    cases = []
    packets = PACKETS + (("PUSH", "rust-lm-behavior-v2/seed-102-segment003/render-audit-push-v1/inputs.json",
                          "77a0b50b7bde2bc2df0b7b8ece7e5d4871bdbd5059a5f644e5665f95727af206"),) if include_push else PACKETS
    for task, relative, sha in packets:
        path = pin(root/"outputs"/relative, sha)
        packet = json.loads(path.read_text())
        references, assets = [], {}
        for entry in packet["immutable_source_references"]:
            source = pin(local(entry["path"]), entry["sha256"])
            references.append(source)
            if source.suffix.lower() == ".stl": assets[source.name] = source.read_bytes()
        xml = pin(local(packet["source_geometry_xml"]["path"]), packet["source_geometry_xml"]["sha256"])
        frames = {}
        companion = path.with_name("frame-index-contract.json")
        if companion.exists():
            c = json.loads(pin(companion).read_text())
            if c.get("inputs_sha256") != sha: raise ValueError("Frame companion identity mismatch")
            frames = {r["state_id"]: r["frame_index"] for r in c["mapping"]}
        source_scope = None
        scope_path = path.with_name("source-validation-scope.json")
        if scope_path.exists(): source_scope = json.loads(pin(scope_path).read_text())
        states = []
        for row in packet["states"]:
            state = row["state"]
            if hashlib.sha256(canonical(state).encode()).hexdigest() != row["portable_state_sha256"]:
                raise ValueError("Portable state changed")
            original = pin(local(row["source"]["source_path"]), row["source"]["source_sha256"])
            with original.open() as stream:
                entry = next(json.loads(line) for i, line in enumerate(stream) if i == row["source"]["local_row"])
            if entry[row["endpoint"]] != state: raise ValueError("Actual source endpoint changed")
            states.append(dict(state=state, frame_identity=dict(task=task, state_id=row["state_id"],
                frame_index=row.get("frame_index", frames.get(row["state_id"])), portable_state_sha256=row["portable_state_sha256"],
                original_source=row["source"], endpoint=row["endpoint"], family_id=packet["family_id"], split=packet["split"])))
        if len(states) != 3 or any(s["frame_identity"]["frame_index"] is None for s in states):
            raise ValueError("All three explicit actual frames required")
        cases.append(dict(task=task, xml=xml, assets=assets, mapping=packet["mapping"], states=states,
                          source_physics=packet["physics_source"], source_validation_scope=source_scope))
    # Full original13 population remains, not only the nine favorable new poses.
    candidate_path = pin(root/"outputs/rust-demonstrations-v1/actual-lm-wrist-candidate-v1/revision-002/candidate.json",
                         "f6cbac3dc9b2283bf60d6bec2ef6ffa5047cfddaaa18741f29ace528c6c40c18")
    candidate = json.loads(candidate_path.read_text())
    xml = pin(local(candidate["source_scene"]["xml_path"]), candidate["source_scene"]["xml_sha256"])
    assets = {}
    for entry in candidate["assets"]:
        p = pin(local(entry["path"]), entry["sha256"])
        assets[p.name] = p.read_bytes()
    episode = json.loads(pin(local(candidate["source_episode"]["path"]), candidate["source_episode"]["sha256"]).read_text())
    tape_info = candidate["original_source_graph"][candidate["source_segment"]]["files"]["full-actual-frames.jsonl"]
    tape = pin(xml.parent/Path(tape_info["path"]).name, tape_info["sha256"])
    wanted = {r["source_state_sha256"]: r["ordinal"] for r in candidate["labels"]}
    found = {}
    with tape.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            for side in ("pre", "post"):
                state = row[side]
                sha = hashlib.sha256(canonical(state).encode()).hexdigest()
                if sha in wanted and wanted[sha] not in found:
                    found[wanted[sha]] = dict(state=state, frame_identity=dict(task="original13_hold", ordinal=wanted[sha],
                        source_row=index, endpoint=side, portable_state_sha256=sha, source_path=str(tape)))
    if set(found) != set(range(13)): raise ValueError("Full original13 state population required")
    cases.append(dict(task="original13_hold", xml=xml, assets=assets, mapping=episode["mapping"],
                      states=[found[i] for i in range(13)], source_physics=candidate["physical_native_pin"],
                      source_validation_scope="Historical exact gate remains failed; no reinterpretation or admission"))
    return cases, pins


def compare_reference(model, data, sensor, row, reference):
    independent = reference.forward(model, data.qpos.copy())
    camera, body = independent["cameras"][sensor.camera_id], independent["bodies"][sensor.target_body_id]
    result = dict(center_uv_max_error_px=None, center_depth_error_m=None, bbox_max_error_px=None,
                  reference_uses_only_local_model_and_assigned_qpos=True)
    try:
        center = reference.project(camera, body.position, fovy_deg=model.cam_fovy[sensor.camera_id])
    except ValueError:
        result["center_scope"] = "reference behind/on camera; actual output must be unresolved"
        if row["center"]["uv_px"] is not None: raise ValueError("Unexpected finite behind-camera center")
    else:
        if row["center"]["uv_px"] is not None:
            result["center_uv_max_error_px"] = float(max(abs(center[i]-row["center"]["uv_px"][i]) for i in (0, 1)))
            result["center_depth_error_m"] = float(abs(center[2]-row["center"]["optical_depth_m"]))
        else: result["center_scope"] = "Actual center unresolved; not counted as numerical equality"
    projected, crossing = [], False
    for geom, vertices in sensor.vertices.items():
        for vertex in vertices:
            world = reference.point(independent["geoms"][geom], reference.numbers(vertex))
            try:
                point = reference.project(camera, world, fovy_deg=model.cam_fovy[sensor.camera_id])
            except ValueError:
                crossing = True
            else:
                if point[2] < row["camera"]["near_m"] or point[2] > row["camera"]["far_m"]: crossing = True
                projected.append(point)
    if not crossing and len(projected) == row["target_vertices"]:
        expected = [min(v[0] for v in projected), min(v[1] for v in projected), max(v[0] for v in projected), max(v[1] for v in projected)]
        if row["unoccluded_geometry_bbox_xyxy_px"] is not None:
            result["bbox_max_error_px"] = float(max(abs(a-b) for a, b in zip(expected, row["unoccluded_geometry_bbox_xyxy_px"])))
        else: result["bbox_scope"] = "Boundary unresolved; not counted as numerical equality"
    else:
        result["bbox_scope"] = "Reference frustum/projection crossing; unresolved geometry retained"
        if row["unoccluded_geometry_bbox_xyxy_px"] is not None: raise ValueError("Frustum-crossing geometry incorrectly given an unclipped bound")
    for key in ("center_uv_max_error_px", "bbox_max_error_px"):
        if result[key] is not None and result[key] > 1e-3: raise ValueError("Experimental independent projection falsifier failed")
    if result["center_depth_error_m"] is not None and result["center_depth_error_m"] > 1e-9:
        raise ValueError("Experimental independent depth falsifier failed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--helper", type=Path, required=True)
    p.add_argument("--helper-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--depth-uncertainty-m", type=float, required=True)
    p.add_argument("--pixel-uncertainty-px", type=float, required=True)
    p.add_argument("--uncertainty-provenance", required=True)
    p.add_argument("--include-push", action="store_true", help="Retain original PUSH export status; later parent native qualification is separate")
    p.add_argument("--include-adversarial", action="store_true", help="Append three explicitly synthetic analytic controls, not training data")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cases, pins = load_populations(args.data, include_push=args.include_push)
    if args.include_adversarial:
        from so101.live_wrist_controls import controls
        folder = args.output/"explicit-analytic-controls"
        folder.mkdir()
        for control in controls():
            xml = folder/(control["name"]+".xml")
            xml.write_text(control["xml"])
            pins.append(dict(path=str(xml.resolve()), sha256=digest(xml)))
            cases.append(dict(task="analytic:"+control["name"], xml=xml, assets={}, mapping=control["mapping"],
                states=[dict(state=control["state"], frame_identity=dict(control=control["name"], source_kind=control["source_kind"],
                    frame_index=control["frame_index"], seed=control["seed"], analytic_XML_sha256=digest(xml)))],
                source_physics={"native_dynamics_used":False}, source_validation_scope="EXPLICIT synthetic analytic control; not collected/admitted data",
                expected=control["expected"]))
    reference = GeometryAudit(80)
    uncertainty = BoundaryUncertainty(args.depth_uncertainty_m, args.pixel_uncertainty_px, args.uncertainty_provenance)
    result = dict(schema="experimental-local-R3-sensor-CPU-validation-v1", status="running", rows=[], pins=pins,
                  RuntimeWarnings_as_errors=True, runtime_warning_events=0, renders=0, native_steps=0, policy_calls=0,
                  old_label_helper_calls=0, source_version=sys.version, mpmath=importlib.metadata.version("mpmath"),
                  runtime=dict(executable=sys.executable, platform=platform.platform(), mujoco=mj.__version__,
                               mujoco_libraries={str(p):digest(p) for p in Path(mj.__file__).parent.glob("libmujoco*") if p.is_file()},
                               published_R3_source_sha256=digest(Path(__file__).resolve().parents[1]/"src/so101/deterministic_r3.py"),
                               local_Rust_dynamics_used=False, GPU_renderer_used=False),
                  helper_sha256=digest(args.helper), helper_receipt_sha256=digest(args.helper_receipt),
                  source_sha256={str(Path(__file__)):digest(__file__), "src/so101/live_wrist_sensor.py":digest(Path(__file__).resolve().parents[1]/"src/so101/live_wrist_sensor.py")},
                  admitted=False, historical_gate_cleared=False, historical_labels_changed=False)
    try:
        with (args.output/"NEW-local-R3-sensor-rows.jsonl").open("x") as stream:
            for case in cases:
                model = mj.MjModel.from_xml_string(case["xml"].read_text(), assets=case["assets"])
                data = mj.MjData(model)
                sensor = LiveWristSensor.from_owned_helper(model, case["mapping"]["body_names"][0], helper=args.helper,
                                                           build_receipt=args.helper_receipt, uncertainty=uncertainty)
                for state in case["states"]:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)
                        started = time.perf_counter()
                        row = sensor.capture_portable_state(data, state["state"], case["mapping"], frame_identity=state["frame_identity"])
                        elapsed = time.perf_counter()-started
                    comparison = compare_reference(model, data, sensor, row, reference)
                    expected = case.get("expected")
                    if expected:
                        if row["center_frustum_membership"] is not expected["center"]:
                            raise ValueError("Predeclared analytic center uncertainty control failed")
                        if expected.get("required_flag") and expected["required_flag"] not in row["boundary_uncertainty_flags"]:
                            raise ValueError("Predeclared analytic boundary flag missing")
                        if "bbox" in expected and row["unoccluded_geometry_bbox_xyxy_px"] is not expected["bbox"]:
                            raise ValueError("Frustum-crossing control incorrectly produced bbox")
                        if row["visibility"] != "unresolved_without_actual_occlusion_or_segmentation_evidence":
                            raise ValueError("Analytic control invented visibility")
                        if expected.get("primary_center_body"):
                            from so101.render_repeatability_audit import ReferenceScene, pinhole_ray
                            independent = reference.forward(model, data.qpos)
                            scene = ReferenceScene(model, independent, {"key_origin":[-.25, -.3, .65], "key_half_size":.3}, reference)
                            origin, direction = pinhole_ray(reference, independent["cameras"][sensor.camera_id], (160., 120.), model.cam_fovy[sensor.camera_id])
                            hit = scene.intersect(origin, direction, row["camera"]["near_m"], row["camera"]["far_m"])
                            if hit["body_id"] != model.body(expected["primary_center_body"]).id:
                                raise ValueError("Independent occlusion witness failed")
                            comparison["independent_center_occlusion_witness"] = hit
                    encoded = canonical(row)
                    stream.write(encoded+"\n")
                    result["rows"].append(dict(task=case["task"], frame_identity=state["frame_identity"], sensor_schema=SCHEMA,
                        actual_local_fk_binding=row["actual_local_fk_binding"], row_sha256=hashlib.sha256(encoded.encode()).hexdigest(),
                        target_vertices=row["target_vertices"], target_geoms=row["target_geoms"], full_local_FK_plus_sensor_s=elapsed,
                        independent_reference=comparison, boundary_flags=row["boundary_uncertainty_flags"],
                        center_membership=row["center_frustum_membership"], bounds_status=row["bounds_status"],
                        source_physics=case["source_physics"], source_validation_scope=case["source_validation_scope"]))
        expected_count = 22 + (3 if args.include_push else 0) + (3 if args.include_adversarial else 0)
        if len(result["rows"]) != expected_count: raise ValueError("Full declared state/control population required")
        for pin in pins:
            if digest(Path(pin["path"])) != pin["sha256"]: raise ValueError("Source changed during validation")
        result.update(status="completed", row_file_sha256=digest(args.output/"NEW-local-R3-sensor-rows.jsonl"),
                      task_counts={case["task"]:sum(r["task"]==case["task"] for r in result["rows"]) for case in cases},
                      task_mean_chain_s={case["task"]:statistics.mean(r["full_local_FK_plus_sensor_s"] for r in result["rows"] if r["task"]==case["task"])
                                         for case in cases}, expected_population_size=expected_count,
                      unresolved_rows=sum(bool(r["boundary_flags"]) for r in result["rows"]))
    except BaseException as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        if isinstance(error, RuntimeWarning): result["runtime_warning_events"] += 1
        atomic_json(args.output/"validation.json", result)
        raise
    atomic_json(args.output/"validation.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows", "pins")}, indent=2))


if __name__ == "__main__":
    main()
