"""Bounded prospective full-quality RGB + PRIVATE NEW local-R3 qualification.

No learned actor/model/optimizer boundary. Only RGB tensors are stacked; private
Rust state/origin/COM/XYZ/bboxes remain renderer/qualification metadata, never
new actor features or dynamic oracle command boxes. Freeze CPU protocol first.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch
import warnings

import mujoco as mj
import numpy as np
import torch

from so101.camera_clip_reference import clipped_target_roi
from so101.camera_geometry_audit import GeometryAudit
from so101.cloud_checkpoint import atomic_json
from so101.live_wrist_controls import controls
from so101.live_wrist_sensor import BoundaryUncertainty, LiveWristSensor, SensorDomainError, data_binding
from so101.pathtrace_recordings import FrameRenderer, visible_geoms
from so101.render_repeatability_audit import EXPERIMENTAL_CEILINGS, ReferenceScene, image_metrics, pinhole_ray, primary_pixels
from check_guarded_perspective import check as camera_check
from qualify_live_rgb_repeatability import material_checks, primary_checks
from validate_live_wrist_sensor import canonical, digest, load_populations

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("mj_forward", "mj_forwardSkip", "mj_step", "mj_step1", "mj_step2", "mj_fwdVelocity",
             "mj_fwdActuation", "mj_fwdAcceleration", "mj_fwdConstraint")
UNCERTAINTY_PROVENANCE = "EXPERIMENTAL boundary annotations only; not globally qualified/adopted tolerances"


def normalized_args(args):
    # Path spelling is not an input-identity difference. All pins are canonical
    # before freezing; no repeat of the old relative/absolute pre-GPU abort.
    for key in ("data", "plugin_root", "helper", "helper_receipt", "local_baseline"):
        setattr(args, key, getattr(args, key).resolve())
    return args


@contextmanager
def fk_only(counts):
    with ExitStack() as stack:
        for name in FORBIDDEN:
            def forbidden(*values, _name=name, **kwargs):
                counts[_name] += 1
                raise AssertionError("Forbidden NEW live portable-capture stage: "+_name)
            stack.enter_context(patch.object(mj, name, forbidden))
        for name in ("mj_kinematics", "mj_fwdPosition"):
            original = getattr(mj, name)
            def allowed(*values, _name=name, _original=original, **kwargs):
                counts[_name] += 1
                return _original(*values, **kwargs)
            stack.enter_context(patch.object(mj, name, allowed))
        yield


def stage_counts():
    return {key:0 for key in FORBIDDEN+("mj_kinematics", "mj_fwdPosition")}


def stack_public_RGB_only(tensors, private_rows):
    """Diagnostic assembly, NOT a production model/history layout or actor API."""
    if len(tensors) != len(private_rows):
        raise ValueError("Every fresh RGB needs separate qualification binding")
    if any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or tuple(value.shape) != (3,240,320) or value.device.type != "cpu" for value in tensors):
        raise ValueError("Only actual preprocessed RGB tensors are accepted; no private numeric feature tensors")
    batch = torch.stack(tensors)
    hashes = [hashlib.sha256(row.contiguous().numpy().tobytes()).hexdigest() for row in batch]
    # Deliberately do not tensorize/concatenate target origin/COM/XYZ/bboxes,
    # membership, full Rust state, commands or any other private metadata.
    return batch, dict(public_assembly_keys=["RGB"], image_slot_sha256=hashes,
                       separate_PRIVATE_qualification_row_sha256=[hashlib.sha256(canonical(row).encode()).hexdigest() for row in private_rows],
                       layout="diagnostic NxCx240x320 only, NOT production history/model batch settings",
                       model_boundary_probed=False, private_sensor_values_are_actor_features=False,
                       dynamic_oracle_command_boxes_used=False)


def prepare(args):
    args = normalized_args(args)
    actual, pins = load_populations(args.data, include_push=True)
    source_cases = [case for case in actual if case["task"] != "original13_hold"]
    assert [case["task"] for case in source_cases] == ["VIEW", "GRASP", "PLACE", "PUSH"]
    for control in controls():
        xml_sha = hashlib.sha256(control["xml"].encode()).hexdigest()
        source_cases.append(dict(task="analytic:"+control["name"], xml_text=control["xml"], assets={}, mapping=control["mapping"],
            states=[dict(state=control["state"], frame_identity=dict(control=control["name"], source_kind=control["source_kind"],
                frame_index=control["frame_index"], seed=control["seed"], analytic_XML_sha256=xml_sha))],
            source_physics={"native_dynamics_used":False}, source_validation_scope="EXPLICIT analytic control; not collected/admitted data",
            expected=control["expected"]))
    def pin(path, expected=None):
        path = Path(path).resolve()
        sha = digest(path)
        if expected is not None: assert sha == expected, str(path)
        pins.append(dict(path=str(path), sha256=sha))
        return path
    profile_path = pin(args.data/"outputs/packed-perspective-render-v1/runtime-output/live_input_training.json")
    profile = json.loads(profile_path.read_text())["preflight"]["renderer_profile"]
    assert (profile["width"], profile["height"], profile["samples"], profile["max_depth"], profile["seed"]) == (320, 240, 64, 12, 1108)
    baseline_path = pin(args.local_baseline, args.local_baseline_sha256)
    baseline_rows = [json.loads(line) for line in baseline_path.read_text().splitlines()]
    assert len(baseline_rows) == 28 and all(row["R3_helper_provenance"]["library_sha256"] == digest(args.helper) for row in baseline_rows), "Explicit SAME-host/helper baseline required; never force foreign FK operands"
    baseline = {canonical(row["frame_identity"]):canonical(row) for row in baseline_rows}
    for path in (args.helper, args.helper_receipt): pin(path)
    helper_receipt = json.loads(args.helper_receipt.read_text())
    for path,sha in helper_receipt["actual_header_sha256"].items(): pin(path,sha)
    build_path = pin(args.plugin_root/"build_identity.json")
    build = json.loads(build_path.read_text())
    for name, sha in build["products"].items(): pin(args.plugin_root/"plugins"/name, sha)
    mi_root = Path(importlib.util.find_spec("mitsuba").origin).parent
    dr_root = Path(importlib.util.find_spec("drjit").origin).parent
    pin(mi_root/"libmitsuba.dylib", build["wheel_core_sha256"])
    pin(mi_root/"plugins/perspective.dylib", build["installed_perspective_sha256"])
    for path in (mi_root/"plugins/hdrfilm.dylib", mi_root/"plugins/path.dylib", mi_root/"python/util.py",
                 dr_root/"libdrjit-core.dylib", dr_root/"libdrjit-extra.dylib",
                 Path(mj.__file__).parent/f"libmujoco.{mj.__version__}.dylib",
                 Path(np.__file__), Path(importlib.util.find_spec("numpy._core._multiarray_umath").origin)):
        pin(path)
    later_parent = []
    for folder in ("view101-checkpoint003", "grasp102-checkpoint008", "place102-checkpoint009", "push102-segment003-checkpoint011"):
        path = pin(args.data/"outputs/rust-lm-behavior-v2/parent-validation"/folder/"validation.json")
        later_parent.append(dict(path=str(path), sha256=digest(path), scope="Later physical/source qualification only; original at-export statuses unchanged; NOT sensor/admission/learning"))
    reference = GeometryAudit(80)
    uncertainty = BoundaryUncertainty(1e-9, .001, UNCERTAINTY_PROVENANCE)
    contexts, records = {}, []
    counts = stage_counts()
    with fk_only(counts):
        for source in source_cases:
            xml = source.get("xml_text") or source["xml"].read_text()
            identity = dict(xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
                            asset_sha256={name:hashlib.sha256(value).hexdigest() for name, value in sorted(source["assets"].items())},
                            target=source["mapping"]["body_names"][0])
            key = hashlib.sha256(canonical(identity).encode()).hexdigest()
            if key not in contexts:
                model = mj.MjModel.from_xml_string(xml, assets=source["assets"])
                sensor = LiveWristSensor.from_owned_helper(model, identity["target"], helper=args.helper,
                                                           build_receipt=args.helper_receipt, uncertainty=uncertainty)
                contexts[key] = dict(model=model, data=mj.MjData(model), sensor=sensor, indices=[], identity=identity,
                                     original_geom_rgba=model.geom_rgba.copy(), original_mat_rgba=model.mat_rgba.copy())
            context = contexts[key]
            model, data, sensor = context["model"], context["data"], context["sensor"]
            for source_row in source["states"]:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    row = sensor.capture_portable_state(data, source_row["state"], source["mapping"], frame_identity=source_row["frame_identity"])
                assert canonical(row) == baseline[canonical(source_row["frame_identity"])], "Same-host NEW row differs from preserved FK-only CPU baseline"
                independent = reference.forward(model, data.qpos)
                roi = clipped_target_roi(model, independent, sensor.target_body_id, sensor.camera_id, reference,
                                         row["camera"]["near_m"], row["camera"]["far_m"])
                if roi["xyxy"] is None:
                    raise ValueError("Declared case has no independently clipped ROI; retain/route unresolved, never replace case")
                pixels = primary_pixels(roi["xyxy"])
                if source["task"].startswith("analytic:"):
                    pixels += [(160., 120.), (160.+1e-6, 120.), (160.-1e-6, 120.)] if "target_image_boundary" not in source["task"] else [(0.,120.),(1e-6,120.),(-1e-6,120.)]
                scene = ReferenceScene(model, independent, profile, reference)
                camera = independent["cameras"][sensor.camera_id]
                expected = []
                for pixel in pixels:
                    origin, direction = pinhole_ray(reference, camera, pixel, model.cam_fovy[sensor.camera_id])
                    forward = reference.rotate(camera.quaternion, reference.numbers([0, 0, -1]))
                    cosine = sum(float(forward[i])*direction[i] for i in range(3))
                    near, far = row["camera"]["near_m"]/cosine, row["camera"]["far_m"]/cosine
                    hit = scene.intersect(origin, direction, near, far)
                    expected.append(dict(pixel=list(pixel), camera_origin=origin.tolist(), near_origin=(origin+direction*near).tolist(),
                                         direction=direction.tolist(), **hit))
                frame = source_row["frame_identity"]["frame_index"]
                index = len(records)
                records.append(dict(index=index, case_id=source["task"]+":"+str(frame), task=source["task"], context=key,
                    frame_index=frame, seed=1108+frame, frame_identity=source_row["frame_identity"],
                    PRIVATE_render_source_state=source_row["state"], PRIVATE_expected_sensor_row=row,
                    PRIVATE_expected_row_sha256=hashlib.sha256(canonical(row).encode()).hexdigest(),
                    diagnostic_roi=roi, primary_rays=expected,
                    expected_source_material_value_checks=3*sum(3 if int(model.geom_type[g])==5 else 1 for g in visible_geoms(model)),
                    source_physics=source["source_physics"],
                    source_validation_scope_at_export=source["source_validation_scope"], expected_analytic=source.get("expected")))
                context["indices"].append(index)
    assert len(records) == 15 and counts["mj_kinematics"] == counts["mj_fwdPosition"] == 15
    assert all(counts[name] == 0 for name in FORBIDDEN)
    source_paths = [Path(__file__), ROOT/"src/so101/live_wrist_sensor.py", ROOT/"src/so101/live_wrist_controls.py",
                    ROOT/"src/so101/camera_clip_reference.py", ROOT/"src/so101/camera_geometry_audit.py",
                    ROOT/"src/so101/render_repeatability_audit.py", ROOT/"src/so101/pathtrace_recordings.py",
                    ROOT/"src/so101/native/packed_perspective.cpp", ROOT/"src/so101/deterministic_r3.py", ROOT/"src/so101/_r3_bitcopy.c",
                    ROOT/"scripts/check_guarded_perspective.py", ROOT/"scripts/qualify_live_rgb_repeatability.py",
                    ROOT/"scripts/validate_live_wrist_sensor.py"]
    groups = [dict(context=key, indices=context["indices"], identity=context["identity"]) for key, context in contexts.items()]
    group_count = len(groups)
    protocol = dict(schema="prospective-extended-private-local-R3-RGB-qualification-v1", status="frozen CPU protocol",
        profile=profile, cases=records, groups=groups, source_pins=pins, source_files={str(p.relative_to(ROOT)):digest(p) for p in source_paths},
        later_parent_physical_qualifications=later_parent, preparation_NEW_stage_counts=counts,
        warmup_per_context="BOTH arms: first,first, then EVERY declared context case in source order",
        order=["stock_A0", "packed_B1", "packed_B2", "stock_A3"], prepass_per_context="Prime with LAST declared case, then EVERY case",
        fresh_image_budget=8*group_count+93, measured_image_count=60, negative_fresh_images=3,
        primary_ray_count_per_pass=sum(len(c["primary_rays"]) for c in records),
        primary_rule=dict(exact_geom_body_ids=True, direction_max_abs=2e-6, near_origin_max_abs_m=2e-6, world_hit_max_error_m=1e-5),
        coordinate_convention="Primary positions are continuous UV, deliberately subpixel/border probes, NOT integer depth-array indices",
        experimental_ceiling=EXPERIMENTAL_CEILINGS,
        timing_scope="Core NEW FK/R3/source-provenance/render/preprocess/postbinding plus actual RGB stack; excludes primary/material observers, PNG/JSON, warmups/primes/setup. Whole producer wall separately.",
        performance_hypothesis="At least5percent lower median REAL12 core pipeline (two passes per arm); synthetic controls NOT pooled. Descriptive diagnostic, not model/training throughput.",
        comparison_pairs=[["stock_A0","stock_A3"],["stock_A0","packed_B1"],["stock_A3","packed_B2"],["packed_B1","packed_B2"]],
        negative_controls=["VIEW FIRST camera worldX+1cm", "VIEW FINAL target material black", "VIEW FINAL target geom worldX+1cm", "VIEW FIRST stale RGB comparator for FINAL"],
        private_metadata_policy="Full Rust state/target origin/COM/XYZ/bbox/new rows are PRIVATE renderer/qualification evidence ONLY, NEVER learned actor features or dynamic oracle command boxes",
        consumer=dict(keys=["RGB"], kind="diagnostic stacked image + SEPARATE private qualification metadata assembly", model_boundary_probed=False,
                      production_history_model_settings_changed=False, public_robot_state_previous_commands_frozen_LM_command_changed=False),
        labels="NEW same-host FK-only R3 rows must match preserved28 CPU baseline bytes and actual before/after-render binding. UNRESOLVED remains UNRESOLVED.",
        warnings="RuntimeWarnings raised on NEW capture/render pipeline; LLVM backend-discovery warning may remain and is never suppressed/claimed absent",
        scope="All12 declared actual four-command states retain originalTRAIN; heldout only from prior renderer benchmark. Three extra analytic controls are NOT trajectories or replacements.",
        unqualified=["No universal noise/no-systematic-bias guarantee; other families/platforms/states not tested.",
                     "Clipped diagnostic ROI is not a production bbox/visibility or segmentation fill.",
                     "No actual policy/model/optimizer boundary, readiness, admission or packed global adoption.",
                     "Old warnings/labels/exact gates remain separate preserved historical failures."],
        historical_gates_changed=False, admitted=False, runtime=dict(python=sys.version, numpy=np.__version__, mujoco=mj.__version__, torch=torch.__version__,
            mpmath=importlib.metadata.version("mpmath"), helper_sha256=digest(args.helper), helper_receipt_sha256=digest(args.helper_receipt)))
    return contexts, json.loads(canonical(protocol))


def run(args, contexts, protocol, producer_started):
    import mitsuba as mi
    from PIL import Image
    started = time.perf_counter()
    result_path = args.output/"live_input_training.json"
    result = dict(kind=protocol["schema"], status="starting", protocol=protocol, steps=[], renders=[], passes=[], negatives=[],
                  policy_calls=0, optimizer_updates=0, native_steps=0, model_boundary_probed=False,
                  private_sensor_fields_are_actor_features=False, historical_gates_changed=False, admitted=False)
    atomic_json(result_path, result)
    result["camera_raw_controls"] = camera_check(args.plugin_root, variant="metal_ad_rgb", candidate="packed")
    mi.file_resolver().prepend(str(args.plugin_root))
    renderers = {(mode,key):FrameRenderer(ctx["model"], dict(protocol["profile"]), variant="metal_ad_rgb", reuse_meshes=True, sensor_plugin=plugin)
                 for key,ctx in contexts.items() for mode,plugin in (("stock","perspective"),("packed","so101_perspective_packed"))}
    counts = stage_counts()
    result["NEW_run_public_stage_counts"] = counts
    images_by_pass = {}
    def fresh(mode, index, label, corrupt=None):
        case = protocol["cases"][index]
        context = contexts[case["context"]]
        model, data, sensor = context["model"], context["data"], context["sensor"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            before = time.perf_counter()
            private_row = sensor.capture_portable_state(data, case["PRIVATE_render_source_state"], context["mapping_by_index"][index], frame_identity=case["frame_identity"])
            label_done = time.perf_counter()
            private_sha = hashlib.sha256(canonical(private_row).encode()).hexdigest()
            assert private_sha == case["PRIVATE_expected_row_sha256"]
            assert private_row["visibility"] == "unresolved_without_actual_occlusion_or_segmentation_evidence"
            if case["expected_analytic"]:
                expected = case["expected_analytic"]
                assert private_row["center_frustum_membership"] is expected["center"]
                if expected.get("required_flag"): assert expected["required_flag"] in private_row["boundary_uncertainty_flags"]
                if "bbox" in expected: assert private_row["unoccluded_geometry_bbox_xyxy_px"] is expected["bbox"]
            rejected = None
            if corrupt == "camera": data.cam_xpos[sensor.camera_id, 0] += .01
            elif corrupt == "target": data.geom_xpos[model.geom_bodyid == sensor.target_body_id, 0] += .01
            elif corrupt == "material":
                for geom in range(model.ngeom):
                    if model.geom_bodyid[geom] == sensor.target_body_id:
                        mat = int(model.geom_matid[geom])
                        if mat >= 0: model.mat_rgba[mat,:3] = 0
                        else: model.geom_rgba[geom,:3] = 0
            if corrupt:
                try:
                    sensor.capture(data, frame_identity=case["frame_identity"], expected_binding=private_row["actual_local_fk_binding"])
                except SensorDomainError as error:
                    rejected = str(error)
                assert rejected, "Wrong renderer inputs were not rejected by NEW source/binding guard"
            render_started = time.perf_counter()
            pixels = renderers[(mode,case["context"])].render(data, case["frame_index"])
            render_done = time.perf_counter()
            tensor = torch.from_numpy(pixels.copy()).permute(2,0,1).float()/255
            tensor_sha = hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()
            if not corrupt: assert data_binding(data) == private_row["actual_local_fk_binding"]
            pipeline = time.perf_counter()-before
        record = dict(label=label, mode=mode, case_index=index, case_id=case["case_id"], frame_index=case["frame_index"], seed=case["seed"],
            file=label+".png", rgb_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(), tensor_sha256=tensor_sha,
            PRIVATE_qualification_row=private_row, PRIVATE_row_sha256=private_sha, intentionally_wrong=corrupt,
            source_or_binding_rejected=rejected, actual_after_render_binding=data_binding(data),
            local_FK_plus_R3_label_s=label_done-before, post_label_provenance_check_s=render_started-label_done,
            render_s=render_done-render_started, FK_label_render_tensor_pipeline_s=pipeline)
        Image.fromarray(pixels).save(args.output/record["file"])
        result["renders"].append(record)
        atomic_json(result_path, result)
        return pixels, tensor, private_row, record
    with fk_only(counts):
        for group in protocol["groups"]:
            indices = group["indices"]
            for mode in ("stock","packed"):
                for ordinal,index in enumerate([indices[0],indices[0]]+indices):
                    fresh(mode,index,f"warm-{mode}-{indices[0]}-{ordinal}")
        for pass_name in protocol["order"]:
            mode = "stock" if pass_name.startswith("stock") else "packed"
            images, tensors, private_rows, records, observations = {}, {}, {}, [], []
            for group in protocol["groups"]:
                fresh(mode,group["indices"][-1],f"prime-{pass_name}-{group['indices'][0]}")
                for index in group["indices"]:
                    pixels, tensor, private_row, record = fresh(mode,index,f"{pass_name}-case{index}")
                    images[index], tensors[index], private_rows[index] = pixels, tensor, private_row
                    records.append(record)
                    renderer = renderers[(mode,protocol["cases"][index]["context"])]
                    materials = material_checks(renderer)
                    assert len(materials["records"]) == protocol["cases"][index]["expected_source_material_value_checks"]
                    observations.append(dict(case_index=index, primary=primary_checks(renderer,protocol["cases"][index]), materials=materials))
            ordered = list(range(15))
            assembly_started = time.perf_counter()
            batch, assembly = stack_public_RGB_only([tensors[i] for i in ordered],[private_rows[i] for i in ordered])
            assembly_s = time.perf_counter()-assembly_started
            real_indices = [i for i in ordered if not protocol["cases"][i]["task"].startswith("analytic:")]
            real_started = time.perf_counter()
            real_batch, real_assembly = stack_public_RGB_only([tensors[i] for i in real_indices],[private_rows[i] for i in real_indices])
            real_assembly_s = time.perf_counter()-real_started
            assert len(real_indices) == 12
            assert assembly["image_slot_sha256"] == [next(r["tensor_sha256"] for r in records if r["case_index"]==i) for i in ordered]
            images_by_pass[pass_name] = images
            result["passes"].append(dict(name=pass_name, assembly=assembly, real_only_assembly=real_assembly,
                assembly_s=assembly_s, real_only_assembly_s=real_assembly_s, controls=observations,
                real_only_FK_label_render_tensor_pipeline_s=real_assembly_s+sum(r["FK_label_render_tensor_pipeline_s"] for r in records if r["case_index"] in real_indices),
                task_pipeline_s={task:sum(r["FK_label_render_tensor_pipeline_s"] for r in records if protocol["cases"][r["case_index"]]["task"]==task)
                                 for task in dict.fromkeys(c["task"] for c in protocol["cases"])},
                pipeline_s=assembly_s+sum(r["FK_label_render_tensor_pipeline_s"] for r in records)))
            atomic_json(result_path,result)
            print(json.dumps(dict(completed_pass=pass_name, actual_fresh_render_calls=len(result["renders"]),
                                  diagnostic_positive_RGB_slots=15*len(result["passes"]), model_calls=0, optimizer_updates=0)),flush=True)
        comparisons = []
        for left,right in protocol["comparison_pairs"]:
            for case in protocol["cases"]:
                index = case["index"]
                comparisons.append(dict(reference=left,candidate=right,case_index=index,case_id=case["case_id"],
                    full=image_metrics(images_by_pass[left][index],images_by_pass[right][index]),
                    target=image_metrics(images_by_pass[left][index],images_by_pass[right][index],case["diagnostic_roi"]["xyxy"])))
        result["comparisons"] = comparisons
        first = next(c["index"] for c in protocol["cases"] if c["task"]=="VIEW" and c["frame_index"]==0)
        final = next(c["index"] for c in protocol["cases"] if c["task"]=="VIEW" and c["frame_index"]==60)
        for name,index in (("camera",first),("material",final),("target",final)):
            wrong,_,_,record = fresh("stock",index,"negative-"+name,corrupt=name)
            case = protocol["cases"][index]
            context = contexts[case["context"]]
            if name=="material":
                context["model"].geom_rgba[:]=context["original_geom_rgba"]
                context["model"].mat_rgba[:]=context["original_mat_rgba"]
            renderer = renderers[("stock",case["context"])]
            baseline = images_by_pass["stock_A0" if index==first else "stock_A3"][index]
            result["negatives"].append(dict(name=name,case_index=index,source_or_binding_guard_rejected=bool(record["source_or_binding_rejected"]),
                full=image_metrics(baseline,wrong),target=image_metrics(baseline,wrong,case["diagnostic_roi"]["xyxy"]),
                independent_control=material_checks(renderer) if name=="material" else primary_checks(renderer,case)))
        case = protocol["cases"][final]
        result["negatives"].append(dict(name="stale_FIRST_for_FINAL_comparator_only",case_index=final,
            full=image_metrics(images_by_pass["stock_A0"][final],images_by_pass["stock_A0"][first]),
            target=image_metrics(images_by_pass["stock_A0"][final],images_by_pass["stock_A0"][first],case["diagnostic_roi"]["xyxy"])))
    assert len(result["renders"]) == protocol["fresh_image_budget"]
    assert counts["mj_kinematics"]==counts["mj_fwdPosition"]==len(result["renders"])
    assert all(counts[name]==0 for name in FORBIDDEN)
    for pin in protocol["source_pins"]: assert digest(Path(pin["path"]))==pin["sha256"]
    for path,sha in protocol["source_files"].items(): assert digest(ROOT/path)==sha
    medians = {mode:statistics.median(p["real_only_FK_label_render_tensor_pipeline_s"] for p in result["passes"] if p["name"].startswith(mode)) for mode in ("stock","packed")}
    result["descriptive_REAL12_core_timing"] = dict(**medians, improvement_fraction=1-medians["packed"]/medians["stock"], passes_per_arm=2)
    result["hypotheses"] = dict(all_positive_NEW_rows_bound_and_UNRESOLVED_semantics_preserved=True,
        no_actor_or_oracle_feature_promotion=True, NEW_capture_and_render_public_stages_FK_only=True,
        REAL12_core_pipeline_at_least5percent_lower=(1-medians["packed"]/medians["stock"] >= .05), every_full_and_target_within_ceiling=all(c[region]["within_experimental_ceiling"] for c in comparisons for region in ("full","target")),
        all_measured_primary_and_source_material=all(c["primary"]["all_equal"] and c["materials"]["all_equal"] for p in result["passes"] for c in p["controls"]),
        all_wrong_controls_rejected=all((not c["full"]["within_experimental_ceiling"] or not c["target"]["within_experimental_ceiling"]) and
                                       (c.get("source_or_binding_guard_rejected",True)) and not c.get("independent_control",{}).get("all_equal",False) for c in result["negatives"]))
    result.update(status="completed",new_population_exact_images=all(c["full"]["exact_bytes"] for c in comparisons),
                  narrow_experimental_hypotheses_supported=all(result["hypotheses"].values()),
                  all_frozen_pins_rechecked=True, RuntimeWarnings_as_errors=True, runtime_warning_events=0,
                  run_phase_s=time.perf_counter()-started, producer_since_main_entry_s=time.perf_counter()-producer_started,
                  elapsed_scope="Run phase excludes CPU preparation; since-main includes it but excludes Python imports/launcher. Managed elapsed is separate.",
                  historical_exact_failures_preserved=True)
    atomic_json(result_path,result)
    print(json.dumps({key:result[key] for key in ("status","hypotheses","narrow_experimental_hypotheses_supported","producer_since_main_entry_s","model_boundary_probed","admitted")}),flush=True)


def main():
    producer_started=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--plugin-root",type=Path,required=True)
    p.add_argument("--helper",type=Path,required=True)
    p.add_argument("--helper-receipt",type=Path,required=True)
    p.add_argument("--local-baseline",type=Path,required=True,help="OWN same-host FK-only28 private row baseline, not a canonical cross-host target")
    p.add_argument("--local-baseline-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--protocol",type=Path)
    p.add_argument("--cpu-only",action="store_true")
    args=normalized_args(p.parse_args())
    args.output.mkdir(parents=True,exist_ok=True)
    contexts,protocol=prepare(args)
    # Runtime mappings are not learned observations or protocol-dependent paths.
    sources,_=load_populations(args.data,include_push=True)
    mapping_by_task={case["task"]:case["mapping"] for case in sources}
    mapping_by_task.update({"analytic:"+control["name"]:control["mapping"] for control in controls()})
    for context in contexts.values():
        context["mapping_by_index"]={i:mapping_by_task[protocol["cases"][i]["task"]] for i in context["indices"]}
    if args.cpu_only:
        atomic_json(args.output/"frozen_protocol.json",protocol)
        print(json.dumps(dict(status="frozen CPU protocol",cases=len(protocol["cases"]),contexts=len(protocol["groups"]),
                              fresh_image_budget=protocol["fresh_image_budget"],primary_rays_per_pass=protocol["primary_ray_count_per_pass"],GPU_renders=0,model_boundary=False)))
        return
    assert args.protocol and json.loads(args.protocol.read_text())==protocol,"Frozen protocol changed"
    try:
        run(args,contexts,protocol,producer_started)
    except BaseException as error:
        path=args.output/"live_input_training.json"
        if path.exists():
            value=json.loads(path.read_text());value.update(status="failed",error_type=type(error).__name__,error=str(error))
            atomic_json(path,value)
        raise


if __name__=="__main__":
    main()
