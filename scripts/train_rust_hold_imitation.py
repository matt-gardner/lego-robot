"""One bounded benchmark-only SFT experiment on pinned numerical HOLD demonstrations.

Recorded Rust0.3 kinematics→derived real wrist RGB→production SmolVLA SFT. No new
local dynamics or native snapshot compatibility; no policy hold/task success claim.
All training launches use sync_gpu_dashboard.py --local --launch-command.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.cloud_checkpoint import atomic_json
from so101.rust_state_dataset import RustStateCorpus, LIMITED_SCOPE, digest, canonical
from so101.rust_wrist_dataset import RustWristCorpus
from so101.control_model.rust_hold_input import prepare_episode, training_normalization, WristHoldDataset, close_gl_phase
from so101.control_model.live_rust_input import instrumented_renderer, verify_consumed_images, tensor_hash, observe_entity_forward


def batch(dataset, indices):
    start = len(dataset.render_records)
    dataset.begin_batch(reuse_history=True)
    value = default_collate([dataset[i] for i in indices])
    records = dataset.render_records[start:]
    verify_consumed_images(value, records)
    return value, records


def persist_batch_preview(value, records, output):
    """Persist actual normalized batch pixels, not a separate same-seed proof render."""
    import cv2
    image = value["images"][-1, -1].detach().cpu()
    pixels = (image.permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
    restored = torch.from_numpy(pixels.copy()).permute(2, 0, 1).float()/255
    if tensor_hash(restored) != tensor_hash(image):
        raise AssertionError("Preview quantization changed actual forward-input tensor")
    if not cv2.imwrite(str(output), pixels[:, :, ::-1]):
        raise RuntimeError("Could not persist actual batch-boundary preview")
    return {"file": output.name, "png_sha256": digest(output),
            "actual_image_tensor_sha256": tensor_hash(image),
            "render_id": records[-1]["render_id"], "state_id": records[-1]["state_id"],
            "scope": "actual batch-boundary tensor; forward consumption independently checked"}


def loss_for(policy, config, value):
    from so101.train_entity_sim import supervised_batch_losses
    instrumentation, boundary = {}, {}
    with observe_entity_forward(policy.model, boundary):
        losses, _, _ = supervised_batch_losses(policy, value, config, "mps", "known", False,
            1., 1., 1., 1., micro_batch_size=2, benchmark_profile=instrumentation)
    if (tensor_hash(value["images"]) != instrumentation["device_input_sha256"]
            or boundary["forward_image_sha256"] != instrumentation["prepared_image_sha256"]):
        raise AssertionError("Production policy did not consume actual live-render tensors")
    return losses, instrumentation, boundary


def evaluate(policy, config, dataset):
    # Fixed held-out states+flow noise, independent from training RNG/statistics.
    python, numpy = random.getstate(), np.random.get_state()
    cpu, mps = torch.random.get_rng_state(), torch.mps.get_rng_state()
    prior_mode = policy.training
    values = []
    policy.eval()
    try:
        random.seed(63500); np.random.seed(63500); torch.manual_seed(63500); torch.mps.manual_seed(63500)
        with torch.no_grad():
            for indices in ([20, 45], [75, 95]):
                value, records = batch(dataset, indices)
                losses, _, boundary = loss_for(policy, config, value)
                values.append({"indices": indices, "losses": {k:float(v) for k,v in losses.items()},
                               "render_records": records, "input_boundary": boundary})
    finally:
        random.setstate(python); np.random.set_state(numpy)
        torch.random.set_rng_state(cpu); torch.mps.set_rng_state(mps); policy.train(prior_mode)
    return {"scope": "held-out-family supervised imitation losses ONLY, NOT policy execution success",
            "batches": values, "mean_losses": {key:float(np.mean([v["losses"][key] for v in values]))
                                                   for key in values[0]["losses"]}}


def metal_sensor_proof(renderer, sim, rows, *, segmentation_mask, mask_state_id, index=74):
    """Check actual Metal sensor rays against wrist calibration AND target geometry."""
    from so101.rust_wrist_bridge import camera_point_from_calibration
    import cv2
    row = rows[index]
    sim.data.qpos[:] = row["qpos"]; sim.data.qvel[:] = 0; mj.mj_forward(sim.model, sim.data)
    if mask_state_id != row["state_id"]:
        raise AssertionError("Segmentation mask was not captured at the exact sensor-check pose")
    mask = segmentation_mask
    # Never call GL after Metal initialization: graphics contexts must not interleave.
    interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    points = np.argwhere(interior)
    if len(points) < 8:
        raise AssertionError("Need actual interior target segmentation pixels, not projected bounds")
    pixels = renderer.render(sim.data, index)
    if pixels.shape != (240, 320, 3):
        raise AssertionError("Actual Metal film resolution changed")
    sensor = renderer.scene.sensors()[0]
    camera = row["camera"]
    origin = np.asarray(camera["position_m"])
    rotation = np.column_stack([camera["right"], camera["up"], -np.asarray(camera["forward"])])
    geoms = set(np.flatnonzero(sim.model.geom_bodyid == sim.model.body(sim.active_target).id))
    hits = []
    for i in np.linspace(0, len(points)-1, 8).astype(int):
        y, x = points[i]; uv = [(float(x)+.5)/320, (float(y)+.5)/240]
        ray, _ = sensor.sample_ray(0., .5, renderer.mi.Point2f(uv), renderer.mi.Point2f([.5, .5]))
        ray_o = np.asarray(ray.o).reshape(3).astype(np.float64)
        ray_d = np.asarray(ray.d).reshape(3).astype(np.float64)
        expected = rotation@camera_point_from_calibration(uv, 1., camera)
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(ray_d, expected, atol=2e-6, rtol=0)
        geom = np.asarray([-1], dtype=np.int32)
        distance = mj.mj_ray(sim.model, sim.data, ray_o, ray_d,
            mj.MjvOption().geomgroup, True, -1, geom)
        if distance < 0 or int(geom[0]) not in geoms:
            raise AssertionError(f"Actual Metal camera ray missed segmented target: {geom[0]}")
        hits.append({"pixel_xy": [int(x), int(y)], "geom_id": int(geom[0]), "distance_m": float(distance),
                     "sensor_ray_origin_m": ray_o.tolist(), "sensor_ray_direction": ray_d.tolist()})
    return pixels, {"frame_index": index, "actual_target_segmentation_pixels": int(mask.sum()),
        "actual_metal_sensor_target_ray_hits": hits, "actual_rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "film_width": 320, "film_height": 240, "samples": 64, "calibration": camera,
        "scope": "visible verified64cell representation; no original CAD identity claim"}


def run(args):
    root = Path(__file__).resolve().parents[1]/"outputs"
    if not args.benchmark_only_allow_unadmitted or not args.output.resolve().is_relative_to(root) or args.output.resolve() == root:
        raise ValueError("Explicit benchmark opt-in and repository outputs/<fresh-run> required")
    if args.steps != 6:
        raise ValueError("Single bounded diagnostic is six batch2 updates; no campaign scaling")
    args.output.mkdir(parents=True, exist_ok=False)
    args.output_created = True
    atomic_json(args.output/"benchmark_only.json", {"benchmark_only": True, "admitted": False, "checkpoint": False})
    started = time.perf_counter()
    log = {"kind": "rust-qualified-scope-hold-imitation", "benchmark_only": True, "admitted": False,
           "status": "preflight", "steps": [], "task_learning_claim": False, "policy_task_success": None,
           "scope": "state-only SFT on numerically qualified approach/closure/HOLD source tapes; NOT online RL/full grasp",
           "physics_seconds_during_training": 0., "native_snapshot_reset_used": False,
           "cold_start_dynamics_limitation": "source0.3 cold static manifold bug remains; no new local dynamics certified"}
    path = args.output/"live_input_training.json"; atomic_json(path, log)
    log["source_files_sha256"] = {str(file.relative_to(root.parent)): digest(file) for file in (
        Path(__file__).resolve(), root.parent/"src/so101/rust_wrist_dataset.py",
        root.parent/"src/so101/rust_wrist_bridge.py", root.parent/"src/so101/control_model/rust_hold_input.py")}
    physical = RustStateCorpus(args.manifest, args.manifest_sha256, scope=LIMITED_SCOPE)
    physical.require_train_validation()
    repo = Path(__file__).resolve().parents[1]
    corpus = RustWristCorpus(args.wrist_manifest, args.wrist_manifest_sha256, physical,
        data_root=args.data_root, renderer_source=repo/"src/so101/pathtrace_recordings.py",
        profile_source=repo/"src/so101/renderer_profiles/pile_pathtrace_v1.json")
    train_id, = physical.positives["train"]; val_id, = physical.positives["validation"]
    train_sim, train_rows, train_check = prepare_episode(corpus, train_id)
    val_sim, val_rows, val_check = prepare_episode(corpus, val_id)
    normalization = training_normalization(train_rows)
    proof = {"physical_manifest_sha256": physical.manifest_sha256, "wrist_manifest_sha256": corpus.sha256,
             "independent_physical_scope_audit": physical.summary, "derived_fk_audit": corpus.audit,
             "production_segmentation": [train_check, val_check], "normalization_train_only": normalization,
             "preflight_passed": True, "optimizer_updates": 0}
    atomic_json(args.output/"wrist_preflight.json", proof)
    log.update(preflight=proof, preprocessing_seconds=time.perf_counter()-started)
    atomic_json(path, log)
    if args.preflight_only:
        log.update(status="completed-preflight-only", total_seconds=time.perf_counter()-started)
        atomic_json(path, log); train_sim.close(); val_sim.close(); return
    if args.preflight_proof is None or args.preflight_proof_sha256 is None:
        raise ValueError("Training requires an independently inspected preflight proof file")
    if digest(args.preflight_proof) != args.preflight_proof_sha256:
        raise ValueError("Inspected preflight proof SHA256 mismatch")
    previous = json.loads(args.preflight_proof.read_text())
    if (previous.get("preflight_passed") is not True or previous["physical_manifest_sha256"] != physical.manifest_sha256
            or previous["wrist_manifest_sha256"] != corpus.sha256):
        raise ValueError("Preflight proof source/provenance mismatch")
    if not torch.backends.mps.is_available() or __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError("Native MPS required without CPU fallback")
    # CPU camera/FK/true-visibility contracts passed BEFORE the first Metal render/model update.
    close_gl_phase(train_sim); close_gl_phase(val_sim)
    log["graphics_ownership"] = "All pose-keyed segmentation labels/masks captured with GL current+offscreenFBO rebound before Metal; subsequent GL render callbacks forbidden. Interleaved online GL/Metal NOT validated."
    train_renderer = instrumented_renderer(train_sim.model, corpus.profile)
    val_renderer = instrumented_renderer(val_sim.model, corpus.profile)
    import cv2
    previews, sensor_checks = [], []
    for split, renderer, sim, rows in (("train", train_renderer, train_sim, train_rows),
                                      ("validation", val_renderer, val_sim, val_rows)):
        pixels, check = metal_sensor_proof(renderer, sim, rows, segmentation_mask=sim._hold_sensor_mask,
                                            mask_state_id=sim._hold_sensor_mask_state_id)
        cv2.imwrite(str(args.output/f"metal_sensorproof_{split}_wrist.png"), pixels[:, :, ::-1])
        sensor_checks.append({"split": split, **check})
    log["actual_metal_sensor_checks"] = sensor_checks; atomic_json(path, log)
    from so101.train_entity_sim import SmolVLAPolicy, EntityModelConfig, attach_entity_modules
    random.seed(63000); np.random.seed(63000); torch.manual_seed(63000); torch.mps.manual_seed(63000)
    policy = SmolVLAPolicy.from_pretrained(args.pretrained)
    config = EntityModelConfig(history_steps=4, depth_input=True); attach_entity_modules(policy, config)
    policy.to("mps"); policy.model.vlm_with_expert.lm_expert.float()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-10)
    log["parameters"] = {"trainable": sum(p.numel() for p in parameters),
                          "frozen": sum(p.numel() for p in policy.parameters() if not p.requires_grad),
                          "production_freeze_policy_unchanged": True}
    train = WristHoldDataset(train_rows, train_renderer, train_sim.model, mj.MjData(train_sim.model), policy.config.chunk_size, normalization)
    val = WristHoldDataset(val_rows, val_renderer, val_sim.model, mj.MjData(val_sim.model), policy.config.chunk_size, normalization)
    log["heldout_before"] = evaluate(policy, config, val)
    log.update(status="training", startup_seconds=time.perf_counter()-started); atomic_json(path, log)
    schedule = ([10, 30], [45, 60], [75, 90], [20, 100], [45, 80], [60, 105])
    for step, indices in enumerate(schedule, 1):
        begin = time.perf_counter(); value, records = batch(train, indices); data_done = time.perf_counter()
        exact_preview = persist_batch_preview(value, records, args.output/"actual_forward_input_step1.png") if step == 1 else None
        policy.train(); optimizer.zero_grad(set_to_none=True)
        probe = policy.model.action_out_proj.weight
        old = probe.detach().clone()
        losses, instrumentation, boundary = loss_for(policy, config, value)
        loss = losses["loss"]
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite loss")
        torch.mps.synchronize(); forward_done = time.perf_counter()
        loss.backward(); torch.mps.synchronize(); backward_done = time.perf_counter()
        gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
        if not np.isfinite(gradient) or gradient <= 0: raise FloatingPointError("Nonfinite/zero gradient")
        optimizer.step(); torch.mps.synchronize(); done = time.perf_counter()
        delta = float((probe.detach()-old).abs().max())
        if not np.isfinite(delta) or delta <= 0: raise AssertionError("No actual action-output weight change")
        record = {"step": step, "indices": indices, "losses": {k:float(v.detach()) for k,v in losses.items()},
            "gradient_norm": gradient, "parameter_max_abs_change": delta,
            "step_seconds": done-begin, "data_seconds": data_done-begin, "forward_seconds": forward_done-data_done,
            "backward_seconds": backward_done-forward_done, "optimizer_seconds": done-backward_done,
            "render_records": records, "input_profile": instrumentation, "input_boundary": boundary,
            "actual_input_preview": exact_preview}
        log["steps"].append(record); atomic_json(path, log)
        print(json.dumps({k:record[k] for k in ("step", "losses", "gradient_norm", "parameter_max_abs_change")}), flush=True)
    log["heldout_after"] = evaluate(policy, config, val)
    log.update(status="completed", total_seconds=time.perf_counter()-started,
               mps_driver_allocated_bytes=torch.mps.driver_allocated_memory(), policy_task_success=None,
               outcome="bounded HOLD-scope imitation diagnostic only; held-out losses do not establish control success")
    atomic_json(path, log)
    atomic_json(args.output/"summary.json", {k:v for k,v in log.items() if k not in ("steps", "preflight")})
    train_sim.close(); val_sim.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--wrist-manifest", type=Path, required=True)
    parser.add_argument("--wrist-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-proof", type=Path)
    parser.add_argument("--preflight-proof-sha256")
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    parser.add_argument("--pretrained", default="lerobot/smolvla_base")
    args = parser.parse_args(); args.output_created = False
    try:
        with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
            run(args)
    except Exception as error:
        path = args.output/"live_input_training.json"
        if args.output_created and path.exists():
            log = json.loads(path.read_text()); log.update(status="error", error=f"{type(error).__name__}: {error}"); atomic_json(path, log)
        raise
