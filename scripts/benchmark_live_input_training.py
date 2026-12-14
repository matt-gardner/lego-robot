"""Bounded real SmolVLA SFT consuming fresh Metal renders of unqualified Rust states.

Run ONLY through sync_gpu_dashboard.py --local --launch-command prepared.json.
Captured RGB baseline vs serial on-demand RGB share states, labels, seeds and model.
No stored PNG reads, no online RL, no checkpoint/admission output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import resource
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.cloud_checkpoint import atomic_json
from so101.control_model.live_rust_input import (
    LiveRustDataset, map_rust_state, tensor_hash, verify_consumed_images, instrumented_renderer, observe_entity_forward,
)
from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.robot_sim import BeamSimulation


def capture(args):
    # The optional maintained extension must already be built/installed. Never install here.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rust/legophys"))
    from mjcf_scene import load
    from legophys import World

    trace = json.loads(args.trace.read_text())
    family = args.trace.parents[2] / "families" / Path(trace["entry"]["root"]).name
    xml = family / "model.xml"
    if hashlib.sha256(xml.read_bytes()).hexdigest() != trace["entry"]["files_sha256"]["model.xml"]:
        raise ValueError("Scene XML differs from source command trace")
    assets = args.data_root / "lego-canonical/piles/assets/robot-model/assets"
    start = trace["rows"][0]["pre_qpos"]
    started = time.perf_counter()
    world, names, _, dt = load(xml, assets, start)
    if world.dt != dt:
        raise ValueError("Rust timestep differs from compiled scene")
    source = ET.parse(xml)
    source.find("compiler").set("meshdir", str(assets))
    model = mj.MjModel.from_xml_string(ET.tostring(source.getroot(), encoding="unicode"))
    # Visual labels use the same zero-MSAA scene/FK as the live RGB, not recorded labels.
    model.vis.quality.offsamples = 0
    sim = BeamSimulation(model=model, object_names=tuple(names), distractor_names=())
    target = trace["parent_task_id"].split(":")[-2]
    if target not in names:
        raise ValueError("Command target missing from Rust named objects")
    sim.active_target = target
    sim.command_entities = [(target, "object")]
    sim.hide_unseen_centers = True
    ticks = round(1 / trace["fps"] / dt)
    if abs(ticks * dt - 1 / trace["fps"]) > 1e-10:
        raise ValueError("Trace frame rate does not match Rust ticks")
    # Explicit bounded open-loop replay; intentionally no settling/success qualification.
    rows = []
    snapshot = world.save()
    for i, recorded in enumerate(trace["rows"][:args.state_count]):
        physics_time = world.time
        qpos = map_rust_state(world, model, sim.data, names)
        labels = sim._recording_command_labels()
        encoded_action = sim.encode(np.asarray(recorded["goal_radians"]))
        state = sim.encode(np.asarray(world.joints()))
        state_id = hashlib.sha256(qpos.tobytes() + encoded_action.tobytes()).hexdigest()
        before = time.perf_counter()
        world.control(recorded["goal_radians"])
        world.step(ticks)
        physics_seconds = time.perf_counter() - before
        rows.append(dict(index=i, qpos=qpos.tolist(), state=state.tolist(),
                         action=encoded_action.tolist(), phase=recorded["phase"],
                         state_id=state_id, physics_time_s=physics_time,
                         physics_step_seconds=physics_seconds, **labels))
    # Exact reset/action continuity: snapshot must reproduce the first transition.
    copy = World.restore(snapshot)
    copy.control(trace["rows"][0]["goal_radians"])
    copy.step(ticks)
    reset_pose = map_rust_state(copy, model, sim.data, names)
    if len(rows) < 6:
        raise ValueError("At least six Rust states required")
    np.testing.assert_array_equal(reset_pose, rows[1]["qpos"])
    sim.close()
    return model, rows, {"capture_seconds": time.perf_counter()-started,
                         "physics_seconds": sum(row["physics_step_seconds"] for row in rows),
                         "physics_dt_s": dt, "ticks_per_action": ticks,
                         "reset_transition_exact": True, "target": target,
                         "physics_time_origin": "actual World.time (Rust ticks), origin at compiler reset",
                         "qualification": "unqualified open-loop command replay; no success claim"}


def run(args):
    root = Path(__file__).resolve().parents[1] / "outputs"
    if (not args.benchmark_only_allow_unadmitted or not args.output.resolve().is_relative_to(root.resolve())
            or args.output.resolve() == root.resolve()):
        raise ValueError("Requires explicit benchmark-only opt-in and destination within outputs/")
    if not 6 <= args.steps <= 20 or args.batch_size != 2 or args.state_count < 6 or args.state_count > 32:
        raise ValueError("Use batch2, >=6 updates (first warmup), 6..32 captured states")
    if args.samples < 1:
        raise ValueError("Samples per pixel must be positive")
    if not torch.backends.mps.is_available():
        raise RuntimeError("Actual MPS required")
    if __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError("CPU fallback must not be enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "benchmark_only.json", {"benchmark_only": True, "checkpoint": False})
    startup = time.perf_counter()
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
        model, rows, capture_profile = capture(args)
    atomic_json(args.output / "rust_states.json", {"benchmark_only": True, "rows": rows, **capture_profile})
    profile = json.loads(DEFAULT_PROFILE.read_text())
    profile.update(samples=args.samples, threads=1)
    renderer = instrumented_renderer(model, profile)
    dataset = LiveRustDataset(rows, renderer, model, mj.MjData(model), horizon=50)
    from so101.train_entity_sim import SmolVLAPolicy, EntityModelConfig, attach_entity_modules, supervised_batch_losses
    # Same initialization for both configurations, including CPU/device RNG and new entity modules.
    log = {"kind": "sft-live-input-benchmark", "benchmark_only": True,
           "status": "starting", "steps": [], "capture": capture_profile,
           "scope": "on-demand SFT over pre-recorded Rust states; NOT online RL",
           "hypothesis": "Live render scene-update/readback dominates data time; captured baseline isolates cost.",
           "falsifier": "If optimizer dominates wall time, renderer prefetch cannot materially improve throughput.",
           "dedup_hypothesis": "8 history slots share 6 Rust states. Batch-local coalescing should cut render work25% and update wall about12%; no cross-update reuse.",
           "dedup_falsifier": "Reject if median update improvement is below5% or provenance/labels do not match.",
           "run_config": {**vars(args), "output": str(args.output), "trace": str(args.trace),
                          "data_root": str(args.data_root), "variant": renderer.variant, "device": "mps"}}
    indices = [3, 5]
    np.random.seed(61000)
    baseline = default_collate([dataset[i] for i in indices])
    baseline_records = list(dataset.render_records)
    verify_consumed_images(baseline, baseline_records)
    import cv2
    preview = (baseline["images"][-1, -1].permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
    if not cv2.imwrite(str(args.output / "consumed_input_preview.png"), preview[:, :, ::-1]):
        raise RuntimeError("Could not save consumed-image evidence preview")
    atomic_json(args.output / "live_input_training.json", log)
    for mode in args.modes:
        mode_started = time.perf_counter()
        random.seed(61000); np.random.seed(61000); torch.manual_seed(61000)
        torch.mps.manual_seed(61000)
        policy = SmolVLAPolicy.from_pretrained(args.pretrained)
        entity_config = EntityModelConfig(history_steps=4, depth_input=True)
        attach_entity_modules(policy, entity_config)
        policy = policy.to("mps").train()
        policy.model.vlm_with_expert.lm_expert.float()
        parameters = [p for p in policy.parameters() if p.requires_grad]
        # Preserve the production pretrained model's declared freeze policy; never freeze more.
        parameter_report = {"trainable": sum(p.numel() for p in parameters),
                            "frozen": sum(p.numel() for p in policy.parameters() if not p.requires_grad)}
        optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-10)
        probe = policy.model.action_out_proj.weight
        original = probe.detach().clone()
        previous = original.clone()
        torch.mps.synchronize()
        log.setdefault("startup_seconds", time.perf_counter()-startup)
        log.setdefault("mode_initialization_seconds", {})[mode] = time.perf_counter()-mode_started
        log["status"] = "training"
        for step in range(1, args.steps+1):
            started = time.perf_counter()
            if mode == "captured":
                batch, records = baseline, baseline_records
            else:
                before = len(dataset.render_records)
                dataset.begin_batch(reuse_history=mode == "live-dedup")
                np.random.seed(61000)  # one entity, but retain exact order/labels if expanded
                batch = default_collate([dataset[i] for i in indices])
                records = dataset.render_records[before:]
            hashes = verify_consumed_images(batch, records)
            expected_device_hash = tensor_hash(batch["images"])
            pixel_mse_vs_captured = float((batch["images"]-baseline["images"]).square().mean())
            for key in ("actions", "history_state", "history_action", "future_box"):
                torch.testing.assert_close(batch[key], baseline[key], rtol=0, atol=0)
            data_end = time.perf_counter()
            instrumentation = {}
            # Verify the actual production forward_entity method boundary, not Module.__call__.
            boundary = {}
            optimizer.zero_grad(set_to_none=True)
            torch.mps.synchronize(); forward_start = time.perf_counter()
            with observe_entity_forward(policy.model, boundary):
                losses, _, _ = supervised_batch_losses(
                    policy, batch, entity_config, "mps", "known", False, 1., 1., 1., 1.,
                    micro_batch_size=2, benchmark_profile=instrumentation)
            torch.mps.synchronize(); forward_end = time.perf_counter()
            if instrumentation["device_input_sha256"] != expected_device_hash:
                raise AssertionError("MPS input tensor differs from rendered batch")
            if boundary["forward_image_sha256"] != instrumentation["prepared_image_sha256"]:
                raise AssertionError("Prepared live images were not consumed by policy.model.forward_entity")
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite optimizer loss")
            loss.backward()
            torch.mps.synchronize(); backward_end = time.perf_counter()
            gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
            if not np.isfinite(gradient) or gradient <= 0:
                raise FloatingPointError("Invalid/zero gradients")
            optimizer.step()
            torch.mps.synchronize(); optimizer_end = time.perf_counter()
            delta = float((probe-previous).abs().max())
            cumulative_delta = float((probe-original).abs().max())
            previous.copy_(probe.detach())
            if not np.isfinite(delta) or delta <= 0:
                raise AssertionError("No actual action-output parameter update")
            fresh_count = sum(not r["reused_in_batch"] for r in records) if mode != "captured" else 0
            row = {"mode": mode, "step": step, "warmup": step == 1,
                   "loss": float(loss.detach()), "gradient_norm": gradient,
                   "pixel_mse_vs_captured": pixel_mse_vs_captured,
                   "parameter_max_abs_change": delta, "parameter_cumulative_max_abs_change": cumulative_delta,
                   "step_seconds": optimizer_end-started,
                   "data_seconds": data_end-started, "forward_including_preprocess_seconds": forward_end-forward_start,
                   "forward_compute_seconds": max(0., forward_end-forward_start
                       -instrumentation["image_transfer_seconds"]
                       -instrumentation["input_hash_seconds"]
                       -instrumentation["preprocess_tokenize_other_transfer_seconds"]
                       -instrumentation["prepared_hash_seconds"]-boundary["forward_boundary_hash_seconds"]),
                   "backward_seconds": backward_end-forward_end, "optimizer_clip_seconds": optimizer_end-backward_end,
                   "samples_per_second": 2/(optimizer_end-started), "history_frames": len(records),
                   "fresh_frames_per_second": fresh_count/(optimizer_end-started),
                   "actual_fresh_frames": fresh_count,
                   "render_seconds": sum(r["scene_render_readback_seconds"] for r in records) if mode != "captured" else 0,
                   "render_ids": [r["render_id"] for r in records], "input_image_sha256": hashes,
                   "provenance": records, **instrumentation, **boundary, **parameter_report,
                   "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
                   "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
                   "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   "physics_seconds_this_update": 0, "ipc_queue_wait_seconds": 0,
                   "completed_at": time.time()}
            log["steps"].append(row)
            atomic_json(args.output / "live_input_training.json", log)
            print(json.dumps({k:v for k,v in row.items() if k not in (
                "provenance", "input_image_sha256", "forward_image_sha256", "prepared_image_sha256")}), flush=True)
            del losses, loss
        del optimizer, parameters, original, previous, probe, policy
        import gc
        gc.collect(); torch.mps.empty_cache()
    log["status"] = "completed"
    atomic_json(args.output / "live_input_training.json", log)
    summary = {"benchmark_only": True, "scope": log["scope"], "capture": capture_profile,
               "results": []}
    for mode in args.modes:
        measured = [r for r in log["steps"] if r["mode"] == mode and not r["warmup"]]
        summary["results"].append({"mode": mode, "measured_updates": len(measured),
            **{key: statistics.median(r[key] for r in measured) for key in (
                "step_seconds", "data_seconds", "forward_including_preprocess_seconds",
                "backward_seconds", "optimizer_clip_seconds", "samples_per_second",
                "forward_compute_seconds", "fresh_frames_per_second", "render_seconds")}})
    atomic_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pretrained", default="lerobot/smolvla_base")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--state-count", type=int, default=8)
    p.add_argument("--modes", choices=("captured", "live", "live-dedup"), nargs="+", default=["captured", "live"])
    p.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
