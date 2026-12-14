"""Bounded Rust→Metal→production policy→Rust; online-collected scripted-target SFT.

Benchmark-only: old command traces supply scripted targets, not qualified experts.
No policy-gradient RL, accepted checkpoint, admission bypass or stored-image input.
Launch ONLY via sync_gpu_dashboard.py --local --launch-command prepared.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.cloud_checkpoint import atomic_json
from so101.control_model.live_rust_input import instrumented_renderer, tensor_hash, verify_consumed_images, observe_entity_forward
from so101.control_model.rust_online import RustOnlineLoop, OnlineTeacherDataset
from so101.evaluate_entity_sim import EntityPolicy
from so101.pathtrace_pile import DEFAULT_PROFILE
from so101.robot_sim import BeamSimulation
from so101.train_entity_sim import SmolVLAPolicy, EntityModelConfig, attach_entity_modules, supervised_batch_losses


def load_scene(trace_path, data_root):
    from legophys.mjcf_scene import load
    trace = json.loads(trace_path.read_text())
    xml = trace_path.parents[2] / "families" / Path(trace["entry"]["root"]).name / "model.xml"
    if hashlib.sha256(xml.read_bytes()).hexdigest() != trace["entry"]["files_sha256"]["model.xml"]:
        raise ValueError("Scene XML hash differs from command fixture")
    source = ET.parse(xml)
    # Installed 0.2 compiler does not yet reject all flags: fail closed here.
    if source.findall(".//flag") or source.findall(".//flex") or source.findall(".//plugin"):
        raise ValueError("Unsupported scene flags/flex/plugin")
    assets = data_root / "lego-canonical/piles/assets/robot-model/assets"
    world, names, _, dt = load(xml, assets, trace["rows"][0]["pre_qpos"])
    source.find("compiler").set("meshdir", str(assets))
    model = mj.MjModel.from_xml_string(ET.tostring(source.getroot(), encoding="unicode"))
    model.vis.quality.offsamples = 0
    sim = BeamSimulation(model=model, object_names=tuple(names), distractor_names=())
    target = trace["parent_task_id"].split(":")[-2]
    if target not in names:
        raise ValueError("Unknown target")
    sim.active_target, sim.command_entities, sim.hide_unseen_centers = target, [(target, "object")], True
    if len(names) != 20:
        raise ValueError("Initial benchmark supports only explicit 20-part mixed scene fixtures")
    return trace, world, sim, names, target, round(1 / trace["fps"] / dt)


def normalization_from_script(trace, sim):
    # Training fixture only, locked before policy visits any state; never held-out statistics.
    states = np.asarray([sim.encode(np.asarray(r["pre_qpos"][:6])) for r in trace["rows"]])
    actions = np.asarray([sim.encode(np.asarray(r["goal_radians"])) for r in trace["rows"]])
    return {"state_mean": states.mean(0).tolist(), "state_std": np.maximum(states.std(0), 1).tolist(),
            "action_mean": actions.mean(0).tolist(), "action_std": np.maximum(actions.std(0), 1).tolist()}


def controller_for(policy, config, normalization, loop, seed):
    controller = EntityPolicy(Path("BENCHMARK_NO_CHECKPOINT"), "mps", True,
                              loaded_policy=(policy, config, normalization))
    controller.reset(loop, seed)
    return controller


def policy_decision(controller, loop):
    started = time.perf_counter()
    inputs = controller.command_inputs(loop, "grasp", [(loop.target, "object")])
    # Verify RAW production command_inputs against every actual Rust-rendered history image.
    raw_hash = tensor_hash(torch.from_numpy(np.stack(controller.images)).permute(0, 3, 1, 2).float()/255)
    indices = np.arange(len(loop.observations)-controller.config.history_steps, len(loop.observations)).clip(0)
    expected_u8 = [loop.observations[i]["image_u8_sha256"] for i in indices]
    if [hashlib.sha256(image.tobytes()).hexdigest() for image in controller.images] != expected_u8:
        raise AssertionError("Policy history differs from fresh Rust observations")
    prepared_hashes = [tensor_hash(image) for image in inputs[0]]
    called = {}
    original = controller.policy.model.sample_actions_entity
    def observed(*args, **kwargs):
        called["hashes"] = [tensor_hash(image) for image in args[0]]
        called["devices"] = [str(image.device) for image in args[0]]
        return original(*args, **kwargs)
    with torch.inference_mode(), patch.object(controller.policy.model, "sample_actions_entity", observed):
        prediction = controller.policy.model.sample_actions_entity(*inputs)[0]
        normalized = prediction[0, 0, :6].float().cpu().numpy()
        encoded = normalized*controller.action_std + controller.action_mean
    torch.mps.synchronize()
    if called.get("hashes") != prepared_hashes:
        raise AssertionError("Production action sampler did not consume prepared live images")
    return encoded, {"policy_seconds": time.perf_counter()-started,
                     "history_raw_image_sha256": raw_hash, "prepared_image_sha256": prepared_hashes,
                     "sampler_image_devices": called["devices"], "sampler_boundary": "sample_actions_entity",
                     "normalized_policy_prediction": normalized.tolist(),
                     "denormalized_policy_target_encoded": encoded.tolist()}


def optimize(policy, config, optimizer, dataset, indices, parameters):
    started = time.perf_counter()
    before = len(dataset.render_records)
    dataset.begin_batch(reuse_history=True)
    batch = default_collate([dataset[i] for i in indices])
    records = dataset.render_records[before:]
    hashes = verify_consumed_images(batch, records)
    expected_hash = tensor_hash(batch["images"])
    profile, boundary = {}, {}
    probe = policy.model.action_out_proj.weight
    previous = probe.detach().clone()
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    data_done = time.perf_counter()
    with observe_entity_forward(policy.model, boundary):
        losses, _, _ = supervised_batch_losses(policy, batch, config, "mps", "known", False,
            1., 1., 0., 0., micro_batch_size=2, benchmark_profile=profile)
    # Only current scripted target. Future visual labels are NOT counterfactual teacher labels.
    loss = losses["action_loss"]
    torch.mps.synchronize(); forward_done = time.perf_counter()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite action SFT loss")
    if profile["device_input_sha256"] != expected_hash or boundary["forward_image_sha256"] != profile["prepared_image_sha256"]:
        raise AssertionError("Production training did not consume freshly rendered tensors")
    loss.backward()
    torch.mps.synchronize(); backward_done = time.perf_counter()
    gradient = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
    if not np.isfinite(gradient) or gradient <= 0:
        raise FloatingPointError("Nonfinite/zero gradients")
    optimizer.step()
    torch.mps.synchronize(); done = time.perf_counter()
    delta = float((probe.detach()-previous).abs().max())
    if not np.isfinite(delta) or delta <= 0:
        raise AssertionError("Action output weights unchanged")
    return {"loss": float(loss.detach()), "gradient_norm": gradient, "parameter_max_abs_change": delta,
            "step_seconds": done-started, "data_seconds": data_done-started,
            "forward_seconds": forward_done-data_done, "backward_seconds": backward_done-forward_done,
            "optimizer_seconds": done-backward_done, "input_image_sha256": hashes,
            "render_seconds": sum(r["scene_render_readback_seconds"] for r in records),
            "render_records": records, "input_boundary": boundary, "input_profile": profile}


def run(args):
    root = Path(__file__).resolve().parents[1]/"outputs"
    if not args.benchmark_only_allow_unadmitted or not args.output.resolve().is_relative_to(root) or args.output.resolve() == root:
        raise ValueError("Requires explicit benchmark-only opt-in inside repository outputs/")
    if not 4 <= args.decisions <= 20 or args.decisions % 2 or not 1 <= args.eval_decisions <= 20 or args.samples != 64:
        raise ValueError("Bounded benchmark requires 4..20 even decisions, 1..20 eval, 64spp")
    if not torch.backends.mps.is_available() or __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise RuntimeError("Native MPS required without CPU fallback")
    args.output.mkdir(parents=True, exist_ok=False)
    args.output_created_this_process = True
    atomic_json(args.output/"benchmark_only.json", {"benchmark_only": True, "checkpoint": False})
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.mps.manual_seed(args.seed)
    started = time.perf_counter()
    log = {"kind": "rust-online-scripted-target-sft", "status": "starting", "benchmark_only": True,
           "scope": "Closed-loop policy dynamics + online-collected scripted-target SFT; NOT policy-gradient RL or task learning proof",
           "steps": [], "episodes": [], "samples": args.samples, "queue_seconds": 0.,
           "queue_scope": "serial loop; no prefetch queue", "checkpoint": False}
    path = args.output/"live_input_training.json"
    atomic_json(path, log)
    trace, world, sim, names, target, ticks = load_scene(args.trace, args.data_root)
    eval_trace, ew, es, en, et, ek = load_scene(args.eval_trace, args.data_root)
    if Path(eval_trace["entry"]["root"]).name == Path(trace["entry"]["root"]).name:
        raise ValueError("Held-out evaluation requires a different scene family")
    np.testing.assert_array_equal(sim.limits, es.limits)
    if world.mapping()["joint_names"] != ew.mapping()["joint_names"]:
        raise ValueError("Train/eval joint-name mapping differs")
    if len(trace["rows"]) < args.decisions:
        raise ValueError("Not enough scripted target rows")
    normalization = normalization_from_script(trace, sim)
    policy = SmolVLAPolicy.from_pretrained(args.pretrained)
    config = EntityModelConfig(history_steps=4, depth_input=True)
    attach_entity_modules(policy, config)
    policy.to("mps"); policy.model.vlm_with_expert.lm_expert.float()
    parameters = [p for p in policy.parameters() if p.requires_grad]
    log["parameters"] = {"trainable": sum(p.numel() for p in parameters),
                         "frozen": sum(p.numel() for p in policy.parameters() if not p.requires_grad),
                         "production_freeze_policy_unchanged": True}
    optimizer = torch.optim.AdamW(parameters, lr=1e-5, weight_decay=1e-10)
    profile = json.loads(DEFAULT_PROFILE.read_text()); profile.update(samples=args.samples, threads=1)
    renderer = instrumented_renderer(sim.model, profile)
    loop = RustOnlineLoop(world, sim, names, renderer, ticks, target, trace["fps"])
    (args.output/"train.initial.snapshot").write_bytes(loop.initial_snapshot)
    loop.observe()
    controller = controller_for(policy, config, normalization, loop, args.seed)
    initial_action = loop.state().tolist()
    rows = []
    log.update(status="training", startup_seconds=time.perf_counter()-started, normalization=normalization,
               physics=loop.identity, source_trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest())
    atomic_json(path, log)
    for i in range(args.decisions):
        decision_started = time.perf_counter()
        policy.eval()
        action, inference = policy_decision(controller, loop)
        transition = loop.advance(action)
        teacher = sim.encode(np.asarray(trace["rows"][i]["goal_radians"]))
        rows.append({**loop.observations[-1], "action": teacher.tolist(),
                     "executed_action": transition["executed_action"]})
        loop.observe()
        controller.observe(loop, np.asarray(transition["executed_action"]))
        transition.update(inference, total_decision_seconds=time.perf_counter()-decision_started)
        if i % 2 == 1:
            dataset = OnlineTeacherDataset(rows, renderer, sim.model, mj.MjData(sim.model),
                policy.config.chunk_size, normalization, initial_action)
            result = optimize(policy, config, optimizer, dataset, [i-1, i], parameters)
            result.update(step=len(log["steps"])+1, online_decisions=i+1,
                          objective="current scripted action target only; nonexpert, auxiliary labels not optimized")
            log["steps"].append(result)
            print(json.dumps({k:result[k] for k in ("step", "loss", "gradient_norm", "parameter_max_abs_change")} ), flush=True)
        log["episodes"] = [{"split": "train", "transitions": loop.transitions,
                            "observations": loop.observations, "snapshot_sha256": loop.snapshot_sha256}]
        atomic_json(path, log)
    replay_started = time.perf_counter()
    log["episodes"][0]["reset_parity"] = loop.verify_reset_replay()
    log["episodes"][0]["reset_replay_seconds"] = time.perf_counter()-replay_started
    atomic_json(path, log)
    # Separate held-out FAMILY. No labels/normalization/gradients from evaluation.
    er = instrumented_renderer(es.model, profile)
    evaluation = RustOnlineLoop(ew, es, en, er, ek, et, eval_trace["fps"])
    (args.output/"eval.initial.snapshot").write_bytes(evaluation.initial_snapshot)
    evaluation.observe()
    controller = controller_for(policy, config, normalization, evaluation, args.seed+1)
    policy.eval()
    for _ in range(args.eval_decisions):
        action, inference = policy_decision(controller, evaluation)
        transition = evaluation.advance(action)
        transition.update(inference)
        evaluation.observe()
        controller.observe(evaluation, np.asarray(transition["executed_action"]))
    replay_started = time.perf_counter()
    eval_parity = evaluation.verify_reset_replay()
    log["episodes"].append({"split": "held-out-family", "family": Path(eval_trace["entry"]["root"]).name,
                            "transitions": evaluation.transitions, "observations": evaluation.observations,
                            "reset_parity": eval_parity, "reset_replay_seconds": time.perf_counter()-replay_started})
    log.update(status="completed", total_seconds=time.perf_counter()-started,
               held_out_success=bool(evaluation.grade.success and not evaluation.grade.wrong_object),
               held_out_simulated_seconds=args.eval_decisions/eval_trace["fps"],
               task_learning_claim=False, mps_driver_allocated_bytes=torch.mps.driver_allocated_memory())
    atomic_json(path, log)
    atomic_json(args.output/"summary.json", {k:v for k,v in log.items() if k not in ("episodes", "steps")})
    sim.close(); es.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--eval-trace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--decisions", type=int, default=6)
    p.add_argument("--eval-decisions", type=int, default=12)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=62001)
    p.add_argument("--pretrained", default="lerobot/smolvla_base")
    p.add_argument("--benchmark-only-allow-unadmitted", action="store_true")
    args = p.parse_args()
    args.output_created_this_process = False
    with patch.object(mj, "mj_step", side_effect=AssertionError("MuJoCo dynamics forbidden")):
        try:
            run(args)
        except Exception as error:
            path = args.output/"live_input_training.json"
            if args.output_created_this_process and path.exists():
                log = json.loads(path.read_text())
                log.update(status="error", error=f"{type(error).__name__}: {error}")
                atomic_json(path, log)
            raise
