from __future__ import annotations

import argparse
import atexit
import gc
import hashlib
import json
import logging
import math
import pickle
import random
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate
from torch.utils.checkpoint import checkpoint

from lerobot.policies.common.vla_utils import pad_vector

from so101.control_model.modeling_entity_smolvla import (
    load_smolvla,
    MOTION_KINDS,
    EntityModelConfig,
    attach_entity_modules,
    load_entity_checkpoint,
    prepare_history_images,
    save_entity_checkpoint,
)
from so101.control_model.blind_grasps import ROLL, first_good_frames, taught_joints
from so101.control_model.mask_head import MaskTraining, mask_losses, mask_target, picture_weights, share_now
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.cloud_checkpoint import atomic_json, validate_state
from so101.collection_sources import collection_sources, split_sources
from so101.episode_storage import require_training_admission
from so101.evaluate_entity_sim import EntityPolicy
from so101.robot_sim import BeamSimulation, MODEL_ROOT
from so101.resume_rng import DeviceRNGPlan, plan_device_rng, restore_device_rng
from so101.sft_view import SftView, current, is_sft_view, motion_statistics, same_normalization
from so101.train_trajectory_rl import CorpusEpisode, validation_metrics


def tokenize(tokenizer, texts: list[str], length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=length,
    )
    return encoded["input_ids"].to(device), encoded["attention_mask"].to(device).bool()


def linear_probability(
    step: int,
    start: float,
    end: float,
    decay_steps: int,
) -> float:
    if decay_steps <= 1:
        return end
    progress = min(max((step - 1) / (decay_steps - 1), 0), 1)
    return start + progress * (end - start)


def scheduled_learning_rate(step: int, steps: int, peak: float, schedule: str,
                            warmup_fraction: float = .1) -> float:
    if steps <= 0 or not 0 <= step <= steps or not math.isfinite(peak) or peak <= 0:
        raise ValueError("Learning-rate schedule requires valid steps and a finite positive peak")
    if schedule == "constant":
        return peak
    if schedule not in {"triangular", "warmup-constant"}:
        raise ValueError(f"Unknown learning-rate schedule: {schedule}")
    if steps < 2 or not math.isfinite(warmup_fraction) or not 0 < warmup_fraction < 1:
        raise ValueError("Warmup learning rate requires at least two steps and warmup fraction in (0,1)")
    peak_step = min(steps - 1, max(1, round(steps * warmup_fraction)))
    if schedule == "warmup-constant":
        return peak * min(step / peak_step, 1)
    return peak * (step / peak_step if step <= peak_step else (steps - step) / (steps - peak_step))


@contextmanager
def isolated_evaluation(policy, device):
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.random.get_rng_state()
    device_rng = (torch.mps.get_rng_state() if device == "mps"
                  else torch.cuda.get_rng_state() if device == "cuda" else None)
    was_training = policy.training
    try:
        policy.eval()
        yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.random.set_rng_state(cpu_rng)
        if device == "mps":
            torch.mps.set_rng_state(device_rng)
        elif device == "cuda":
            torch.cuda.set_rng_state(device_rng)
        policy.train(was_training)


def evaluate_without_training_rng(controller, sim, episodes, bounds, seed):
    with isolated_evaluation(controller.policy, controller.device):
        return validation_metrics(sim, controller, episodes, bounds, seed, 300, 16, .1)


def slice_supervised_inputs(inputs: tuple, start: int, end: int) -> tuple:
    return tuple(
        [tensor[start:end] for tensor in value] if isinstance(value, list)
        else value[start:end] if isinstance(value, torch.Tensor) else value
        for value in inputs
    )


def forward_supervised_batch(
    model, inputs: tuple, micro_batch_size: int = 16, hide_past: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if micro_batch_size <= 0 or micro_batch_size % 2:
        raise ValueError("Supervised microbatch size must be positive and even")
    batch_size = inputs[4].shape[0]
    if batch_size <= micro_batch_size:
        return model.forward_entity(*inputs, **({} if hide_past is None else {"hide_past": hide_past}))
    outputs = []
    for start in range(0, batch_size, micro_batch_size):
        end = min(start + micro_batch_size, batch_size)
        chunk = slice_supervised_inputs(inputs, start, end)
        hidden = {} if hide_past is None else {"hide_past": hide_past[start:end]}
        outputs.append(checkpoint(model.forward_entity, *chunk, use_reentrant=False, **hidden))
    # Reduce the concatenated outputs once: padding/entity weights stay identical
    # to a full batch, and clipping/Adam still happen once per optimizer update.
    return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs, strict=True))


def resume_training_log(saved: dict, requested_config: dict, step: int,
                        allow_device_migration: bool = False) -> dict:
    previous_interval = saved["run_config"]["validation_interval"]
    previous_config = dict(saved["run_config"])
    if previous_config.pop("contrast_coefficient", 0) != 0:
        raise ValueError("Cannot resume a checkpoint with the removed contrast objective enabled")
    for name in ("supervised_validation_probe", "retain_validation_checkpoints"):
        if name in requested_config:
            previous_config.setdefault(name, False)
    execution_defaults = {"gradient_accumulation": False, "micro_batch_size": 16, "off_path": 0., "box_to_base": 0., "depth_beta": DEPTH[0], "depth_weight": DEPTH[1], "hide_past": 0.,
                          "corrections": None, "corrections_batch": 0, "corrections_weight": 0., "corrections_groups": 0,
                          "corrections_closing": None, "corrections_at_decision": .5, "corrections_turned": 0, "same_state": None,
                          "corrections_newest": 0., "corrections_reserved": None, "corrections_instead": None, "learning_rate_fall": None, "rate_hold": 0., "average_last": 0, "image_layers": None, "image_rate": None, "image_warmup": 0, "picture_path": 1.,
                          "mask_weight": 0., "mask_to_base": 0., "mask_rate": None, "mask_far": 1., "mask_to_images": None, "seen_command": None, "goal_mask_weight": 0., "blind_grasps": None}
    if (requested_config.get('pile_sampler',{}).get('mode')=='parallel' and previous_config.get('batch_size')==1 and requested_config.get('batch_size')==8 and previous_config.get('pile_sampler')==requested_config['pile_sampler'] and saved.get('pile_consumed_cursor')==step):
        execution_defaults['batch_size']=1  # recorded boundary migration, not an optimizer reset
    if (previous_config.get('batch_size')==8 and requested_config.get('batch_size')==32 and requested_config.get('micro_batch_size')==32 and requested_config.get('pile_sampler',{}).get('mode')=='parallel' and previous_config.get('pile_sampler')==requested_config['pile_sampler'] and saved.get('ready_shuffle_contract')=='ready-pile-shuffle-v1' and saved.get('pile_consumed_cursor')==sum(r['batch_size'] for r in saved['steps'])):
        execution_defaults['batch_size']=8  # same admitted cohort; versioned sparse pass starts after committed prefix
    for name, default in execution_defaults.items():
        if name in requested_config:
            previous_config.setdefault(name, default)
    comparable = {**previous_config, "validation_interval": requested_config["validation_interval"]}
    for name in execution_defaults:
        if name in requested_config:
            comparable[name] = requested_config[name]
    device_changed = previous_config.get("device") != requested_config.get("device")
    if device_changed and allow_device_migration:
        comparable["device"] = requested_config["device"]
    if comparable != requested_config:
        raise ValueError("Resumed SFT configuration must match its recorded schedule and split")
    for name in execution_defaults:
        if name in requested_config and previous_config[name] != requested_config[name]:
            saved.setdefault("configuration_changes", []).append({
                "step": step, "setting": name, "from": previous_config[name],
                "to": requested_config[name],
            })
        if name in requested_config:
            saved["run_config"][name] = requested_config[name]
    if device_changed:
        saved.setdefault("configuration_changes", []).append({
            "step": step, "setting": "device", "from": previous_config["device"],
            "to": requested_config["device"],
        })
        saved["run_config"]["device"] = requested_config["device"]
    if previous_interval != requested_config["validation_interval"]:
        saved.setdefault("configuration_changes", []).append({
            "step": step, "setting": "validation_interval",
            "from": previous_interval, "to": requested_config["validation_interval"],
        })
        saved["run_config"]["validation_interval"] = requested_config["validation_interval"]
    saved["run_config"].pop("contrast_coefficient", None)
    for name in ("supervised_validation_probe", "retain_validation_checkpoints"):
        if name in requested_config:
            saved["run_config"][name] = requested_config[name]
    return saved


def save_training_state(
    path: Path,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    rng: np.random.Generator | None = None,
    log: dict | None = None,
    average=None,
    images=None,
    masks=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {
        "step": step,
        "model": {
            name: parameter.detach().cpu()
            for name, parameter in policy.named_parameters()
            if parameter.requires_grad and not any(part is not None and name in part.own for part in (images, masks))
        },
        "optimizer": optimizer.state_dict(),
    }
    if rng is not None:
        device = str(next(policy.parameters()).device).split(":")[0]
        state["rng"] = {
            "backend": device,
            "sampling": rng.bit_generator.state, "python": random.getstate(),
            "numpy": np.random.get_state(), "torch": torch.random.get_rng_state(),
            "device": (torch.mps.get_rng_state() if device == "mps"
                       else torch.cuda.get_rng_state() if device == "cuda" else None),
        }
    if log is not None:
        state["log"] = log
    if average is not None:
        state["average"] = average.state()
    if images is not None:
        state["image_parts"] = dict(images.state(), layers=policy.model.open_image_layers)
    if masks is not None:
        state["mask_head"] = masks.state()
    torch.save(state, temporary)
    temporary.replace(path)


def save_best_weights(path: Path, metrics: dict, save) -> bool:
    """Keep the weights whose sampled actions are closest to the recorded ones, in degrees, on this validation set."""
    record = path / "validation.json"
    if record.exists():
        best = json.loads(record.read_text())
        if best["set_id"] == metrics["set_id"] and best["action_error"]["arm_degrees"] <= metrics["action_error"]["arm_degrees"]:
            return False
    save(path)
    atomic_json(record, metrics)
    return True


def restore_training_state(
    state: dict,
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    rng: np.random.Generator,
    requested_config: dict,
    device_rng_plan: DeviceRNGPlan,
) -> dict:
    log = resume_training_log(
        state["log"], requested_config, int(state["step"]), device_rng_plan.migration,
    )
    named_parameters = dict(policy.named_parameters())
    with torch.no_grad():
        for name, value in state["model"].items():
            named_parameters[name].copy_(value.to(named_parameters[name].device))
    optimizer.load_state_dict(state["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = requested_config["learning_rate"]
    rng.bit_generator.state = state["rng"]["sampling"]
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.random.set_rng_state(state["rng"]["torch"].cpu())
    restore_device_rng(device_rng_plan, state, torch)
    return log


DEPTH = 1., 1.  # Where the depth loss turns from quadratic to linear, in log depth (.02 is 2%), and its weight. Scoring always uses these, so that runs compare.
# A third value, if given, is the weight of the told piece's mask; without it the mask is not part of the loss. A fourth says how many times
# a picture counts for the mask in which the piece is in view but far from the fingers.


def supervised_batch_losses(
    policy, batch, entity_config, device, depth_mode, matched_step,
    obstacle_input_probability, action_coefficient, box_coefficient,
    offscreen_center_coefficient,
    micro_batch_size=16, accumulate_gradients=False, benchmark_profile=None,
    window_seeds=None, sample_actions=False, inputs_only=False, loss_scale=1., depth=DEPTH,
):
    """Losses of one batch. ``window_seeds`` gives each window its own noise and returns a list, one
    loss dict per window, as if each had been a batch of one after seeding. ``sample_actions``
    returns the normalized action chunks the policy would run from that noise instead, ``inputs_only``
    what the model observes: the arguments of ``sample_actions_entity``. ``batch['hide_past']``, if given, marks the
    windows that show the model only the newest frame of the arm's history."""
    hide_past = batch.get("hide_past")
    if hide_past is not None and (accumulate_gradients or inputs_only):
        raise ValueError("The past cannot be hidden here")
    if micro_batch_size <= 0 or micro_batch_size % 2:
        raise ValueError("Supervised microbatch size must be positive and even")
    tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    batch_size = len(batch["task"])
    def benchmark_sync():
        if benchmark_profile is not None:
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()
    benchmark_sync()
    benchmark_started = time.perf_counter()
    images = batch["images"].to(device)
    benchmark_sync()
    if benchmark_profile is not None:
        benchmark_profile["image_transfer_seconds"] = time.perf_counter() - benchmark_started
        from so101.control_model.live_rust_input import tensor_hash
        audit_started = time.perf_counter()
        benchmark_profile["device_input_sha256"] = tensor_hash(images)
        benchmark_profile["input_hash_seconds"] = time.perf_counter() - audit_started
        benchmark_profile["device_input_device"] = str(images.device)
    benchmark_started = time.perf_counter()
    image_list, image_masks = prepare_history_images(policy, images)
    history_state = batch["history_state"].to(device)
    history_action = batch["history_action"].to(device)
    state = pad_vector(history_state[:, -1], policy.config.max_state_dim)
    actions = pad_vector(batch["actions"].to(device), policy.config.max_action_dim)
    task_tokens, task_mask = tokenize(
        tokenizer, list(batch["task"]), policy.config.tokenizer_max_length, device
    )
    role_columns = batch["roles"]
    role_texts = [
        role_columns[entity][sample]
        for sample in range(batch_size)
        for entity in range(entity_config.max_entities)
    ]
    role_tokens, role_mask = tokenize(
        tokenizer, role_texts, entity_config.role_token_length, device
    )
    role_tokens = role_tokens.reshape(batch_size, entity_config.max_entities, -1)
    role_mask = role_mask.reshape(batch_size, entity_config.max_entities, -1)
    obstacle_slots = torch.tensor([
        [role_columns[entity][sample] == "obstacle"
         for entity in range(entity_config.max_entities)]
        for sample in range(batch_size)
    ], device=device)
    obstacle_available = (
        torch.rand(batch_size, entity_config.max_entities, device=device)
        < obstacle_input_probability
    )
    input_entity_mask = (
        batch["entity_mask"].to(device) & (~obstacle_slots | obstacle_available)
    )
    input_mask = input_entity_mask.unsqueeze(-1)
    entity_box = batch["entity_box"].to(device) * input_mask
    entity_visibility = batch["entity_visibility"].to(device) * input_entity_mask
    entity_depth = batch["entity_depth_m"].to(device) * input_entity_mask
    entity_depth_valid = batch["entity_depth_valid"].to(device) * input_entity_mask
    entity_camera_position = batch["entity_camera_position"].to(device) * input_mask
    if depth_mode == "blind":
        depth_known = torch.zeros_like(entity_depth)
        depth_input = torch.zeros_like(entity_depth)
    elif depth_mode == "mixed":
        depth_known = (torch.rand_like(entity_depth) >= .5).float() * entity_depth_valid
        depth_input = entity_depth * depth_known
    else:
        depth_known = entity_depth_valid
        depth_input = entity_depth * depth_known
    if window_seeds is not None:
        draws = []
        for window_seed in window_seeds:
            torch.manual_seed(window_seed)
            if device == "mps":
                torch.mps.manual_seed(window_seed)
            torch.rand(1, entity_config.max_entities, device=device)  # The obstacle draw above comes first.
            draws.append((policy.model.sample_noise((1, *actions.shape[1:]), actions.device),
                          policy.model.sample_time(1, actions.device)))
        noise, flow_time = (torch.cat(parts) for parts in zip(*draws, strict=True))
    elif matched_step:
        half = batch_size // 2
        noise = policy.model.sample_noise(
            (half, *actions.shape[1:]), actions.device
        ).repeat_interleave(2, dim=0)
        flow_time = policy.model.sample_time(half, actions.device).repeat_interleave(2)
    else:
        noise = policy.model.sample_noise(actions.shape, actions.device)
        flow_time = policy.model.sample_time(batch_size, actions.device)
        if 'noisy' in batch:
            flow_time = noisier(flow_time, batch['noisy'])
        if 'noise_of' in batch:
            noise, flow_time = noise[batch['noise_of'].to(noise.device)], flow_time[batch['noise_of'].to(flow_time.device)]
    inputs = (
        image_list, image_masks, task_tokens, task_mask, state, actions,
        history_state, history_action, role_tokens, role_mask, entity_box,
        entity_visibility, depth_input, depth_known,
        entity_camera_position * depth_known.unsqueeze(-1),
        input_entity_mask, noise, flow_time,
    )
    if inputs_only:
        return (*inputs[:5], *inputs[6:16])
    benchmark_sync()
    if benchmark_profile is not None:
        benchmark_profile["preprocess_tokenize_other_transfer_seconds"] = time.perf_counter() - benchmark_started
        audit_started = time.perf_counter()
        benchmark_profile["prepared_image_sha256"] = [tensor_hash(image) for image in image_list]
        benchmark_profile["prepared_hash_seconds"] = time.perf_counter() - audit_started
        benchmark_profile["prepared_image_devices"] = [str(image.device) for image in image_list]
    if accumulate_gradients:
        normalizers = supervised_loss_normalizers(batch, input_entity_mask, device)
        if len(depth) > 3:
            normalizers["pictures"] = picture_weights(batch["target_mask"].to(device), depth[3]).sum()  # Of the whole batch, so that the weights have a mean of 1.
        totals = {}
        for start in range(0, batch_size, micro_batch_size):
            end = min(start + micro_batch_size, batch_size)
            outputs = policy.model.forward_entity(*slice_supervised_inputs(inputs, start, end))
            chunk_batch = {
                name: value[start:end] if isinstance(value, torch.Tensor) else value
                for name, value in batch.items()
            }
            losses = supervised_loss_terms(
                outputs, chunk_batch, input_entity_mask[start:end], device,
                action_coefficient, box_coefficient, offscreen_center_coefficient,
                normalizers, depth,
            )
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("Non-finite supervised microbatch loss; previous checkpoint preserved")
            (loss_scale * losses["loss"] if loss_scale != 1. else losses["loss"]).backward()  # The reported losses are unscaled.
            for name, value in losses.items():
                totals[name] = totals.get(name, 0) + value.detach()
            del outputs, losses, value, chunk_batch
        return totals, input_entity_mask, obstacle_slots
    if sample_actions:
        return policy.model.sample_actions_entity(*inputs[:5], *inputs[6:16], noise=noise, return_tracking=False,
                                                  **({} if hide_past is None else {"hide_past": hide_past}))[0][..., :6]
    outputs = forward_supervised_batch(policy.model, inputs, micro_batch_size, hide_past)
    if window_seeds is not None:
        return [supervised_loss_terms(
            tuple(value[i:i + 1] for value in outputs),
            {name: value[i:i + 1] for name, value in batch.items() if isinstance(value, torch.Tensor)},
            input_entity_mask[i:i + 1], device, action_coefficient, box_coefficient, offscreen_center_coefficient, depth=depth,
        ) for i in range(batch_size)]
    return supervised_loss_terms(
        outputs, batch, input_entity_mask, device, action_coefficient,
        box_coefficient, offscreen_center_coefficient, depth=depth,
    ), input_entity_mask, obstacle_slots


def box_targets(batch, tracking, device):
    """``(shape known, "there" known, there)`` for each step and entity: which sizes and which yes or no the predictor is taught.

    For a seen command that is whether there is a box in the picture, known at some steps only, and the box where there is one."""
    if 'future_box_known' not in batch:
        seen = batch['future_visibility'].to(device)
        return tracking & (batch.get('future_shape_valid', batch['future_visibility']).to(device) > .5), tracking, seen
    known, there = tracking & (batch['future_box_known'].to(device) > .5), batch['future_box'][..., -1].to(device)
    return known & (there > .5), known, there


def supervised_loss_normalizers(batch, input_entity_mask, device):
    valid = ~batch["action_is_pad"].to(device)
    tracking = valid[:, :, None] & input_entity_mask[:, None, :]
    if not tracking.any():
        raise ValueError("Full supervised batch has no valid entity-tracking targets")
    visible = tracking & (batch["future_visibility"].to(device) > .5)
    centers = tracking & (batch["future_center_valid"].to(device) > .5)
    shape_known, there_known, _ = box_targets(batch, tracking, device)
    weights = torch.linspace(1, 2, batch["future_box"].shape[1], device=device)
    weights = weights / weights.mean()
    return {
        "action": taught_joints(batch, valid).sum().clamp_min(1),
        "steps": valid.sum().clamp_min(1),
        "visible_center": (weights[None, :, None] * (centers & visible)).sum().clamp_min(1),
        "offscreen_center": (weights[None, :, None] * (centers & ~visible)).sum().clamp_min(1),
        "shape": (weights[None, :, None] * shape_known).sum().clamp_min(1),
        "depth": (tracking & (batch["future_depth_valid"].to(device) > .5)).sum().clamp_min(1),
        "visibility": there_known.sum().clamp_min(1),
        "pictures": len(valid),
        **({"goals": batch["has_goal"].to(device).sum().clamp_min(1)} if "has_goal" in batch else {}),
    }


def picture_side(policy):
    """What the action part asks of the pictures and the other inputs, and what it makes of their answers: the questions, keys and values of its layers that look only at those."""
    expert = policy.model.vlm_with_expert
    every = expert.self_attn_every_n_layers
    return [p for k, layer in enumerate(expert.lm_expert.layers) if every > 0 and k % every for part in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj) for p in part.parameters()]


def step_apart(optimizer, quick, times):
    """One step in which ``quick`` learn at ``times`` the rate. The optimizer's own groups, and with them the order of what it saves, stay as they are."""
    groups, apart = optimizer.param_groups, {id(p) for p in quick}
    split = [dict(group, params=[p for p in group['params'] if (id(p) in apart) == fast], lr=group['lr'] * (times if fast else 1)) for group in groups for fast in (False, True)]
    if sum(len(group['params']) for group in split[1::2]) != len(apart):
        raise ValueError('the optimizer does not hold every weight that is to learn quickly')
    try:
        optimizer.param_groups = [group for group in split if group['params']]
        optimizer.step()
    finally:
        optimizer.param_groups = groups


def noisier(times, share):
    """``times`` of the flow, 1 is pure noise, with that ``share`` of each window's draws moved to 0.8 and above: there the noised actions no longer tell how the hand turns."""
    high = torch.rand(len(times), device=times.device) < share.to(times.device)
    return torch.where(high, .8 + .199 * torch.rand(len(times), device=times.device), times).to(times.dtype)


def supervised_loss_terms(
    outputs, batch, input_entity_mask, device, action_coefficient,
    box_coefficient, offscreen_center_coefficient, normalizers=None, depth=DEPTH,
):
    action_losses, predicted_box, predicted_log_depth, visibility_logits, _, *mask_logits = outputs
    valid_steps = ~batch["action_is_pad"].to(device)
    action_mask, taught = valid_steps[:, :, None], taught_joints(batch, valid_steps)
    action_denominator = (taught.sum().clamp_min(1)
                          if normalizers is None else normalizers["action"])
    weight = 1. if not {"roll_weight", "arm_weight"} & set(batch) else torch.ones_like(action_losses[:, :, :6])
    if "arm_weight" in batch:  # More for the whole arm in some rows, as until the first touch of a push: there it is decided from which side.
        weight[..., :5] = batch["arm_weight"].to(weight)[..., None]
    if "roll_weight" in batch:  # More for the roll of some windows; what the other joints and windows count stays as it is.
        weight[..., ROLL] = batch["roll_weight"].to(weight)
    action_loss = (action_losses[:, :, :6] * taught * weight).sum() / action_denominator
    # The action vector has more values than the arm has joints. The pretrained weights know that the others
    # are zero. Without this term fine-tuning forgets it, and they drift and disturb the joints while sampling.
    unused = action_losses[:, :, 6:]
    steps = (valid_steps.sum().clamp_min(1) if normalizers is None else normalizers["steps"]) * max(unused.shape[2], 1)
    padding_loss = (unused * action_mask).sum() / steps
    future_visibility = batch["future_visibility"].to(device)
    tracking_mask = valid_steps[:, :, None] & input_entity_mask[:, None, :]
    shape_valid_mask, there_mask, there = box_targets(batch, tracking_mask, device)
    center_valid_mask = tracking_mask & (batch["future_center_valid"].to(device) > .5)
    visible_center_mask = center_valid_mask & (future_visibility > .5)
    offscreen_center_mask = center_valid_mask & (future_visibility <= .5)
    future_box = batch["future_box"].to(device)
    step_weights = torch.linspace(1, 2, predicted_box.shape[1], device=device)
    step_weights = step_weights / step_weights.mean()
    # A seen command: direction, then the box. ``sight``: a direction has a third part, after the size.
    centre, shape = ([0, 1, 2], slice(3, 7)) if 'future_box_known' in batch else ([0, 1, 5] if predicted_box.shape[-1] > 5 else [0, 1], slice(2, 5))
    center_errors = F.smooth_l1_loss(
        predicted_box[..., centre], future_box[..., centre], beta=.02, reduction="none"
    ).mean(dim=-1)

    def weighted_center_loss(mask, name):
        if not mask.any():
            return predicted_box[..., :2].sum() * 0
        weights = step_weights[None, :, None] * mask
        denominator = weights.sum().clamp_min(1) if normalizers is None else normalizers[name]
        return (center_errors * weights).sum() / denominator

    visible_center_loss = weighted_center_loss(visible_center_mask, "visible_center")
    offscreen_center_loss = weighted_center_loss(offscreen_center_mask, "offscreen_center")
    if shape_valid_mask.any():
        shape_errors = F.smooth_l1_loss(
            predicted_box[..., shape], future_box[..., shape], beta=.02, reduction="none"
        ).mean(dim=-1)
        weights = step_weights[None, :, None] * shape_valid_mask
        denominator = weights.sum().clamp_min(1) if normalizers is None else normalizers["shape"]
        shape_loss = (shape_errors * weights).sum() / denominator
    else:
        shape_loss = predicted_box[..., shape].sum() * 0
    box_loss = (
        2 * visible_center_loss
        + 2 * offscreen_center_coefficient * offscreen_center_loss + shape_loss
    )
    future_depth = batch["future_depth_m"].to(device).clamp_min(1e-4)
    depth_mask = tracking_mask & (batch["future_depth_valid"].to(device) > .5)
    if depth_mask.any():
        depth_loss = F.smooth_l1_loss(
            predicted_log_depth[depth_mask], future_depth.log()[depth_mask], beta=depth[0],
            reduction="mean" if normalizers is None else "sum",
        )
        if normalizers is not None:
            depth_loss = depth_loss / normalizers["depth"]
    else:
        depth_loss = predicted_log_depth.sum() * 0
    if there_mask.any() or normalizers is None and 'future_box_known' not in batch:
        visibility_loss = F.binary_cross_entropy_with_logits(
            visibility_logits[there_mask], there[there_mask],
            reduction="mean" if normalizers is None else "sum",
        )
        if normalizers is not None:
            visibility_loss = visibility_loss / normalizers["visibility"]
    else:
        visibility_loss = visibility_logits.sum() * 0
    loss = (action_coefficient * (action_loss + padding_loss) + box_coefficient * box_loss
            + depth[1] * depth_loss + .1 * visibility_loss)
    parts = {}
    if len(depth) > 2:
        shown = batch["target_mask"].to(device)
        errors, counts = mask_losses(mask_logits[0].float(), mask_target(shown)), picture_weights(shown, depth[3] if len(depth) > 3 else 1.)
        parts["mask_loss"] = (errors * counts).sum() / (counts.sum() if normalizers is None else normalizers["pictures"])
        loss = loss + depth[2] * parts["mask_loss"]
        if len(mask_logits) > 1:  # Of the goal's spot, for the windows that have one; covered, it is an empty mask.
            goals = batch["has_goal"].to(device).float()
            missed = mask_losses(mask_logits[1].float(), mask_target(batch["goal_mask"].to(device)))
            parts["goal_mask_loss"] = (missed * goals).sum() / (goals.sum().clamp_min(1) if normalizers is None else normalizers["goals"])
            loss = loss + (depth[4] if len(depth) > 4 else 0.) * parts["goal_mask_loss"]
    return {
        "loss": loss, "action_loss": action_loss, "padding_loss": padding_loss, "box_loss": box_loss,
        "depth_loss": depth_loss, "visibility_loss": visibility_loss, **parts,
    }


BOX_RAMP = 100  # Steps over which the box loss's gradient into the base model grows to its share.


def supervised_validation_probe(policy, dataset, indices, entity_config, device,
                                depth_mode, seed, coefficients):
    with isolated_evaluation(policy, device), torch.no_grad():
        torch.manual_seed(seed)
        if device == "mps":
            torch.mps.manual_seed(seed)
        elif device == "cuda":
            torch.cuda.manual_seed(seed)
        batch = default_collate([dataset[index] for index in indices])
        losses, _, _ = supervised_batch_losses(
            policy, batch, entity_config, device, depth_mode, False, 1., *coefficients
        )
        result = {f"supervised_{name}": float(value) for name, value in losses.items()}
        if not all(math.isfinite(value) for value in result.values()):
            raise FloatingPointError("Non-finite held-out supervised loss")
        return result


def train(
    collection: Path,
    output: Path,
    pretrained: str,
    steps: int,
    batch_size: int,
    history_steps: int,
    depth_mode: str,
    device: str,
    learning_rate: float,
    seed: int,
    paired_batches: bool,
    resume: Path | None,
    tasks: tuple[str, ...] | None,
    action_coefficient: float,
    manipulation_focus_probability: float,
    box_coefficient: float,
    offscreen_center_coefficient: float,
    phase_prompts: bool,
    obstacle_input_start_probability: float,
    obstacle_input_end_probability: float,
    obstacle_input_decay_steps: int,
    obstacle_sample_probability: float,
    training_state: Path | None,
    checkpoint_interval: int,
    trainable_scope: str,
    learning_rate_schedule: str = "constant",
    validation_split: Path | None = None,
    validation_interval: int | None = None,
    validation_seed: int = 961000,
    warmup_fraction: float = .1,
    supervised_validation_probe_enabled: bool = False,
    retain_validation_checkpoints: bool = False,
    allow_device_rng_migration: bool = False,
    device_rng_seed: int | None = None,
    episode_storage: Path | None = None,
    initialize_only: bool = False,
    gradient_accumulation: bool = False,
    micro_batch_size: int = 16,
    full_state_checkpoint: bool = False,
    benchmark_only_allow_unadmitted: bool = False,
    dense_segment_seconds: float = 0,
    checkpoint_seconds: float = 300,
    render_workers: int = 3,
    render_samples: int = 256,
    motion_inputs: str = "off",
    box_sights: bool = False,
    off_path: float = 0.,
    box_to_base: float = 0.,
    depth_beta: float = DEPTH[0],
    depth_weight: float = DEPTH[1],
    hide_past: float = 0.,
    corrections: Path | None = None,
    corrections_batch: int = 0,
    corrections_weight: float = 0.,
    corrections_groups: int = 0,
    corrections_closing: float | None = None,
    corrections_at_decision: float = .5,
    corrections_turned: int = 0,
    corrections_workers: int = 1,
    same_state: Path | None = None,
    stop_at: int | None = None,
    validation_from: int = 0,
    keep_states: tuple[int, ...] = (),
    corrections_newest: float = 0.,
    corrections_reserved: str | None = None,
    corrections_instead: dict | None = None,
    learning_rate_fall: tuple[float, float] | None = None,
    rate_hold: float = 0.,
    average_last: int = 0,
    mps_limit_gb: float | None = None,
    renderer_restart_gb: float | None = None,
    panels: tuple[str, ...] = (),
    image_layers: int | None = None,
    image_rate: float = 1e-5,
    image_warmup: int = 0,
    picture_path: float = 1.,
    mask_weight: float = 0.,
    mask_to_base: float = 0.,
    mask_rate: float = 5e-4,
    mask_far: float = 1.,
    mask_to_images: float | None = None,
    stop_if_worse: float | None = None,
    stop_if_grasps_worse: float | None = None,
    stop_if_unsteady: float | None = None,
    stop_on_average: bool = False,
    seen_command: dict | None = None,
    goal_mask_weight: float = 0.,
    blind_grasps: tuple[str, ...] = (),
    seen_frames: str | None = None,
) -> None:
    if blind_grasps and seen_command is None:
        raise ValueError("blind_grasps needs a seen_command: other commands say how a piece lies even out of view")
    if goal_mask_weight < 0 or goal_mask_weight and (not mask_weight or seen_command is None):
        raise ValueError("goal_mask_weight needs a mask_weight and a seen_command")
    if not 0 <= corrections_newest <= 1 or corrections_newest and corrections is None:
        raise ValueError("corrections_newest is a share of the corrections")
    if (corrections_reserved is not None or corrections_instead is not None) and corrections is None:
        raise ValueError("corrections_reserved and corrections_instead name sets of the corrections")
    if learning_rate_fall is not None and (stop_at is None or not validation_from < stop_at or not 0 < learning_rate_fall[1] <= learning_rate_fall[0]):
        raise ValueError("A falling learning rate goes from HIGH to LOW between --validation-from and --stop-at")
    if stop_on_average and not average_last:
        raise ValueError("stop_on_average needs average_last")
    if average_last and (average_last < 2 or stop_at is None):
        raise ValueError("An average is over the last steps of a round with an end")
    if hide_past and micro_batch_size < batch_size:
        raise ValueError("The past cannot be hidden in micro-batches")
    if not (depth_beta > 0 and depth_weight >= 0):
        raise ValueError("depth_beta is above 0, depth_weight at least 0")
    if mask_weight < 0 or mask_to_base < 0 or (mask_to_images or 0) < 0 or mask_rate <= 0 or mask_far < 0 or (mask_to_base or mask_far != 1) and not mask_weight:
        raise ValueError("mask_weight and mask_to_base are at least 0, and mask_to_base needs a weight")
    if not (0 <= box_to_base and 0 <= hide_past < 1 and corrections_weight >= 0 and corrections_batch >= 0 and corrections_batch % 2 == 0):
        raise ValueError("box_to_base and corrections_weight are at least 0, hide_past is a chance, corrections come in even numbers")
    if not 0 <= corrections_at_decision <= 1:
        raise ValueError("corrections_at_decision is a chance")
    if corrections_turned < 0 or corrections_turned and corrections is None:
        raise ValueError("corrections_turned is a number of scenes of the corrections")
    if (corrections is not None) != (corrections_batch > 0) or (corrections_batch > 0) != (corrections_weight > 0):
        raise ValueError("Corrections need their folder, a number per step and a weight")
    if (collection / 'CURRENT.json').is_file():  # data/sft: start from the latest published view.
        collection = collection / 'revisions' / current(collection)
    view = SftView(collection) if is_sft_view(collection) else None
    if view is not None and view.report.get('use'):
        raise ValueError(f"this view is for {view.report['use']}")
    if validation_interval is None:
        validation_interval = 25 if view is not None else 250
    if view is not None and (benchmark_only_allow_unadmitted or initialize_only or paired_batches or tasks or phase_prompts or gradient_accumulation
                             or resume is not None or validation_split is not None or episode_storage is not None
                             or batch_size != 32 or micro_batch_size not in (8, 16, 32) or device != 'mps' or history_steps != 4 or depth_mode != 'blind'
                             or not supervised_validation_probe_enabled or dense_segment_seconds < 0 or checkpoint_seconds <= 0):
        raise ValueError('An SFT view needs MPS, physical batch 32, history four, blind actor depth, unpaired supervised validation and its own split')
    if benchmark_only_allow_unadmitted:
        benchmark_root = Path(__file__).resolve().parents[2] / "outputs"
        destinations = [output] + ([training_state] if training_state is not None else [])
        if any(not path.resolve().is_relative_to(benchmark_root.resolve())
               or path.resolve() == benchmark_root.resolve() for path in destinations):
            raise ValueError("Benchmark-only checkpoints must stay inside outputs/")
        if (
            resume is not None or validation_split is not None or initialize_only or output.exists()
            or training_state is not None and training_state.exists()
        ):
            raise ValueError("Benchmark-only unadmitted data requires fresh throughput training")
        logging.getLogger(__name__).warning(
            "BENCHMARK ONLY: allowing unadmitted data; checkpoints are not training artifacts",
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(output.parent / f"{output.name}.benchmark_only.json", {"benchmark_only": True})
    if full_state_checkpoint and resume is None:
        raise ValueError("Full-state checkpoint loading requires --resume")
    if micro_batch_size <= 0 or micro_batch_size % 2:
        raise ValueError("Supervised microbatch size must be positive and even")
    if initialize_only and (
        resume is not None or output.exists()
        or (training_state is not None and training_state.exists())
    ):
        raise ValueError("Initialization requires a fresh output and no existing model or training state")
    scheduled_learning_rate(0, steps, learning_rate, learning_rate_schedule, warmup_fraction)
    if (
        steps <= 0
        or batch_size <= 0
        or action_coefficient <= 0
        or not 0 <= manipulation_focus_probability <= 1
        or box_coefficient < 0
        or offscreen_center_coefficient < 0
        or not 0 <= obstacle_input_start_probability <= 1
        or not 0 <= obstacle_input_end_probability <= 1
        or obstacle_input_decay_steps <= 0
        or not 0 <= obstacle_sample_probability <= 1
        or checkpoint_interval <= 0
        or validation_interval <= 0
    ):
        raise ValueError(
            "steps, batch size, and action coefficient must be positive; "
            "contrast coefficient must be non-negative; manipulation focus "
            "probability must be within [0, 1]; box coefficients must be "
            "non-negative; obstacle input probabilities must be within "
            "[0, 1], their decay steps must be positive, and obstacle "
            "sampling probability must be within [0, 1]"
        )
    if paired_batches and batch_size % 2:
        raise ValueError("Paired batches require an even batch size")
    if supervised_validation_probe_enabled and validation_split is None and view is None:
        raise ValueError("Supervised validation requires a frozen validation split")
    if output.exists() and not (training_state is not None and training_state.exists()):
        raise FileExistsError(f"Fresh SFT output already exists: {output}")
    split = (split_sources(collection, json.loads(validation_split.read_text()))
             if validation_split is not None else view.split if view is not None else None)
    excluded = tuple(split["validation"]) if split is not None else ()
    catalog_report = view.report if view is not None else json.loads((collection / "collection.json").read_text())
    catalog = collection_sources(collection, catalog_report)
    dense_provider = dense_panel = None
    dense_identity = staged_normalization = None
    segment_start=time.monotonic()
    if view is not None:
        # The dense renderer is an optional Mac dependency.
        from so101.control_model.dense_validation import DenseValidationPanel
        from so101.control_model.dense_wrist_provider import DenseProvider
        from so101.control_model.rolling_native_admission import identity as dataset_identity, transition
        from so101.control_model.rolling_native_loader import NativeRolling, VERSION as ROLLING
        from so101.control_model.rolling_resident import Snapshot
        dense_identity,staged_normalization=dataset_identity(view),view.report['normalization']
        dense_provider=DenseProvider(graph_reuse=True,simulated_command=True,partial_future_geometry=True,signed_geometry=True,renderer={'samples':render_samples})
        if seen_command is not None:
            from so101.control_model.seen_command import Errors
            seen_errors,dense_provider.seen=Errors(**seen_command),Errors()  # Held-out windows are told the truth, so that scores of runs with other errors compare.
    elif not benchmark_only_allow_unadmitted:
        require_training_admission(catalog)
    if not set(excluded).issubset(catalog):
        raise ValueError("Frozen validation sources are missing from the requested collection")
    resume_state = (torch.load(training_state, map_location="cpu", weights_only=False)
                    if training_state is not None and training_state.exists() else None)
    if resume_state is not None:
        validate_state(resume_state, allow_untrained=True)
        if view is None and 'dense_data_identity' in resume_state.get('log',{}).get('run_config',{}):
            raise ValueError('This checkpoint belongs to an SFT view')
        if view is not None and not same_normalization(resume_state['log']['dataset']['normalization'],staged_normalization):
            raise ValueError('Verified model+Adam/scaler continuation required')
    device_rng_plan = (plan_device_rng(
        resume_state, device, allow_device_rng_migration, device_rng_seed,
    ) if resume_state is not None else None)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    motion = None if resume_state is None else resume_state["log"].get("motion_inputs")
    if resume_state is None and motion_inputs != "off":
        if view is None:
            raise ValueError("Motion inputs take their statistics from an SFT view")
        motion = {"kind": motion_inputs, **motion_statistics(view.report, collection.parents[2] / "trajectories")}
    if (motion or {"kind": "off"})["kind"] != motion_inputs:
        raise ValueError("The checkpoint has other motion inputs; stage_rolling_continuation.py --add-motion-inputs can add them")
    if not 0 <= off_path <= 1 or off_path and view is None:
        raise ValueError("off_path is a chance, and only recordings of an SFT view can be shifted")
    if resume_state is not None and resume_state.get("mask_head") is not None and not mask_weight:
        raise ValueError("The checkpoint has a mask head; continue with a --mask-weight")
    if mask_weight and view is None:
        raise ValueError("Only an SFT view is rendered with masks")
    if (box_to_base or hide_past or corrections or same_state) and view is None:
        raise ValueError("box_to_base, hide_past and corrections are for training from an SFT view")
    parts = {name: True for name, used in (("role_only_tracking", box_to_base), ("hideable_past", hide_past)) if used}
    if resume_state is not None:
        if missing := parts.keys() - resume_state["log"].get("model_parts", {}).keys():
            raise ValueError(f"The checkpoint lacks {sorted(missing)}; stage_rolling_continuation.py can add them")
        parts = resume_state["log"].get("model_parts", {})
    if (box_sights or seen_command is not None) and view is None:
        raise ValueError("Only an SFT view has the geometry for box_sights or a seen_command")
    if resume_state is not None and (resume_state["log"].get("seen_command") is None) != (seen_command is None):
        raise ValueError("The checkpoint is told the command differently; stage_rolling_continuation.py --seen-command can change it")
    if resume_state is not None and resume_state["log"].get("box_sights", False) != box_sights:
        raise ValueError("The checkpoint describes boxes differently; stage_rolling_continuation.py --box-sights can change it")
    if resume_state is not None and (opened := resume_state.get("image_parts")) is not None and opened["layers"] != image_layers:
        raise ValueError("The checkpoint has trained image parts; continue with the same --image-layers")
    entity_config = EntityModelConfig(history_steps=history_steps, depth_input=depth_mode != "blind", current_rgb_only=view is not None, motion_inputs=motion, box_sights=box_sights, seen_command=seen_command is not None, image_layers=image_layers, **parts)
    source_checkpoint = pretrained
    normalization = staged_normalization
    if resume is None:
        base = load_smolvla(pretrained)
        attach_entity_modules(base, entity_config)
        policy = base.to(device).train()
    else:
        policy, loaded_config, normalization = load_entity_checkpoint(
            resume, device, full_state=full_state_checkpoint,
        )
        if loaded_config != entity_config:
            raise ValueError(
                f"Resume config {loaded_config} does not match requested config {entity_config}"
            )
        source_checkpoint = json.loads((resume / "metadata.json").read_text())[
            "source_checkpoint"
        ]
        policy.train()
    if resume_state is not None and "log" in resume_state:
        normalization = resume_state["log"]["dataset"]["normalization"]
    if trainable_scope == "action-output":
        for name, parameter in policy.named_parameters():
            parameter.requires_grad = name.startswith(
                "model.action_out_proj."
            )
    elif trainable_scope != "all":
        raise ValueError(f"Unknown trainable scope {trainable_scope}")
    policy.model.vlm_with_expert.lm_expert.float()
    dataset = EntityTrajectoryDataset(
        collection,
        policy.config.chunk_size,
        history_steps,
        entity_config.max_entities,
        tasks,
        normalization,
        phase_prompts,
        excluded,
        storage_path=episode_storage,
        **({'wrist_rgb_provider': dense_provider, 'current_rgb_only':True, 'box_sights': box_sights, 'seen_command': None if seen_command is None else seen_errors} if dense_provider is not None else {}),
    )
    output.mkdir(parents=True, exist_ok=True)
    if training_state is None:
        training_state = output / "training_state.pt"
    images = None
    if image_layers is not None:  # Before the main optimizer, which must not know them: its saved entries follow the other weights.
        from so101.control_model.image_parts import ImageTraining
        images = ImageTraining(policy, image_layers, image_rate, (resume_state or {}).get("image_parts"), image_warmup)
    masks = MaskTraining(policy, mask_rate, (resume_state or {}).get("mask_head"), goal=goal_mask_weight > 0) if mask_weight else None
    dataset.target_mask = masks is not None  # The renderer then sends the told piece's pixels with every picture.
    blind = first_good_frames(blind_grasps) if blind_grasps else None  # Only of the windows to train on; held-out ones are scored whole.
    apart = {name for part in (images, masks) if part is not None for name in part.own}
    losses_wanted = (depth_beta, depth_weight, *((mask_weight, mask_far, *((goal_mask_weight,) if goal_mask_weight else ())) if masks is not None else ()))
    parameters = [parameter for name, parameter in policy.named_parameters() if parameter.requires_grad and name not in apart]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-10)
    start_step = 1
    log = {
        "kind": "sft", "steps": [], "validation": [],
        "run_config": {
            "collection": str(collection), "output": str(output), "pretrained": pretrained,
            "resume": str(resume) if resume is not None else None,
            "steps": steps, "batch_size": batch_size, "history_steps": history_steps,
            "depth_mode": depth_mode, "device": device, "learning_rate": learning_rate,
            "learning_rate_schedule": learning_rate_schedule, "seed": seed,
            "warmup_fraction": warmup_fraction,
            "paired_batches": paired_batches, "trainable_scope": trainable_scope,
            "action_coefficient": action_coefficient,
            "box_coefficient": box_coefficient, "offscreen_center_coefficient": offscreen_center_coefficient,
            "manipulation_focus_probability": manipulation_focus_probability,
            "phase_prompts": phase_prompts, "validation_interval": validation_interval,
            "validation_split": str(validation_split) if validation_split is not None else None,
            "validation_sources": list(excluded),
            "collection_sources_sha256": hashlib.sha256(
                "\n".join(catalog_report["successful_episodes"]).encode()).hexdigest(),
            "validation_seed": validation_seed, "validation_noise_scale": .1,
            "validation_horizon": 300, "validation_action_steps": 16,
            "training_state": str(training_state), "checkpoint_interval": checkpoint_interval,
            "supervised_validation_probe": supervised_validation_probe_enabled,
            "retain_validation_checkpoints": retain_validation_checkpoints,
            "gradient_accumulation": gradient_accumulation,
            "micro_batch_size": micro_batch_size, "off_path": off_path,
            "box_to_base": box_to_base, "depth_beta": depth_beta, "depth_weight": depth_weight, "hide_past": hide_past, "corrections": str(corrections) if corrections is not None else None,
            "corrections_batch": corrections_batch, "corrections_weight": corrections_weight, "corrections_groups": corrections_groups,
            "corrections_closing": corrections_closing, "corrections_at_decision": corrections_at_decision, "corrections_turned": corrections_turned, "corrections_newest": corrections_newest, "corrections_reserved": corrections_reserved, "corrections_instead": corrections_instead,
            "learning_rate_fall": list(learning_rate_fall) if learning_rate_fall is not None else None, "rate_hold": rate_hold, "average_last": average_last, "image_layers": image_layers, "image_rate": image_rate if image_layers is not None else None, "image_warmup": image_warmup, "picture_path": picture_path,
            "mask_weight": mask_weight, "mask_to_base": mask_to_base, "mask_rate": mask_rate if mask_weight else None, "mask_far": mask_far, "mask_to_images": mask_to_images,
            "same_state": str(same_state) if same_state is not None else None,
        },
        "dataset": {
            "episodes": len(dataset.episodes), "frames": len(dataset),
            "held_out_episodes": len(excluded), "normalization": dataset.normalization(),
            "episodes_by_command": {task: len(indices) for task, indices in dataset.task_episode_indices.items()},
        },
    }
    pile_loader=None
    if dense_identity is not None:
        log['pile_consumed_cursor']=0
        log['ready_shuffle_contract']=ROLLING
        snap=Snapshot(collection.parents[1],revision=view.revision)
        log['run_config']['dense_data_identity']=dense_identity
    if motion is not None:
        log["motion_inputs"] = motion
        log["run_config"]["motion_inputs"] = motion_inputs
    if box_sights:
        log["box_sights"] = log["run_config"]["box_sights"] = True
    if seen_command is not None:
        log["seen_command"] = log["run_config"]["seen_command"] = asdict(seen_errors)
        log["run_config"]["goal_mask_weight"] = goal_mask_weight
        log["run_config"]["blind_grasps"] = list(blind_grasps) or None
    if parts:
        log["model_parts"] = parts
    if benchmark_only_allow_unadmitted:
        log["benchmark_only"] = True
        log["run_config"]["benchmark_only_allow_unadmitted"] = True
    validation_interval_changed = False
    if full_state_checkpoint:
        log["run_config"]["full_state_checkpoint"] = True
    saved_average = resume_state.get('average') if resume_state is not None else None
    mask_before = resume_state['log']['run_config'].get('mask_to_base') if resume_state is not None and resume_state.get('mask_head') is not None else None
    if resume_state is not None:
        assert device_rng_plan is not None
        state = resume_state
        start_step = int(state["step"]) + 1
        validation_interval_changed = (
            state["log"]["run_config"]["validation_interval"] != validation_interval
        )
        if view is not None:
            if state['log'].get('ready_shuffle_contract')!=ROLLING:raise ValueError('Checkpoint has no resident-pile sampler state')
            transition(state,log,view,training_state,output.parent/'parent-receipt.json')
        log = restore_training_state(
            state, policy, optimizer, rng, log["run_config"], device_rng_plan,
        )
        del state
        del resume_state
        if mask_before is not None and mask_before != mask_to_base:  # A trained head goes on with another share: not in one jump.
            log['mask_ramp'] = dict(step=start_step - 1, before=mask_before)
    log["memory_optimization"] = {
        "method": "microbatch-activation-checkpointing" if batch_size > 16 else "none",
        "micro_batch_size": min(batch_size, micro_batch_size), "optimizer_batch_size": batch_size,
    }
    if episode_storage is not None:
        log["episode_storage"] = {
            "path": str(episode_storage), "format": "sqlite-episode-bytes",
            "version": 1,
        }
    else:
        log.pop("episode_storage", None)
    training_sources = {
        task: [str(dataset.episodes[index][0]) for index in indices]
        for task, indices in dataset.task_episode_indices.items()
    }
    atomic_json(output / "data_split.json", {
        "training": training_sources, "validation": list(excluded),
        **({"expert_bounds": split["expert_bounds"]} if split is not None and dense_provider is None else {}),
    })
    log["status"] = "training"
    atomic_json(output / "sft_training.json", log)
    controller, sim, validation = None, None, []
    probe_dataset, probe_indices = None, []
    probe_seed = validation_seed + 100000
    if dense_provider is not None:
        held=set(excluded); probe_dataset=EntityTrajectoryDataset(collection,policy.config.chunk_size,history_steps,entity_config.max_entities,normalization=dataset.normalization(),excluded_sources=tuple(s for s in catalog if s not in held),wrist_rgb_provider=dense_provider,current_rgb_only=True,box_sights=box_sights,seen_command=None if seen_command is None else Errors());dense_panel=DenseValidationPanel(probe_dataset,dense_provider,output,probe_seed,collection)
        if seen_frames is not None:
            dense_panel.seen_frames = {rid: row['seen'] for rid, row in json.loads(Path(seen_frames).read_text()).items()}
        log['dense_live']={'revision':view.revision,'box_source':'live simulated full wrist projection; not real planner predictions','rgb_graph_reuse':True,'renderer_fallback_policy':'none','label_intersection':'first_hit','input':'one current native wrist RGB','render_workers':render_workers,'render_samples':render_samples,'train_eligible_starts':len(dataset),'validation_mode':'supervised_only_no_rollout','validation_segments':len(probe_dataset.episodes)}
    elif supervised_validation_probe_enabled:
        held_out = set(excluded)
        probe_dataset = EntityTrajectoryDataset(
            collection, policy.config.chunk_size, history_steps,
            entity_config.max_entities, normalization=dataset.normalization(),
            phase_prompts=phase_prompts,
            excluded_sources=tuple(source for source in catalog if source not in held_out),
            storage_path=episode_storage,
        )
        episode_indices = {str(source): i for i, (source, _, _) in enumerate(probe_dataset.episodes)}
        probe_rng = np.random.default_rng(probe_seed)
        for source in excluded:
            candidates = probe_dataset.episode_sample_indices[episode_indices[source]]
            probe_indices.extend(int(index) for index in probe_rng.choice(
                candidates, size=4, replace=len(candidates) < 4
            ))
        log["supervised_probe"] = {
            "seed": probe_seed, "samples": len(probe_indices),
            "frames": [
                {"source": str(probe_dataset.episodes[probe_dataset.samples[i][0]][0]),
                 "frame_index": probe_dataset.samples[i][1]} for i in probe_indices
            ],
            "normalization": "training-only",
        }

    if initialize_only:
        log["status"] = "initialized"
        save_training_state(training_state, policy, optimizer, 0, rng, log)
        atomic_json(output / "sft_training.json", log)
        return

    def evaluate_at(step):
        optimizer.zero_grad(set_to_none=True)
        log["status"] = "evaluating"
        atomic_json(output / "sft_training.json", log)
        started = time.monotonic()
        metrics = evaluate_without_training_rng(
            controller, sim, validation, split["expert_bounds"], validation_seed
        )
        if probe_dataset is not None:
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
            metrics.update(supervised_validation_probe(
                policy, probe_dataset, probe_indices, entity_config, device,
                depth_mode, probe_seed,
                (action_coefficient, box_coefficient, offscreen_center_coefficient),
            ))
        metrics.update(step=step, samples_seen=step * batch_size,
                       evaluation_seconds=time.monotonic() - started)
        log["validation"].append(metrics)
        log["status"] = "training"
        atomic_json(output / "sft_training.json", log)
        if retain_validation_checkpoints:
            save_training_state(
                output / "checkpoints" / f"training_state_{step:06d}.pt",
                policy, optimizer, step, rng, log,
            )

    if split is not None and dense_provider is None:
        controller = EntityPolicy(output, device, entity_config.depth_input, phase_prompts=phase_prompts,
                                  loaded_policy=(policy, entity_config, dataset.normalization()))
        sim = BeamSimulation(MODEL_ROOT, render=True)
        validation = [CorpusEpisode(Path(source), json.loads(dataset.read_bytes(Path(source), "episode.json")))
                      for source in excluded]
        if (start_step == 1 and not log["validation"]) or validation_interval_changed:
            evaluate_at(start_step - 1)
    if start_step == 1:
        save_training_state(training_state, policy, optimizer, 0, rng, log)
    completed_step = start_step - 1
    last_save = time.monotonic()
    last_log = 0.
    segment_loop_started = time.monotonic()
    if view is not None:
        assert log['pile_consumed_cursor']==sum(r['batch_size'] for r in log['steps']) and len(log['steps'])==start_step-1
        segment_example_start=log['pile_consumed_cursor']
        make_ds=lambda root,errors=None: EntityTrajectoryDataset(root,policy.config.chunk_size,history_steps,entity_config.max_entities,normalization=normalization,excluded_sources=excluded,wrist_rgb_provider=dense_provider,current_rgb_only=True,box_sights=box_sights,seen_command=None if seen_command is None else errors or seen_errors)
        dataset.blind_grasps = blind
        pile_loader=NativeRolling(snap,dataset,log,make_ds,workers=render_workers,renderer={'samples':render_samples},off_path=off_path,restart_bytes=round(renderer_restart_gb*1e9) if renderer_restart_gb else None)
        atexit.register(pile_loader.close)
    corrected = None
    if corrections is not None:
        from so101.corrections import CorrectionBatches, Prefetched
        def make_corrected(root):
            made = make_ds(root)
            made.target_mask, made.blind_grasps = masks is not None, blind
            return made
        corrected = Prefetched(CorrectionBatches(corrections, make_corrected, seed=seed, groups=corrections_groups, closing=corrections_closing, at_decision=corrections_at_decision, turned=corrections_turned, newest=corrections_newest, reserved=corrections_reserved, instead=corrections_instead, restart_bytes=round(renderer_restart_gb * 1e9) if renderer_restart_gb else None, workers=corrections_workers, renderer={'samples': render_samples}), corrections_batch, log.get('corrections_state'))
        atexit.register(corrected.close)
    targets_panel = None
    if same_state is not None:
        from so101.same_state import SameState
        targets_panel = SameState(same_state, make_ds if seen_command is None else lambda root: make_ds(root, Errors()), seed=validation_seed, renderer={'samples': render_samples})
    ready_panels = {}
    for item in panels:  # Rendered beforehand by scripts/render_panel.py, so they cost the run no time to begin.
        name, _, file = item.partition('=')
        ready_panels[name] = pickle.loads(Path(file).read_bytes())
    box_ramp_start = log.setdefault('box_to_base_start', start_step - 1) if box_to_base else 0
    policy.model.box_to_base = 0.

    def evaluate_view(step, samples_seen, of_average=False):
        """``of_average``: the model holds the average of the last steps. Its scores are kept apart, so that the run's own ones stay a series."""
        # On the Mac's GPU each batch size keeps its own working memory, which emptying the cache does not return: score in the size that training uses.
        import so101.control_model.dense_validation as dense_validation
        dense_validation.BATCH = min(dense_validation.BATCH, micro_batch_size)
        optimizer.zero_grad(set_to_none=True);torch.mps.empty_cache();log['status']='evaluating';atomic_json(output/'sft_training.json',log)
        metrics=dense_panel.evaluate(policy,entity_config,device,depth_mode,(action_coefficient,box_coefficient,offscreen_center_coefficient),step,start_step-1,samples_seen)
        if targets_panel is not None:
            torch.mps.empty_cache()
            metrics['same_state'] = targets_panel.evaluate(policy, entity_config, device, depth_mode, (action_coefficient, box_coefficient, offscreen_center_coefficient), dataset.normalization(), batch=min(32, micro_batch_size))
        for name, panel in ready_panels.items():
            torch.mps.empty_cache()
            metrics[f'panel {name}'] = panel.evaluate(policy, entity_config, device, depth_mode, (action_coefficient, box_coefficient, offscreen_center_coefficient), dataset.normalization(), batch=min(32, micro_batch_size))
        if of_average:
            dense_panel.forget_last()
            log.setdefault('validation_of_average', []).append(metrics);log['status']='training'
            atomic_json(output/'sft_training.json',log)
            return
        log['validation'].append(metrics);log['status']='training'
        save_best_weights(output / 'best', metrics, lambda path: save_entity_checkpoint(
            path, policy, entity_config, source_checkpoint, dataset.normalization(), exist_ok=True))
        atomic_json(output/'sft_training.json',log)

    if mps_limit_gb is not None:  # Before the first scoring, or its cache grows unchecked. An allocation above it fails, and the run ends with its last save.
        torch.mps.set_per_process_memory_fraction(mps_limit_gb * 1e9 / torch.mps.recommended_max_memory())
    if dense_panel is not None and completed_step == validation_from > 0:
        if (given := output / 'start_scores.json').exists():  # The same weights were scored already, in a run that ended before its first steps.
            metrics = json.loads(given.read_text())
            if metrics['step'] != completed_step:
                raise ValueError('start_scores.json belongs to another step')
            log['validation'].append(metrics)
            save_best_weights(output / 'best', metrics, lambda path: save_entity_checkpoint(
                path, policy, entity_config, source_checkpoint, dataset.normalization(), exist_ok=True))
        else:
            evaluate_view(completed_step, log['pile_consumed_cursor'])  # The starting point, by the same measures.
    accumulate = gradient_accumulation or view is not None and micro_batch_size < batch_size  # Each part has its own backward pass, so only one is held at a time.
    average = None
    if average_last:
        from so101.short_round import RunningAverage
        average = RunningAverage(policy, average_last, validation_from, saved_average)
    for step in range(start_step, steps + 1):
        if stop_at is not None and step > stop_at or (output / "STOP").exists() or (dense_segment_seconds and time.monotonic()-segment_start>=dense_segment_seconds):
            break
        step_start = time.monotonic()
        current_lr = scheduled_learning_rate(step, steps, learning_rate, learning_rate_schedule, warmup_fraction)
        if learning_rate_fall is not None:
            from so101.short_round import falling_rate
            current_lr = falling_rate(step, validation_from, stop_at, *learning_rate_fall, rate_hold)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        if paired_batches and dataset.task_contrast_groups:
            matched_phase = step % 3
            matched_step = matched_phase in (1, 2)
        elif paired_batches:
            matched_phase = 1 if step % 2 else 0
            matched_step = matched_phase == 1
        else:
            matched_phase = 0
            matched_step = False
        if pile_loader is not None:
            assert not matched_step
            batch,pile_last,pile_accounting,pile_telemetry,pile_packets,pile_lasts=pile_loader.get_batch(batch_size)
        elif matched_phase == 1:
            batch = default_collate([
                dataset[index]
                for index in dataset.paired_indices(
                    rng, batch_size, manipulation_focus_probability
                )
            ])
        elif matched_phase == 2:
            batch = default_collate([
                dataset[index]
                for index in dataset.task_contrast_indices(
                    rng, batch_size, manipulation_focus_probability
                )
            ])
        else:
            batch = default_collate([
                dataset[index]
                for index in dataset.obstacle_balanced_indices(
                    rng,
                    batch_size,
                    obstacle_sample_probability,
                    manipulation_focus_probability,
                )
            ])
        data_seconds = time.monotonic() - step_start
        obstacle_input_probability = linear_probability(
            step,
            obstacle_input_start_probability,
            obstacle_input_end_probability,
            obstacle_input_decay_steps,
        )
        if hide_past:
            batch['hide_past'] = torch.from_numpy(rng.random(batch_size) < hide_past)
        if box_to_base:  # The predictor first learns to do without the box itself; until then its gradient is mostly noise.
            policy.model.box_to_base = box_to_base * min(1., (step - box_ramp_start) / BOX_RAMP)
        if masks is not None:  # The head learns to read the features first, for the same reason.
            policy.model.mask_to_base = share_now(step, mask_to_base, log.get('mask_ramp'), output / 'MASK_TO_BASE') * masks.share()
            policy.model.mask_to_images = None if mask_to_images is None else mask_to_images * masks.share()
        if accumulate:
            optimizer.zero_grad(set_to_none=True)
        losses, input_entity_mask, obstacle_slots = supervised_batch_losses(
            policy, batch, entity_config, device, depth_mode, matched_step,
            obstacle_input_probability, action_coefficient, box_coefficient,
            offscreen_center_coefficient, micro_batch_size=micro_batch_size,
            accumulate_gradients=accumulate, depth=losses_wanted,
        )
        loss = losses["loss"]
        if not accumulate:
            optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite supervised loss; previous checkpoint preserved")
        if not accumulate:
            loss.backward()
        if corrected is not None:
            waited = time.monotonic()
            extra = corrected.next()
            waited = time.monotonic() - waited
            if hide_past:
                extra['hide_past'] = torch.from_numpy(rng.random(corrections_batch) < hide_past)
            in_parts = accumulate and micro_batch_size < corrections_batch
            extra_losses, _, _ = supervised_batch_losses(policy, extra, entity_config, device, depth_mode, False, 1., action_coefficient, box_coefficient,
                                                         offscreen_center_coefficient, micro_batch_size=micro_batch_size if in_parts else corrections_batch,
                                                         accumulate_gradients=in_parts, loss_scale=corrections_weight if in_parts else 1., depth=losses_wanted)
            if not torch.isfinite(extra_losses['loss']):
                raise FloatingPointError('Non-finite loss of the corrections; previous checkpoint preserved')
            if not in_parts:
                (corrections_weight * extra_losses['loss']).backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
        if not math.isfinite(gradient_norm):
            raise FloatingPointError("Non-finite supervised gradients; previous checkpoint preserved")
        if dense_provider is not None: anchor=policy.model.action_out_proj.weight.detach().clone()
        if picture_path == 1:
            optimizer.step()
        else:
            step_apart(optimizer, picture_side(policy), picture_path)
        if images is not None:
            image_gradient = images.step(current_lr / learning_rate_fall[0] if learning_rate_fall is not None else 1.)
            images.zero_grad()
        if masks is not None:
            mask_gradient = masks.step(current_lr / learning_rate_fall[0] if learning_rate_fall is not None else 1.)
            masks.zero_grad()
        if average is not None:
            average.update()
        if dense_provider is not None:
            torch.mps.synchronize(); head_delta=(policy.model.action_out_proj.weight.detach()-anchor).abs().max().item()
            if not math.isfinite(head_delta) or head_delta<=0:raise FloatingPointError('No verified dense entity action-head update')
        completed_step = step
        elapsed = time.monotonic() - step_start
        row = {
            "step": step, "samples_seen": step * batch_size,
            **{name: float(value.detach()) for name, value in losses.items()},
            "learning_rate": current_lr,
            "gradient_norm": gradient_norm, "step_seconds": elapsed, "completed_at": time.time(),
            "batch_size": batch_size, "micro_batch_size": min(batch_size, micro_batch_size),
            "data_seconds": data_seconds,
        }
        if images is not None:
            row['image_gradient_norm'] = image_gradient
            if step == start_step or step % 25 == 0:
                row['image_change'] = images.change()
        if masks is not None:
            row.update(mask_gradient_norm=mask_gradient, mask_to_base=policy.model.mask_to_base)
        if box_to_base:
            row['box_to_base'] = policy.model.box_to_base
        if hide_past:
            row['past_hidden'] = int(batch['hide_past'].sum())
        if corrected is not None:
            row.update({f'corrections_{name}': float(value.detach()) for name, value in extra_losses.items()}, corrections_wait_seconds=waited, corrections_moments=corrected.moments)
            log['corrections_state'] = corrected.state
            del extra_losses, extra
        if device == "cuda":
            row["device_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        elif device == "mps":
            row["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
        if dense_provider is not None:
            wall=time.monotonic()-segment_loop_started; completed=step-start_step+1
            if pile_loader is not None:
                cursor=log['pile_consumed_cursor']=pile_loader.committed(batch_size);row.update(pile_producer=pile_telemetry,pile_windows=pile_packets,batch_live_samples=pile_lasts,samples_seen=cursor,ordinal_start=cursor-batch_size,next_ordinal=cursor,image_batch_shape=list(batch['images'].shape),action_batch_shape=list(batch['actions'].shape),batch_fill_seconds=data_seconds,model_phase_start_monotonic=step_start+data_seconds,model_phase_end_monotonic=step_start+elapsed,segment_examples_per_hour=3600*(cursor-segment_example_start)/wall)
                row.update({k:pile_telemetry[k] for k in ('windows_ready','view_refresh_error','normalization_warnings','revision','batch_quota_misses','batch_command_counts','batch_command_targets')})
                log['ready_checkpoint_plan']=pile_loader.checkpoint_plan
            row.update(action_head_max_delta=head_delta,last_live_sample=pile_last,render_accounting=pile_accounting,
                       segment_completed_updates=completed,segment_loop_wall_seconds=wall,
                       segment_updates_per_hour=3600*completed/wall)
        # Only the newest row keeps per-window detail, or the log and every checkpoint
        # would grow by 100 kB per step. windows.jsonl names every window ever used.
        if 'pile_windows' in row:
            row['peak_memory_bytes'] = row['pile_producer']['telemetry']['memory']['peak_with_parent_bytes']
            with (output / 'windows.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=step, revision=row['revision'], windows=[
                    [w['window_id'], w['recording'], w['sparse_task'], w['sparse_pass'], *(['off path'] if (w.get('off_path') or {}).get('steps') else [])] for w in row['pile_windows']])) + '\n')
            if log['steps']:
                earlier = log['steps'][-1]
                for k in ('pile_producer', 'pile_windows', 'batch_live_samples', 'render_accounting', 'batch_command_targets'):
                    earlier.pop(k, None)
                if 'last_live_sample' in earlier:
                    earlier['last_live_sample'] = {k: earlier['last_live_sample'][k] for k in ('row', 'tick', 'recording_sha256')}
        log["steps"].append(row)
        row["eta_seconds"] = float(np.mean([item["step_seconds"] for item in log["steps"][-25:]])) * (steps - step)
        # A long log takes longer to write than a step, and its readers look every 20 seconds.
        if view is None or time.monotonic() - last_log >= 15:
            atomic_json(output / "sft_training.json", log)
            last_log = time.monotonic()
        if step == 1 or step % 25 == 0 or step == steps:
            print(json.dumps({
                **row,
                "obstacle_input_probability": (
                    obstacle_input_probability
                ),
                "obstacle_input_fraction": float(
                    (
                        input_entity_mask[obstacle_slots].float().mean()
                        if obstacle_slots.any()
                        else torch.tensor(0., device=device)
                    ).detach()
                ),
                "obstacle_sample_probability": (
                    obstacle_sample_probability
                ),
            }), flush=True)
        # Do not keep a completed training graph alive during the larger fixed probe.
        del losses, loss, input_entity_mask, obstacle_slots
        if controller is not None and (step % validation_interval == 0 or step == steps):
            evaluate_at(step)
        if (
            training_state is not None
            # Live runs save by time: a save every step would take longer than the step. The sampler
            # state is inside the same file, so a restart replays exactly the steps since then.
            and (time.monotonic() - last_save >= checkpoint_seconds if view is not None
                 else step == start_step or step % checkpoint_interval == 0 or step == steps)
        ):
            save_started = time.monotonic()
            save_training_state(
                training_state,
                policy,
                optimizer,
                step,
                rng,
                log,
                average,
                images,
                masks,
            )
            last_save = time.monotonic()
            row['checkpoint_save_seconds'] = last_save - save_started
        if step in keep_states:  # The timed save is overwritten; these stay.
            save_training_state(output / 'kept' / f'{step:06d}' / 'training_state.pt', policy, optimizer, step, rng, log, average, images, masks)
            if average is not None:
                with average.in_place():
                    save_entity_checkpoint(output / 'kept' / f'{step:06d}' / 'averaged', policy, entity_config, source_checkpoint, dataset.normalization(), exist_ok=True)
            save_entity_checkpoint(output / 'kept' / f'{step:06d}', policy, entity_config, source_checkpoint, dataset.normalization(), exist_ok=True)
        if dense_panel is not None and ((step - validation_from) % validation_interval==0 or step in (steps, stop_at)):
            evaluate_view(step, row['samples_seen'])
            torch.mps.empty_cache()  # Scoring's working memory, several GB, which training never uses again.
            own = [m for m in log['validation'] if m['step'] >= validation_from]
            judged = own[-1]
            if stop_on_average:
                with average.in_place():
                    evaluate_view(step, row['samples_seen'], of_average=True)
                judged = log['validation_of_average'][-1]
            from so101.short_round import became_worse
            if len(own) > 1 and (why := became_worse(own[0], judged, stop_if_worse, stop_if_grasps_worse, stop_if_unsteady)):
                log['stopped_because'] = f'average of the last steps: {why}' if stop_on_average else why
                print(log['stopped_because'], flush=True)
                break
    if pile_loader is not None:
        atexit.unregister(pile_loader.close);pile_loader.close()
    if corrected is not None:
        atexit.unregister(corrected.close);corrected.close()
    log["status"] = "stopped" if completed_step < steps else "completed"
    atomic_json(output / "sft_training.json", log)
    save_training_state(training_state, policy, optimizer, completed_step, rng, log, average, images, masks)
    if average is not None:
        with average.in_place():
            save_entity_checkpoint(output / 'averaged', policy, entity_config, source_checkpoint, dataset.normalization(), exist_ok=True)
    if sim is not None:
        sim.close()
    save_entity_checkpoint(
        output,
        policy,
        entity_config,
        source_checkpoint,
        dataset.normalization(),
        exist_ok=True,
    )
    if benchmark_only_allow_unadmitted:
        metadata_path = output / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["benchmark_only"] = True
        atomic_json(metadata_path, metadata)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--episode-storage", type=Path,
                        help="Immutable indexed episode container; retain the original collection catalog")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-only-allow-unadmitted", action="store_true",
                        help="Throughput measurements only; quarantine checkpoints inside outputs/")
    parser.add_argument(
        "--pretrained",
        default="outputs/smolvla_target_color_combined_2000/checkpoints/001000/pretrained_model",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--history-steps", type=int, default=4)
    parser.add_argument("--depth-mode", choices=("known", "blind", "mixed"), default="mixed")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--learning-rate-schedule",
                        choices=("constant", "triangular", "warmup-constant"), default="constant")
    parser.add_argument("--motion-inputs", choices=MOTION_KINDS, default="off",
                        help="Also give the model the arm's joint changes, or those and its gap to the last target, in useful units")
    parser.add_argument("--seen-command", type=json.loads, metavar="ERRORS", help="Tell the policy piece and goal as a real robot could know them, see control_model/seen_command.py: a direction, and a box in the picture while in view. "
                                                                                  "ERRORS is a JSON object with the values of Errors to train with, {} for none")
    parser.add_argument("--goal-mask-weight", type=float, default=0., help="With both: also predict which pixels show the goal's marked spot, with this weight in the loss")
    parser.add_argument("--seen-frames", metavar="FILE", help="First frame of every held-out grasp in which its piece is well in view: its windows are then also scored apart, and the stop line for grasps judges those from there on")
    parser.add_argument("--blind-grasps", nargs="*", default=(), metavar="FILE", help="Grasps that turn before the piece is in view, see control_model/blind_grasps.py: their early windows teach the way there, not the turn")
    parser.add_argument("--box-sights", action="store_true",
                        help="Describe the piece and goal by direction and apparent size, known everywhere, instead of a box in the image plane")
    parser.add_argument("--off-path", type=float, default=0.,
                        help="Chance that a training window is shown with the arm 1 to 4 cm beside its path and leads back; only free-space windows allow it")
    parser.add_argument("--depth-beta", type=float, default=DEPTH[0], help="Error in log depth beyond which the depth loss is linear; at 1 an error of 9%% hardly counts, .02 is what the box uses")
    parser.add_argument("--depth-weight", type=float, default=DEPTH[1], help="Weight of the depth loss")
    parser.add_argument("--box-to-base", type=float, default=0.,
                        help="Share of the box loss's gradient that also trains the base model; the box predictor then no longer gets the box itself, only which piece is meant")
    parser.add_argument("--hide-past", type=float, default=0.,
                        help="Chance that a training window hides the older frames of the arm's history; the current position and last command always stay, and rollouts always see everything")
    parser.add_argument("--corrections", type=Path, help="SFT view of planner corrections, data/corrections/<set>/sft; a second batch per step")
    parser.add_argument("--corrections-batch", type=int, default=0)
    parser.add_argument("--corrections-weight", type=float, default=0., help="Weight of the corrections' loss beside the main batch's loss of weight 1")
    parser.add_argument("--corrections-groups", type=int, default=0, help="States per step that come with all their targets, up to four each")
    parser.add_argument("--corrections-closing", type=float, help="Share of 'close and lift' among the single correction windows, instead of 0.15; the other moments keep their proportions")
    parser.add_argument("--corrections-at-decision", type=float, default=.5, help="Chance that a single correction window begins where the planner took over, and not later")
    parser.add_argument("--corrections-turned", type=int, default=0, help="Scenes per step that come with several turns of their target, up to four each, in place of single windows")
    parser.add_argument("--corrections-newest", type=float, default=0., help="Share of the corrections drawn from the recordings that the set calls its newest, see combine_corrections.py --newest")
    parser.add_argument("--corrections-reserved", metavar="NAME", help="A set the view names as one of its newest: every step gets one of its states with all targets, up to four, and draws it in no other way")
    parser.add_argument("--corrections-instead", type=json.loads, metavar="JSON", help='{"sets": [...], "count": N, "of": [...]}: in every step up to N single grasps of the older recordings, then of the newest sets "of", give way to the newest "sets", which are drawn in no other way. A list of these serves several commands: each may have a "command", otherwise grasp, and moments to "keep"')
    parser.add_argument("--learning-rate-fall", type=float, nargs=2, metavar=("HIGH", "LOW"), help="Learning rate that falls from HIGH to LOW between --validation-from and --stop-at, in place of the schedule")
    parser.add_argument("--average-last", type=int, default=0, help="Also save the average of the weights over about the last N steps, in OUTPUT/averaged; training goes on from the weights themselves")
    parser.add_argument("--mps-limit-gb", type=float, help="Most memory the GPU part may take; beyond it the run ends with its last save")
    parser.add_argument("--renderer-restart-gb", type=float, help="Replace a render process that has grown above this")
    parser.add_argument("--panels", nargs="*", default=(), metavar="NAME=FILE", help="Scenes rendered beforehand by scripts/render_panel.py, scored at every validation")
    parser.add_argument("--image-layers", type=int, help="Train the image connector (0) and the last N layers of the image encoder as well; frozen without it")
    parser.add_argument("--rate-hold", type=float, default=0., help="Share of the round in which --learning-rate-fall stays at its first value")
    parser.add_argument("--picture-path", type=float, default=1., metavar="TIMES", help="How many times the main rate the action part's questions, keys and values for the other inputs learn at")
    parser.add_argument("--image-warmup", type=int, default=0, help="Steps over which their rate rises at the beginning")
    parser.add_argument("--mask-weight", type=float, default=0., help="Also predict which pixels of the picture show the told piece, with this weight in the loss; for training only")
    parser.add_argument("--mask-to-base", type=float, default=0., help="Share of the mask's gradient that trains the action part and the open image parts")
    parser.add_argument("--mask-to-images", type=float, help="The same for the open image parts alone; as --mask-to-base without it")
    parser.add_argument("--mask-rate", type=float, default=5e-4, help="Learning rate of the part that predicts the mask")
    parser.add_argument("--mask-far", type=float, default=1., help="How many times a picture counts for the mask if the told piece is in view but far from the fingers; the mean stays 1")
    parser.add_argument("--stop-if-grasps-worse", type=float, metavar="DEGREES", help="The same for the ordinary windows of grasps alone")
    parser.add_argument("--stop-if-unsteady", type=float, metavar="TIMES", help="The same once the turn of hands that are turned well already spreads this many times as much as at first; needs a panel of steady turns")
    parser.add_argument("--stop-on-average", action="store_true", help="The three stop lines judge the average of --average-last instead of the weights themselves; it is scored as well at every validation")
    parser.add_argument("--stop-if-worse", type=float, metavar="DEGREES", help="End, with everything saved, once a validation finds the arm's error on ordinary windows this much above the run's first one")
    parser.add_argument("--image-rate", type=float, default=1e-5, help="Learning rate of the image parts; it falls together with the main one")
    parser.add_argument("--corrections-workers", type=int, default=1, help="Processes that render corrections, beside --render-workers")
    parser.add_argument("--same-state", type=Path, help="Evaluation set of one state with several targets, from publish_corrections(evaluation=True); scored at every validation")
    parser.add_argument("--stop-at", type=int, help="End after this step, saved so that it can go on; --steps still shapes the learning rate")
    parser.add_argument("--validation-from", type=int, default=0, help="Step from which --validation-interval counts; an SFT-view run that starts there is scored first")
    parser.add_argument("--keep-states", type=int, nargs="*", default=(), help="Steps whose weights and optimizer are kept for good, in OUTPUT/kept")
    parser.add_argument("--warmup-fraction", type=float, default=.1)
    parser.add_argument("--validation-split", type=Path)
    parser.add_argument("--validation-interval", type=int, help="Steps between validations; 25 for an SFT view, otherwise 250")
    parser.add_argument("--validation-seed", type=int, default=961000)
    parser.add_argument("--supervised-validation-probe", action="store_true")
    parser.add_argument("--retain-validation-checkpoints", action="store_true")
    parser.add_argument("--action-coefficient", type=float, default=1)
    parser.add_argument("--box-coefficient", type=float, default=1)
    parser.add_argument(
        "--offscreen-center-coefficient", type=float, default=.1
    )
    parser.add_argument(
        "--manipulation-focus-probability",
        type=float,
        default=.75,
        help=(
            "Probability of sampling push-contact or post-grasp place frames "
            "instead of uniformly sampling the full episode."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--full-state-checkpoint", action="store_true",
                        help="Load every saved model tensor without downloading pretrained base weights")
    parser.add_argument(
        "--paired-batches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Alternate same-scene, different-target batches with shuffled batches.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=("grasp", "view", "push", "place"),
    )
    parser.add_argument(
        "--phase-prompts",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--obstacle-input-start-probability",
        type=float,
        default=1.,
    )
    parser.add_argument(
        "--obstacle-input-end-probability",
        type=float,
        default=.5,
    )
    parser.add_argument(
        "--obstacle-input-decay-steps",
        type=int,
    )
    parser.add_argument(
        "--obstacle-sample-probability",
        type=float,
        default=0.,
    )
    parser.add_argument("--training-state", type=Path)
    parser.add_argument("--initialize-only", action="store_true",
                        help="Save fresh seeded step-zero model/Adam/RNG state without evaluation or updates")
    parser.add_argument("--gradient-accumulation", action="store_true",
                        help="Backpropagate each microbatch before forwarding the next")
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--allow-device-rng-migration", action="store_true")
    parser.add_argument("--device-rng-seed", type=int)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument(
        "--trainable-scope",
        choices=("all", "action-output"),
        default="all",
    )
    parser.add_argument('--checkpoint-seconds',type=float,default=300,help='Longest time between full-state saves when training from an SFT view')
    parser.add_argument('--render-workers',type=int,default=3,help='Processes that render SFT view windows while the model trains')
    parser.add_argument('--render-samples',type=int,default=256,help='Path-tracing samples per pixel for SFT view windows')
    parser.add_argument('--dense-segment-seconds',type=float,default=0,help='Stop gracefully after this long when training from an SFT view; 0 runs until --steps or a STOP file')
    args = parser.parse_args()
    train(
        args.collection,
        args.output,
        args.pretrained,
        args.steps,
        args.batch_size,
        args.history_steps,
        args.depth_mode,
        args.device,
        args.learning_rate,
        args.seed,
        args.paired_batches,
        args.resume,
        tuple(args.tasks) if args.tasks else None,
        args.action_coefficient,
        args.manipulation_focus_probability,
        args.box_coefficient,
        args.offscreen_center_coefficient,
        args.phase_prompts,
        args.obstacle_input_start_probability,
        args.obstacle_input_end_probability,
        args.obstacle_input_decay_steps or args.steps,
        args.obstacle_sample_probability,
        args.training_state,
        args.checkpoint_interval,
        args.trainable_scope,
        args.learning_rate_schedule,
        args.validation_split,
        args.validation_interval,
        args.validation_seed,
        args.warmup_fraction,
        args.supervised_validation_probe,
        args.retain_validation_checkpoints,
        args.allow_device_rng_migration,
        args.device_rng_seed,
        args.episode_storage,
        args.initialize_only,
        args.gradient_accumulation,
        args.micro_batch_size,
        args.full_state_checkpoint,
        args.benchmark_only_allow_unadmitted,
        dense_segment_seconds=args.dense_segment_seconds, checkpoint_seconds=args.checkpoint_seconds,
        render_workers=args.render_workers, render_samples=args.render_samples, motion_inputs=args.motion_inputs, box_sights=args.box_sights, seen_command=args.seen_command, goal_mask_weight=args.goal_mask_weight, blind_grasps=tuple(args.blind_grasps), seen_frames=args.seen_frames, off_path=args.off_path,
        box_to_base=args.box_to_base, depth_beta=args.depth_beta, depth_weight=args.depth_weight, hide_past=args.hide_past, corrections=args.corrections, corrections_batch=args.corrections_batch, corrections_weight=args.corrections_weight, corrections_groups=args.corrections_groups, corrections_closing=args.corrections_closing, corrections_at_decision=args.corrections_at_decision, corrections_turned=args.corrections_turned, corrections_workers=args.corrections_workers, same_state=args.same_state,
        stop_at=args.stop_at, validation_from=args.validation_from, keep_states=tuple(args.keep_states),
        corrections_newest=args.corrections_newest, corrections_reserved=args.corrections_reserved, corrections_instead=args.corrections_instead, learning_rate_fall=tuple(args.learning_rate_fall) if args.learning_rate_fall else None, rate_hold=args.rate_hold, average_last=args.average_last,
        mps_limit_gb=args.mps_limit_gb, renderer_restart_gb=args.renderer_restart_gb, panels=tuple(args.panels), image_layers=args.image_layers, image_rate=args.image_rate, image_warmup=args.image_warmup, picture_path=args.picture_path, mask_weight=args.mask_weight, mask_to_base=args.mask_to_base, mask_rate=args.mask_rate, mask_far=args.mask_far, mask_to_images=args.mask_to_images, stop_if_worse=args.stop_if_worse,
        stop_if_grasps_worse=args.stop_if_grasps_worse, stop_if_unsteady=args.stop_if_unsteady, stop_on_average=args.stop_on_average,
    )


if __name__ == "__main__":
    main()
