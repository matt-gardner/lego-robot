from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate
from torch.utils.checkpoint import checkpoint

from lerobot.policies.common.vla_utils import pad_vector
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from so101.control_model.modeling_entity_smolvla import (
    EntityModelConfig,
    attach_entity_modules,
    load_entity_checkpoint,
    prepare_history_images,
    save_entity_checkpoint,
)
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.cloud_checkpoint import atomic_json, validate_state
from so101.collection_sources import collection_sources, split_sources
from so101.episode_storage import require_training_admission
from so101.evaluate_entity_sim import EntityPolicy
from so101.robot_sim import BeamSimulation, MODEL_ROOT
from so101.resume_rng import DeviceRNGPlan, plan_device_rng, restore_device_rng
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
    model, inputs: tuple, micro_batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if micro_batch_size <= 0 or micro_batch_size % 2:
        raise ValueError("Supervised microbatch size must be positive and even")
    batch_size = inputs[4].shape[0]
    if batch_size <= micro_batch_size:
        return model.forward_entity(*inputs)
    outputs = []
    for start in range(0, batch_size, micro_batch_size):
        end = min(start + micro_batch_size, batch_size)
        chunk = slice_supervised_inputs(inputs, start, end)
        outputs.append(checkpoint(model.forward_entity, *chunk, use_reentrant=False))
    # Reduce the concatenated outputs once: padding/entity weights stay identical
    # to a full batch, and clipping/Adam still happen once per optimizer update.
    return (
        torch.cat([output[0] for output in outputs], dim=0),
        torch.cat([output[1] for output in outputs], dim=0),
        torch.cat([output[2] for output in outputs], dim=0),
        torch.cat([output[3] for output in outputs], dim=0),
        torch.cat([output[4] for output in outputs], dim=0),
    )


def resume_training_log(saved: dict, requested_config: dict, step: int,
                        allow_device_migration: bool = False) -> dict:
    previous_interval = saved["run_config"]["validation_interval"]
    previous_config = dict(saved["run_config"])
    if previous_config.pop("contrast_coefficient", 0) != 0:
        raise ValueError("Cannot resume a checkpoint with the removed contrast objective enabled")
    for name in ("supervised_validation_probe", "retain_validation_checkpoints"):
        if name in requested_config:
            previous_config.setdefault(name, False)
    execution_defaults = {"gradient_accumulation": False, "micro_batch_size": 16}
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
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    state = {
        "step": step,
        "model": {
            name: parameter.detach().cpu()
            for name, parameter in policy.named_parameters()
            if parameter.requires_grad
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
    torch.save(state, temporary)
    temporary.replace(path)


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


def supervised_batch_losses(
    policy, batch, entity_config, device, depth_mode, matched_step,
    obstacle_input_probability, action_coefficient, box_coefficient,
    offscreen_center_coefficient,
    micro_batch_size=16, accumulate_gradients=False, benchmark_profile=None,
):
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
    if matched_step:
        half = batch_size // 2
        noise = policy.model.sample_noise(
            (half, *actions.shape[1:]), actions.device
        ).repeat_interleave(2, dim=0)
        flow_time = policy.model.sample_time(half, actions.device).repeat_interleave(2)
    else:
        noise = policy.model.sample_noise(actions.shape, actions.device)
        flow_time = policy.model.sample_time(batch_size, actions.device)
    inputs = (
        image_list, image_masks, task_tokens, task_mask, state, actions,
        history_state, history_action, role_tokens, role_mask, entity_box,
        entity_visibility, depth_input, depth_known,
        entity_camera_position * depth_known.unsqueeze(-1),
        input_entity_mask, noise, flow_time,
    )
    benchmark_sync()
    if benchmark_profile is not None:
        benchmark_profile["preprocess_tokenize_other_transfer_seconds"] = time.perf_counter() - benchmark_started
        audit_started = time.perf_counter()
        benchmark_profile["prepared_image_sha256"] = [tensor_hash(image) for image in image_list]
        benchmark_profile["prepared_hash_seconds"] = time.perf_counter() - audit_started
        benchmark_profile["prepared_image_devices"] = [str(image.device) for image in image_list]
    if accumulate_gradients:
        normalizers = supervised_loss_normalizers(batch, input_entity_mask, device)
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
                normalizers,
            )
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("Non-finite supervised microbatch loss; previous checkpoint preserved")
            losses["loss"].backward()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0) + value.detach()
            del outputs, losses, value, chunk_batch
        return totals, input_entity_mask, obstacle_slots
    outputs = forward_supervised_batch(policy.model, inputs, micro_batch_size)
    return supervised_loss_terms(
        outputs, batch, input_entity_mask, device, action_coefficient,
        box_coefficient, offscreen_center_coefficient,
    ), input_entity_mask, obstacle_slots


def supervised_loss_normalizers(batch, input_entity_mask, device):
    valid = ~batch["action_is_pad"].to(device)
    tracking = valid[:, :, None] & input_entity_mask[:, None, :]
    if not tracking.any():
        raise ValueError("Full supervised batch has no valid entity-tracking targets")
    visible = tracking & (batch["future_visibility"].to(device) > .5)
    centers = tracking & (batch["future_center_valid"].to(device) > .5)
    shape_known = tracking & (batch.get('future_shape_valid',batch['future_visibility']).to(device) > .5)
    weights = torch.linspace(1, 2, batch["future_box"].shape[1], device=device)
    weights = weights / weights.mean()
    return {
        "action": (valid.sum() * 6).clamp_min(1),
        "visible_center": (weights[None, :, None] * (centers & visible)).sum().clamp_min(1),
        "offscreen_center": (weights[None, :, None] * (centers & ~visible)).sum().clamp_min(1),
        "shape": (weights[None, :, None] * shape_known).sum().clamp_min(1),
        "depth": (tracking & (batch["future_depth_valid"].to(device) > .5)).sum().clamp_min(1),
        "visibility": tracking.sum(),
    }


def supervised_loss_terms(
    outputs, batch, input_entity_mask, device, action_coefficient,
    box_coefficient, offscreen_center_coefficient, normalizers=None,
):
    action_losses, predicted_box, predicted_log_depth, visibility_logits, _ = outputs
    valid_steps = ~batch["action_is_pad"].to(device)
    action_mask = valid_steps[:, :, None]
    action_denominator = ((action_mask.sum() * 6).clamp_min(1)
                          if normalizers is None else normalizers["action"])
    action_loss = (action_losses[:, :, :6] * action_mask).sum() / action_denominator
    future_visibility = batch["future_visibility"].to(device)
    tracking_mask = valid_steps[:, :, None] & input_entity_mask[:, None, :]
    shape_valid_mask = tracking_mask & (batch.get('future_shape_valid',batch['future_visibility']).to(device) > .5)
    center_valid_mask = tracking_mask & (batch["future_center_valid"].to(device) > .5)
    visible_center_mask = center_valid_mask & (future_visibility > .5)
    offscreen_center_mask = center_valid_mask & (future_visibility <= .5)
    future_box = batch["future_box"].to(device)
    step_weights = torch.linspace(1, 2, predicted_box.shape[1], device=device)
    step_weights = step_weights / step_weights.mean()
    center_errors = F.smooth_l1_loss(
        predicted_box[..., :2], future_box[..., :2], beta=.02, reduction="none"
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
            predicted_box[..., 2:5], future_box[..., 2:5], beta=.02, reduction="none"
        ).mean(dim=-1)
        weights = step_weights[None, :, None] * shape_valid_mask
        denominator = weights.sum().clamp_min(1) if normalizers is None else normalizers["shape"]
        shape_loss = (shape_errors * weights).sum() / denominator
    else:
        shape_loss = predicted_box[..., 2:5].sum() * 0
    box_loss = (
        2 * visible_center_loss
        + 2 * offscreen_center_coefficient * offscreen_center_loss + shape_loss
    )
    future_depth = batch["future_depth_m"].to(device).clamp_min(1e-4)
    depth_mask = tracking_mask & (batch["future_depth_valid"].to(device) > .5)
    if depth_mask.any():
        depth_loss = F.smooth_l1_loss(
            predicted_log_depth[depth_mask], future_depth.log()[depth_mask],
            reduction="mean" if normalizers is None else "sum",
        )
        if normalizers is not None:
            depth_loss = depth_loss / normalizers["depth"]
    else:
        depth_loss = predicted_log_depth.sum() * 0
    if tracking_mask.any() or normalizers is None:
        visibility_loss = F.binary_cross_entropy_with_logits(
            visibility_logits[tracking_mask], future_visibility[tracking_mask],
            reduction="mean" if normalizers is None else "sum",
        )
        if normalizers is not None:
            visibility_loss = visibility_loss / normalizers["visibility"]
    else:
        visibility_loss = visibility_logits.sum() * 0
    loss = (action_coefficient * action_loss + box_coefficient * box_loss
            + depth_loss + .1 * visibility_loss)
    return {
        "loss": loss, "action_loss": action_loss, "box_loss": box_loss,
        "depth_loss": depth_loss, "visibility_loss": visibility_loss,
    }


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
    validation_interval: int = 250,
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
    dense_live_qualification: Path | None = None,
    dense_first_hit_labels: bool = False,
    dense_wrist_graph_reuse: bool = False,
    current_rgb_only: bool = False,
    dense_segment_seconds: int = 0,
    dense_pile_mode: str | None = None,
    dense_pile_parent: Path | None = None,
    dense_ready_lanes: int = 0,
    dense_resident_piles: bool = False,
) -> None:
    if dense_resident_piles and (dense_pile_mode!='parallel' or dense_ready_lanes!=4 or batch_size!=32 or micro_batch_size!=32 or benchmark_only_allow_unadmitted or initialize_only or training_state is None or not training_state.is_file()):
        raise ValueError('Resident trial requires admitted physical-32 continuation and existing full state')
    if dense_pile_mode is not None and (dense_pile_mode not in ('serial','parallel') or dense_live_qualification is None or dense_pile_parent is None or batch_size not in (1,8,32) or tasks or phase_prompts):
        raise ValueError('Pile loader requires pinned signed dense phase, full train split, supported batch size and verified weights-only phase parent')
    if dense_pile_mode is None and dense_pile_parent is not None:raise ValueError('Unexpected pile parent')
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
    if supervised_validation_probe_enabled and validation_split is None:
        raise ValueError("Supervised validation requires a frozen validation split")
    if output.exists() and not (training_state is not None and training_state.exists()):
        raise FileExistsError(f"Fresh SFT output already exists: {output}")
    split = (split_sources(collection, json.loads(validation_split.read_text()))
             if validation_split is not None else None)
    excluded = tuple(split["validation"]) if split is not None else ()
    catalog_report = json.loads((collection / "collection.json").read_text())
    catalog = collection_sources(collection, catalog_report)
    dense_provider = dense_panel = None
    dense_identity = staged_normalization = None
    segment_start=time.monotonic()
    rolling=catalog_report.get('phase')=='rolling-recorded-v1'
    if rolling and (not dense_resident_piles or dense_live_qualification!=collection/'receipt.json' or validation_split!=collection/'split.json'):
        raise ValueError('Rolling inputs require native resident mode and pinned revision receipt/split')
    if dense_live_qualification is not None:
        from so101.control_model.dense_validation import require_dense_qualification,DenseValidationPanel
        from so101.control_model.dense_wrist_provider import DenseProvider
        if benchmark_only_allow_unadmitted or initialize_only or paired_batches or not supervised_validation_probe_enabled or device!='mps' or history_steps!=4 or depth_mode!='blind' or validation_interval!=5 or not 1<=dense_segment_seconds<=3400:
            raise ValueError('Dense qualification requires MPS original entity trainer, blind actor depth, history four, unpaired + five-step supervised validation')
        simulated=rolling or catalog_report.get('phase') in ('simulated-planner-command-sft-v1','simulated-signed-command-sft-v3')
        if simulated:
            if not (current_rgb_only and dense_first_hit_labels and dense_wrist_graph_reuse):raise ValueError('Simulated planner phase requires one current RGB, live labels and verified renderer')
            from so101.control_model.dense_simulated_phase import require_simulated_phase
            if rolling:
                from so101.control_model.rolling_native_admission import admit
                dense_identity=admit(collection);staged_normalization=json.loads((collection/'normalization.json').read_text())
            else:require_simulated_phase(collection,dense_live_qualification,split)
        else:
            if current_rgb_only:raise ValueError('Visible-gold timing evidence is not planner-command admission')
            require_dense_qualification(collection,dense_live_qualification,split)
        from so101.control_model.dense_resume import versioned_dense_inputs
        if not rolling:dense_identity,staged_normalization=versioned_dense_inputs(collection,validation_split,dense_live_qualification)
        require_training_admission([s for s in catalog if s not in excluded]);dense_provider=DenseProvider(first_hit_labels=dense_first_hit_labels,graph_reuse=dense_wrist_graph_reuse,simulated_command=simulated,partial_future_geometry=catalog_report.get('future_geometry_policy')=='mask_unrepresentable',signed_geometry=rolling or catalog_report.get('phase')=='simulated-signed-command-sft-v3')
    elif catalog_report.get('kind')=='dense-wrist-entity-v1':raise ValueError('Dense data require real consumer admission receipt')
    elif not benchmark_only_allow_unadmitted:
        require_training_admission(catalog)
    if not set(excluded).issubset(catalog):
        raise ValueError("Frozen validation sources are missing from the requested collection")
    resume_state = (torch.load(training_state, map_location="cpu", weights_only=False)
                    if training_state is not None and training_state.exists() else None)
    if resume_state is not None:
        validate_state(resume_state, allow_untrained=True)
    from so101.control_model.dense_resume import check_dense_resume
    if rolling:
        if resume is not None or resume_state is None or resume_state['log']['dataset']['normalization']!=staged_normalization:raise ValueError('Verified model+Adam/scaler continuation required')
    else:check_dense_resume(dense_identity,staged_normalization,resume_state,resume)
    device_rng_plan = (plan_device_rng(
        resume_state, device, allow_device_rng_migration, device_rng_seed,
    ) if resume_state is not None else None)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    entity_config = EntityModelConfig(history_steps=history_steps, depth_input=depth_mode != "blind", current_rgb_only=current_rgb_only)
    source_checkpoint = pretrained
    normalization = staged_normalization
    pile_parent_receipt = None
    if dense_pile_mode:
        from so101.control_model.dense_tape import read,sha
        assert (rolling or catalog_report['phase']=='simulated-signed-command-sft-v3') and dense_pile_parent.name=='original-entity-real-signed-v3-20261219-a'
        pile_parent_receipt=read(dense_pile_parent/'checkpoint_receipt.json'); ps=read(dense_pile_parent/'sync_status.json'); pl=read(dense_pile_parent/'training/sft_training.json')
        assert ps['state']=='completed' and ps['returncode']==0 and pile_parent_receipt['step']==pl['steps'][-1]['step'] and (pile_parent_receipt['dense_data_identity']==dense_identity if not rolling else pile_parent_receipt['dense_data_identity']['collection_sha256']==dense_identity['signed_validation_anchor'])
    if resume is None:
        base = SmolVLAPolicy.from_pretrained(pretrained)
        attach_entity_modules(base, entity_config)
        policy = base.to(device).train()
        if resume_state is None and catalog_report.get('phase')=='simulated-signed-command-sft-v3':
            from so101.control_model.dense_tape import sha
            parent=catalog_report['weights_only_parent']
            if pile_parent_receipt:
                h=pile_parent_receipt['training_state_sha256'];parent=dict(path=str(dense_pile_parent/'verified_dense_states'/(h+'.pt')),sha256=h,step=pile_parent_receipt['step'])
            path=Path(parent['path']);assert sha(path)==parent['sha256'];saved=torch.load(path,map_location='cpu',weights_only=False)
            assert saved['step']==parent['step'] and saved['log']['dataset']['normalization']==normalization and saved['log']['run_config']['pretrained']==pretrained
            weights=saved['model'];params={k:v for k,v in policy.named_parameters() if v.requires_grad};assert params.keys()==weights.keys()
            with torch.no_grad():
                for name,param in params.items():
                    assert param.shape==weights[name].shape;param.copy_(weights[name])
            del saved,weights,params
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
        **({'wrist_rgb_provider': dense_provider, 'current_rgb_only':current_rgb_only} if dense_provider is not None else {}),
    )
    output.mkdir(parents=True, exist_ok=True)
    if training_state is None:
        training_state = output / "training_state.pt"
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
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
            "micro_batch_size": micro_batch_size,
        },
        "dataset": {
            "episodes": len(dataset.episodes), "frames": len(dataset),
            "held_out_episodes": len(excluded), "normalization": dataset.normalization(),
            "episodes_by_command": {task: len(indices) for task, indices in dataset.task_episode_indices.items()},
        },
    }
    pile_loader=pile_schedule=None
    if dense_pile_mode:
        from so101.control_model.pile_window_schedule import WindowSchedule
        pile_schedule=WindowSchedule(dataset,catalog_report,seed);log['run_config']['pile_sampler']={**pile_schedule.identity,'mode':dense_pile_mode,'weights_only_parent_step':pile_parent_receipt['step'],'weights_only_parent_sha256':pile_parent_receipt['training_state_sha256']};log['pile_consumed_cursor']=0
    if dense_identity is not None:
        log['run_config']['dense_data_identity']=dense_identity
    if benchmark_only_allow_unadmitted:
        log["benchmark_only"] = True
        log["run_config"]["benchmark_only_allow_unadmitted"] = True
    validation_interval_changed = False
    if full_state_checkpoint:
        log["run_config"]["full_state_checkpoint"] = True
    if resume_state is not None:
        assert device_rng_plan is not None
        state = resume_state
        start_step = int(state["step"]) + 1
        validation_interval_changed = (
            state["log"]["run_config"]["validation_interval"] != validation_interval
        )
        if rolling:
            from so101.control_model.rolling_native_admission import transition
            from so101.control_model.rolling_resident import Snapshot
            from so101.control_model.rolling_native_loader import NativeRolling, VERSION as ROLLING
            from so101.control_model.dense_tape import sha
            store=collection.parents[1];pin={'revision':collection.name,'receipt':sha(collection/'receipt.json')};snap=Snapshot(store,store.parent,revision=pin)
            if state['log']['ready_shuffle_contract']!=ROLLING:
                from so101.control_model.rolling_migrate import migrate_any32
                plan,migration=migrate_any32(snap,state['log'],dense_pile_parent/'collection',output.parent/'migration.json',parent_receipt=json.loads((output.parent/'parent-receipt.json').read_text()))
            transition(state,log,training_state,output.parent/'parent-receipt.json')
            if state['log']['ready_shuffle_contract']!=ROLLING:
                state['log']['ready_checkpoint_plan']=plan;state['log']['rolling_legacy_debt']=migration
        log = restore_training_state(
            state, policy, optimizer, rng, log["run_config"], device_rng_plan,
        )
        del state
        del resume_state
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
        held=set(excluded); probe_dataset=EntityTrajectoryDataset(collection,policy.config.chunk_size,history_steps,entity_config.max_entities,normalization=dataset.normalization(),excluded_sources=tuple(s for s in catalog if s not in held),wrist_rgb_provider=dense_provider,current_rgb_only=current_rgb_only);dense_panel=DenseValidationPanel(probe_dataset,dense_provider,output,probe_seed,collection)
        log['dense_live']={'phase':catalog_report.get('phase','historical-dense'),'box_source':('live simulated full wrist projection; not real planner predictions' if simulated else 'visible wrist gold'),'rgb_graph_reuse':dense_wrist_graph_reuse,'renderer_fallback_policy':'none','label_intersection':'first_hit' if dense_first_hit_labels else 'full','input':('one current native wrist RGB' if current_rgb_only else 'four native wrist observations only'),'qualified_by':str(dense_live_qualification),'train_eligible_starts':len(dataset),'validation_mode':'supervised_only_no_rollout','validation_segments':len(probe_dataset.episodes)}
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
    segment_loop_started = time.monotonic()
    if pile_schedule is not None:
        import atexit
        from so101.control_model.pile_training_loader import TrainingLoader
        assert log['pile_consumed_cursor']==sum(r['batch_size'] for r in log['steps']) and len(log['steps'])==start_step-1
        segment_example_start=log['pile_consumed_cursor']
        if batch_size==32:
            from so101.control_model.balanced_sparse import BalancedSparse,VERSION
            if dense_ready_lanes!=4 or micro_batch_size!=32 or dense_pile_mode!='parallel' or gradient_accumulation:raise ValueError('Physical batch 32 requires four quota lanes and one complete balanced forward/backward')
            from so101.control_model.resident_loader import ResidentLoader, VERSION as RESIDENT
            if rolling:
                make_ds=lambda root: EntityTrajectoryDataset(root,policy.config.chunk_size,history_steps,entity_config.max_entities,normalization=normalization,excluded_sources=excluded,wrist_rgb_provider=dense_provider,current_rgb_only=True)
                pile_loader=NativeRolling(snap,dataset,log,make_ds);log['ready_shuffle_contract']=ROLLING
            elif dense_resident_piles:
                pile_loader=ResidentLoader(pile_schedule,segment_example_start,dataset,collection,log)
                log['ready_shuffle_contract']=RESIDENT
            else:
                if log.get('ready_shuffle_contract')==RESIDENT:raise ValueError('Resident checkpoint requires --dense-resident-piles')
                log['ready_shuffle_contract']=VERSION;pile_loader=BalancedSparse(pile_schedule,segment_example_start,dataset,collection,log,output/'sparse-pass-ids')
        elif dense_ready_lanes:
            from so101.control_model.ready_shuffle import ReadyShuffle
            assert dense_ready_lanes in (4,8) and dense_pile_mode=='parallel' and batch_size==micro_batch_size==8 and not gradient_accumulation
            log['ready_shuffle_contract']='ready-pile-shuffle-v1';pile_loader=ReadyShuffle(pile_schedule,segment_example_start,dataset,collection,log,output/'ready-ids',dense_ready_lanes)
        else:
            assert 'ready_shuffle_contract' not in log,'cannot rewind ready-plan into ordinal sampler'
            pile_loader=TrainingLoader(pile_schedule,log['pile_consumed_cursor'],dense_pile_mode=='parallel',dataset,collection)
        atexit.register(pile_loader.close)
    for step in range(start_step, steps + 1):
        if (output / "STOP").exists() or (dense_provider is not None and time.monotonic()-segment_start>=dense_segment_seconds):
            break
        step_start = time.monotonic()
        if dense_provider is not None and pile_loader is None:dense_provider.begin_update()
        current_lr = scheduled_learning_rate(step, steps, learning_rate, learning_rate_schedule, warmup_fraction)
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
        if gradient_accumulation:
            optimizer.zero_grad(set_to_none=True)
        losses, input_entity_mask, obstacle_slots = supervised_batch_losses(
            policy, batch, entity_config, device, depth_mode, matched_step,
            obstacle_input_probability, action_coefficient, box_coefficient,
            offscreen_center_coefficient, micro_batch_size=micro_batch_size,
            accumulate_gradients=gradient_accumulation,
        )
        loss = losses["loss"]
        if not gradient_accumulation:
            optimizer.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite supervised loss; previous checkpoint preserved")
        if not gradient_accumulation:
            loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 10))
        if not math.isfinite(gradient_norm):
            raise FloatingPointError("Non-finite supervised gradients; previous checkpoint preserved")
        if dense_provider is not None: anchor=policy.model.action_out_proj.weight.detach().clone()
        optimizer.step()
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
        if device == "cuda":
            row["device_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        elif device == "mps":
            row["mps_driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
        if dense_provider is not None:
            wall=time.monotonic()-segment_loop_started; completed=step-start_step+1
            if pile_loader is not None:
                cursor=log['pile_consumed_cursor']=pile_loader.committed(batch_size);row.update(pile_producer=pile_telemetry,pile_windows=pile_packets,batch_live_samples=pile_lasts,samples_seen=cursor,ordinal_start=cursor-batch_size,next_ordinal=cursor,image_batch_shape=list(batch['images'].shape),action_batch_shape=list(batch['actions'].shape),batch_fill_seconds=data_seconds,model_phase_start_monotonic=step_start+data_seconds,model_phase_end_monotonic=step_start+elapsed,segment_examples_per_hour=3600*(cursor-segment_example_start)/wall)
                if dense_resident_piles:
                    row.update({k:pile_telemetry[k] for k in ('batch_quota_misses','batch_command_counts','batch_command_targets')})
                if dense_ready_lanes:log['ready_checkpoint_plan']=pile_loader.checkpoint_plan
            row.update(action_head_max_delta=head_delta,last_live_sample=pile_last if pile_loader is not None else dense_provider.last,
                       render_accounting=pile_accounting if pile_loader is not None else dense_provider.finish_update(batch_size),
                       segment_completed_updates=completed,segment_loop_wall_seconds=wall,
                       segment_updates_per_hour=3600*completed/wall)
        log["steps"].append(row)
        row["eta_seconds"] = float(np.mean([item["step_seconds"] for item in log["steps"][-25:]])) * (steps - step)
        atomic_json(output / "sft_training.json", log)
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
            and (rolling or step == start_step or step % checkpoint_interval == 0 or step == steps)
        ):
            save_training_state(
                training_state,
                policy,
                optimizer,
                step,
                rng,
                log,
            )
        if dense_panel is not None and (step % validation_interval==0 or step==steps):
            optimizer.zero_grad(set_to_none=True);log['status']='evaluating';atomic_json(output/'sft_training.json',log)
            metrics=dense_panel.evaluate(policy,entity_config,device,depth_mode,(action_coefficient,box_coefficient,offscreen_center_coefficient),step,start_step-1,row['samples_seen']);log['validation'].append(metrics);log['status']='training';atomic_json(output/'sft_training.json',log)
    if pile_loader is not None:
        atexit.unregister(pile_loader.close);pile_loader.close()
    log["status"] = "stopped" if completed_step < steps else "completed"
    atomic_json(output / "sft_training.json", log)
    save_training_state(training_state, policy, optimizer, completed_step, rng, log)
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
    parser.add_argument("--warmup-fraction", type=float, default=.1)
    parser.add_argument("--validation-split", type=Path)
    parser.add_argument("--validation-interval", type=int, default=250)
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
    parser.add_argument('--dense-current-rgb-only',action='store_true',help='Render and encode only the current wrist RGB; keep all four causal state/action history steps')
    parser.add_argument('--dense-wrist-graph-reuse',action='store_true',help='Use verified per-scene Metal graph for full-quality wrist RGB; no fallback or image cache')
    parser.add_argument('--dense-first-hit-labels',action='store_true',help='Use verified nearest-hit path for dense wrist labels only; RGB renderer unchanged')
    parser.add_argument('--dense-live-qualification',type=Path,help='Verified real entity-consumer receipt for dense live wrist input')
    parser.add_argument('--dense-resident-piles',action='store_true',help='Use four resident pile workers with bounded per-command quotas at a sparse pass boundary')
    parser.add_argument('--dense-ready-lanes',type=int,choices=[4,8],help='Ready-only RAM shuffle, four active piles, one or two replicas per pile')
    parser.add_argument('--dense-pile-mode',choices=['serial','parallel'],help='Ordered four-resident-pile schedule; one or four in-flight requests')
    parser.add_argument('--dense-pile-parent',type=Path,help='Clean verified signed-v3 A weights-only parent for fresh sampler phase')
    parser.add_argument('--dense-segment-seconds',type=int,default=0,help='Graceful wall-time bound, within managed launcher lifetime')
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
        **({'dense_pile_mode':args.dense_pile_mode,'dense_pile_parent':args.dense_pile_parent,'dense_ready_lanes':args.dense_ready_lanes or 0} if args.dense_pile_mode or args.dense_pile_parent else {}),
        **({'dense_resident_piles':True} if args.dense_resident_piles else {}),
        **({'dense_live_qualification':args.dense_live_qualification,'dense_segment_seconds':args.dense_segment_seconds,'dense_first_hit_labels':args.dense_first_hit_labels,'dense_wrist_graph_reuse':args.dense_wrist_graph_reuse,'current_rgb_only':args.dense_current_rgb_only} if args.dense_live_qualification is not None else {}),
    )


if __name__ == "__main__":
    main()
