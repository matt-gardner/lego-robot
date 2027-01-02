from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import copy
import json
import math
from pathlib import Path
import re

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.cache_utils import Cache

from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.common.vla_utils import make_att_2d_masks, pad_vector, resize_with_pad
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching

from so101.control_model.command import WRIST_CAMERA_FOV_Y_DEGREES, WRIST_IMAGE_ASPECT
from so101.control_model.flow_rl import (
    FlowTransition,
    ReplayVelocity,
    finish_velocity_backward,
    gaussian_log_prob,
    independent_noise_like,
    sample_flow_path,
    transition_distribution,
    to_device,
)
from so101.control_model.mask_head import FILE as MASK_FILE, predicted_masks
from so101.control_model.seen_command import SIZE as SEEN_SIZE
from so101.control_model import told_distance


@dataclass
class FrozenObservation:
    pad: Tensor
    cache: Cache
    replay_inputs: tuple | None = None
    row: int | None = None

    def assert_matches(self, pad: Tensor, cache: Cache) -> None:
        if self.row is None:
            raise ValueError("Frozen prefix comparison requires its original batch row")
        selection = slice(self.row, self.row + 1)
        torch.testing.assert_close(pad[selection].detach().cpu(), self.pad)
        for actual, expected in zip(cache.layers, self.cache.layers, strict=True):
            for name in ("keys", "values"):
                torch.testing.assert_close(
                    getattr(actual, name)[selection].detach().cpu(), getattr(expected, name),
                    rtol=0., atol=1e-4,
                )

    @classmethod
    def from_row(cls, pad: Tensor, cache: Cache | None, row: int,
                 replay_inputs: tuple | None = None) -> FrozenObservation:
        if cache is None:
            raise ValueError("Batched trajectory replay requires cached observation features")
        return cls(pad[row:row + 1].detach().to("cpu", copy=True),
                   cls.copy_cache(cache, "cpu", row), replay_inputs, row)

    @staticmethod
    def copy_cache(cache: Cache, device: str | torch.device, row: int | None = None,
                   detach: bool = True) -> Cache:
        result = copy.copy(cache)
        result.layers = []
        for layer in cache.layers:
            copied = copy.copy(layer)
            selection = slice(None) if row is None else slice(row, row + 1)
            keys, values = layer.keys[selection], layer.values[selection]
            copied.keys = (keys.detach() if detach else keys).to(device, copy=True)
            copied.values = (values.detach() if detach else values).to(device, copy=True)
            result.layers.append(copied)
        return result


@dataclass
class _PrefixAdjoint:
    observation: FrozenObservation
    gradients: list[Tensor | None]
    build: Callable[[tuple], tuple[Tensor, Cache]]
    device: torch.device


# Width and height of the wrist image one unit in front of the camera.
IMAGE_PLANE = tuple(2 * math.tan(math.radians(WRIST_CAMERA_FOV_Y_DEGREES) / 2) * side for side in (WRIST_IMAGE_ASPECT, 1.))


def sights_from_boxes(weights: dict[str, Tensor]) -> dict[str, Tensor]:
    """The tensors that change when a model trained on image-plane boxes continues on ``sight``.

    Straight ahead both descriptions agree up to scale and shift, so the trained input weights carry over.
    Away from the centre the direction falls behind the image position (by a fifth at the left and right
    edge, far more outside), so what the model knew about pieces out of view has to be learned again.
    The numbers without a counterpart, among them forward or backward, start at zero.
    """
    name = "model.entity_numeric_proj.0."
    old, bias = weights[name + "weight"], weights[name + "bias"]
    head = weights["model.tracking_head.2.weight"]
    if old.shape[1] != 11 or head.shape[0] != 9:
        raise ValueError("These weights do not take image-plane boxes")
    per_ray = old.new_tensor(IMAGE_PLANE)
    zeros = old.new_zeros(old.shape[0], 4)
    return {
        name + "weight": torch.cat((old[:, :2] / per_ray, old[:, 2:5], zeros, old[:, 5:]), dim=1),
        name + "bias": bias + old[:, :2].sum(1) / 2,
        "model.tracking_head.2.weight": torch.cat((head, torch.zeros_like(head[:1]))),
        "model.tracking_head.2.bias": torch.cat((weights["model.tracking_head.2.bias"], head.new_zeros(1))),
    }


def moments_from_boxes(slots: dict[str, dict[str, Tensor]]) -> dict[str, tuple[Tensor, Tensor]]:
    """AdamW's first and second moments for the tensors of ``sights_from_boxes``, from those of the old tensors.

    A position in the image is half the bias input plus the direction over the image plane's size, so the
    gradient of the direction's weight is that size times (gradient of the position's weight - half the bias's).
    """
    name = "model.entity_numeric_proj.0."
    (old, square), (bias, bias_square) = ((slots[name + part]["exp_avg"], slots[name + part]["exp_avg_sq"]) for part in ("weight", "bias"))
    size = old.new_tensor(IMAGE_PLANE)
    position = square[:, :2] * size ** 2  # The shift only makes gradients smaller, so this is on the careful side.
    usual = position.mean(1, keepdim=True).expand(-1, 4)
    moved = {
        name + "weight": (torch.cat(((old[:, :2] - bias[:, None] / 2) * size, old[:, 2:5], torch.zeros_like(usual), old[:, 5:]), dim=1),
                          torch.cat((position, square[:, 2:5], usual, square[:, 5:]), dim=1)),
        name + "bias": (bias, bias_square),
    }
    for part in ("weight", "bias"):  # Outputs 7 and 8 are the free part of the position.
        first, second = (slots[f"model.tracking_head.2.{part}"][key] for key in ("exp_avg", "exp_avg_sq"))
        moved[f"model.tracking_head.2.{part}"] = torch.cat((first, torch.zeros_like(first[:1]))), torch.cat((second, second[7:9].mean(0, keepdim=True)))
    return moved


BOX_WIDTH, BOX_HEIGHT = 400 / 320, 400 / 240  # A side of ``sight``'s size, in shares of the picture.
USUAL_SIZE = .05  # Half the sum of a piece's sides as ``sight`` gives it, where the piece is out of view (mean of 295 scenes; goals .04).


def seen_from_sights(weights: dict[str, Tensor], usual_size: float = USUAL_SIZE) -> dict[str, Tensor]:
    """The tensors that change when a model trained on ``sight`` continues on ``seen_command``.

    The direction carries over as it is. A box around a piece that lies straight ahead and uncovered has the width
    (half sum + half difference) and the height (half sum - half difference) of the old size, so its two sides start from
    those weights; its middle says at first nothing the direction doesn't. "In view" was a number of its own and is now part
    of having a box. Without a box the model starts as with a piece of the usual size out of view. How a piece lies has
    no counterpart: whatever the model did with it is lost.
    """
    name = "model.entity_numeric_proj.0."
    old, head, bias = weights[name + "weight"], weights["model.tracking_head.2.weight"], weights["model.tracking_head.2.bias"]
    if old.shape[1] != 15 or head.shape[0] != 10:
        raise ValueError("These weights do not take box_sights")
    half, difference, view = old[:, 2], old[:, 3], old[:, 9]
    sides = torch.stack(((half + difference) / 2 / BOX_WIDTH, (half - difference) / 2 / BOX_HEIGHT), 1)
    rows = head[[0, 1, 2, 2, 2, 5, 6, 7, 8, 9, 2]].clone()
    rows[3:5] = 0
    shifts = bias[[0, 1, 2, 2, 2, 5, 6, 7, 8, 9, 2]].clone()
    shifts[3:5] = 0
    shifts[2] += math.log(BOX_WIDTH)  # Small shares grow by this factor.
    shifts[10] += math.log(BOX_HEIGHT)
    return {
        name + "weight": torch.cat((old[:, [0, 1, 5]], torch.zeros_like(sides), sides), 1),
        name + "bias": weights[name + "bias"] + view,
        "model.tracking_head.2.weight": rows,
        "model.tracking_head.2.bias": shifts,
        "model.no_box.weight": (usual_size * half - view)[None].clone(),
    }


def seen_moments(slots: dict[str, dict[str, Tensor]]) -> dict[str, tuple[Tensor, Tensor]]:
    """AdamW's first and second moments for the tensors of ``seen_from_sights``, from those of the old tensors.

    What carries over keeps its own. What is new starts without momentum and with the usual gradient size of its nearest kin.
    """
    name = "model.entity_numeric_proj.0."
    old, square = slots[name + "weight"]["exp_avg"], slots[name + "weight"]["exp_avg_sq"]
    usual = square[:, [0, 1, 5]].mean(1, keepdim=True).expand(-1, 4)
    bias, bias_square = slots[name + "bias"]["exp_avg"], slots[name + "bias"]["exp_avg_sq"]
    moved = {
        name + "weight": (torch.cat((old[:, [0, 1, 5]], torch.zeros_like(usual)), 1), torch.cat((square[:, [0, 1, 5]], usual), 1)),
        name + "bias": (bias, bias_square),
        "model.no_box.weight": (torch.zeros_like(bias)[None], bias_square[None].clone()),
    }
    for part in ("weight", "bias"):
        first, second = (slots[f"model.tracking_head.2.{part}"][key][[0, 1, 2, 7, 8, 5, 6, 7, 8, 9, 2]].clone() for key in ("exp_avg", "exp_avg_sq"))
        first[[2, 3, 4, 10]] = 0
        moved[f"model.tracking_head.2.{part}"] = first, second
    return moved


MOTION_KINDS = ("off", "changes", "both")
MOTION_STATISTICS = ("state_mean", "state_std", "action_mean", "action_std", "gap_mean", "gap_std", "change_std")


@dataclass(frozen=True)
class EntityModelConfig:
    max_entities: int = 4
    history_steps: int = 4
    role_token_length: int = 8
    depth_input: bool = True
    current_grasp_prediction: bool = False
    current_rgb_only: bool = False
    # How the arm's own motion is also given to the model, already in useful units: None, or
    # ``kind`` ('changes' or 'both') and the statistics from ``sft_view.motion_statistics``.
    motion_inputs: dict | None = None
    # Command geometry as ``live_amodal.sight`` (direction and apparent size, known everywhere)
    # instead of a box in the image plane.
    box_sights: bool = False
    # The box predictor is told only WHICH piece is meant, not where it is, so that the transformer has to carry that.
    role_only_tracking: bool = False
    # The older frames of the arm's history can be hidden behind a learned marker during training. The current position
    # and the last command are always shown: without them the next motion is not determined.
    hideable_past: bool = False
    # All inputs see each other, both ways: picture and words also look at the arm's state, its history and the boxes, instead
    # of only the later ones at the earlier. No input sees the actions, and the actions see what they saw before.
    open_prefix: bool = False
    # Piece and goal as ``seen_command`` describes them, what a real robot can be told: a direction, and a box in the picture while in view.
    seen_command: bool = False
    # Trained image parts, see ``image_parts``: None for none, 0 for the connector alone, N for the last N encoder layers as well.
    image_layers: int | None = None
    # About how far the piece lies from the goal along the table, worked out from the told directions and the joints, see
    # ``told_distance``: None for a model without it, else the constants of its arm and normalization.
    told_distance: dict | None = None

    def __post_init__(self) -> None:
        if self.told_distance is not None:
            if not self.seen_command:
                raise ValueError("The told distance is worked out from seen_command")
            told_distance.check(self.told_distance)
        if self.motion_inputs is not None:
            expected = {"kind", *MOTION_STATISTICS}
            if set(self.motion_inputs) != expected or self.motion_inputs["kind"] not in MOTION_KINDS[1:]:
                raise ValueError(f"Motion inputs need exactly {sorted(expected)}, with a known kind")
            for name in MOTION_STATISTICS:
                values = torch.tensor(self.motion_inputs[name], dtype=torch.float64)
                if values.shape != (6,) or not values.isfinite().all() or name.endswith("std") and not (values > 0).all():
                    raise ValueError(f"Invalid motion input statistics: {name}")
        if self.seen_command and self.box_sights:
            raise ValueError("seen_command takes the place of box_sights")
        if self.max_entities <= 0 or self.history_steps <= 0 or self.role_token_length <= 0:
            raise ValueError("Entity model dimensions must be positive")
        if type(self.current_grasp_prediction) is not bool:
            raise ValueError("Current grasp prediction must be a boolean")


def role_embeddings(model, role_tokens: Tensor, role_attention_mask: Tensor) -> Tensor:
    batch, entities, role_length = role_tokens.shape
    flat_tokens = role_tokens.reshape(batch * entities, role_length)
    flat_mask = role_attention_mask.reshape(batch * entities, role_length).bool()
    found = model.vlm_with_expert.embed_language_tokens(flat_tokens)
    found = found * flat_mask.unsqueeze(-1)
    found = found.sum(dim=1) / flat_mask.sum(dim=1, keepdim=True).clamp_min(1)
    return found.reshape(batch, entities, -1).to(
        dtype=model.entity_numeric_proj[0].weight.dtype
    )


class EntityVLAFlowMatching(VLAFlowMatching):
    rl_replay_implementation = "batch-prefix-vjp-v2"
    # Share of the box loss's gradient that goes on into the base model; the predictor itself always gets all of it.
    box_to_base = 0.

    @contextmanager
    def replay_prefix_batch(self) -> Iterator[None]:
        if getattr(self, "_rl_pending_prefix", None) is not None:
            raise ValueError("Prefix backward batches cannot be nested")
        pending: dict[int, list[_PrefixAdjoint]] = {}
        self._rl_pending_prefix = pending
        try:
            yield
            while pending:
                _, requests = pending.popitem()
                first = requests[0]
                with torch.profiler.record_function("rl.prefix_recompute"):
                    pad, cache = first.build(to_device(
                        first.observation.replay_inputs, first.device,
                    ))
                for request in requests:
                    request.observation.assert_matches(pad, cache)
                sources, gradients = [], []
                for index, source in enumerate(
                    getattr(layer, name) for layer in cache.layers for name in ("keys", "values")
                ):
                    combined = None
                    for request in requests:
                        gradient = request.gradients[index]
                        if gradient is None:
                            continue
                        row = request.observation.row
                        if row is None:
                            raise ValueError("Shared prefix derivatives require original batch rows")
                        if combined is None:
                            combined = torch.zeros_like(source)
                        combined[row:row + 1].add_(gradient.to(source.device))
                    if combined is not None:
                        sources.append(source)
                        gradients.append(combined)
                with torch.profiler.record_function("rl.prefix_backward"):
                    torch.autograd.backward(sources, gradients)
                del pad, cache, sources, gradients
        finally:
            self._rl_pending_prefix = None

    def init_entity_modules(self, entity_config: EntityModelConfig) -> None:
        self.entity_config = entity_config
        text_hidden = self.vlm_with_expert.config.text_config.hidden_size
        expert_hidden = self.vlm_with_expert.expert_hidden_size
        self.entity_numeric_proj = nn.Sequential(
            nn.Linear(SEEN_SIZE - 1 if entity_config.seen_command else 15 if entity_config.box_sights else 11, text_hidden),
            nn.SiLU(),
            nn.Linear(text_hidden, text_hidden),
        )
        self.entity_norm = nn.LayerNorm(text_hidden)
        self.history_motion_proj = nn.Sequential(
            nn.Linear(12, text_hidden),
            nn.SiLU(),
            nn.Linear(text_hidden, text_hidden),
        )
        self.history_time_embedding = nn.Embedding(entity_config.history_steps, text_hidden)
        self.entity_to_expert = nn.Linear(text_hidden, expert_hidden)
        self.tracking_head = nn.Sequential(
            nn.Linear(expert_hidden * 2, expert_hidden),
            nn.SiLU(),
            nn.Linear(expert_hidden, 11 if entity_config.seen_command else 10 if entity_config.box_sights else 9),
        )
        if entity_config.current_grasp_prediction:
            self.current_grasp_head = nn.Linear(text_hidden, 2)
        if entity_config.motion_inputs is not None:
            # Beside the first history layer, starting at zero, so adding it changes nothing until it is trained.
            self.history_motion_extra = nn.Linear(12, text_hidden, bias=False)
            nn.init.zeros_(self.history_motion_extra.weight)
            for name in MOTION_STATISTICS:
                self.register_buffer(f"motion_{name}", torch.tensor(entity_config.motion_inputs[name], dtype=torch.float32), persistent=False)
        if entity_config.hideable_past:
            # Last, so that a saved training state can be given this weight at its end.
            self.hidden_past = nn.Embedding(1, text_hidden)
        if entity_config.seen_command:
            self.no_box = nn.Embedding(1, text_hidden)  # Last for the same reason. It stands where the box's numbers would.
        if entity_config.told_distance is not None:
            self._init_told_distance()

    def _init_told_distance(self) -> None:
        # Starts at zero, so that the model with it is the model without it until it is trained.
        self.told_distance_proj = nn.Linear(told_distance.SIZE, self.entity_norm.weight.numel(), bias=False)
        nn.init.zeros_(self.told_distance_proj.weight)

    def open_told_distance(self, found: dict) -> EntityModelConfig:
        """Give a model without the told distance this input; returns its new settings."""
        if self.entity_config.told_distance is not None:
            raise ValueError("This model has the told distance already")
        self.entity_config = replace(self.entity_config, told_distance=found)
        self._init_told_distance()
        self.told_distance_proj.to(device=self.entity_norm.weight.device, dtype=self.entity_norm.weight.dtype)
        return self.entity_config

    def _motion_inputs(self, history_state: Tensor, history_action: Tensor) -> Tensor:
        """Per history frame: last applied target minus measured joint, and joint change since the frame before.

        Both inputs hold these already, but divided by the joints' whole range, where they almost vanish.
        """
        state = history_state.float() * self.motion_state_std + self.motion_state_mean
        applied = history_action.float() * self.motion_action_std + self.motion_action_mean
        gap = (applied - state - self.motion_gap_mean) / self.motion_gap_std
        if self.entity_config.motion_inputs["kind"] == "changes":
            gap = torch.zeros_like(gap)
        change = torch.cat((torch.zeros_like(state[:, :1]), state[:, 1:] - state[:, :-1]), dim=1) / self.motion_change_std
        return torch.cat((gap, change), dim=-1).clamp(-8, 8)

    def enable_current_grasp_prediction(self) -> EntityModelConfig:
        if not self.entity_config.current_grasp_prediction:
            reference = self.entity_norm.weight
            self.current_grasp_head = nn.Linear(reference.numel(), 2).to(
                device=reference.device, dtype=reference.dtype,
            )
            self.entity_config = replace(self.entity_config, current_grasp_prediction=True)
        return self.entity_config

    def current_grasp_logits(self, observation: tuple) -> Tensor:
        """Predict bilateral contact and current native grasp, never future actions."""
        if not self.entity_config.current_grasp_prediction:
            raise ValueError("Current grasp prediction is not enabled")
        if len(observation) != 15:
            raise ValueError("Current grasp requires the 15 observation-only inputs")
        prefix, pad, attention, _ = self._prefix_with_entities(*observation)
        # Prefill forces the actor's observation-only path in cross-attention models.
        (features, _), _ = self.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad, attention),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None, inputs_embeds=[prefix, None], use_cache=True,
        )
        entities = observation[-1].shape[1]
        features = features[:, -entities:].to(dtype=self.current_grasp_head.weight.dtype)
        return self.current_grasp_head(features).float()

    def _entity_embeddings(
        self,
        role_tokens: Tensor,
        role_attention_mask: Tensor,
        boxes: Tensor,
        visibility: Tensor,
        depth_m: Tensor,
        depth_known: Tensor,
        camera_position: Tensor,
        entity_mask: Tensor,
        joints: Tensor | None = None,
    ) -> Tensor:
        roles = role_embeddings(self, role_tokens, role_attention_mask)
        if self.entity_config.seen_command:
            if boxes.shape[-1] != SEEN_SIZE:
                raise ValueError(f"This model is told {SEEN_SIZE} numbers for each entity, not {boxes.shape[-1]}")
            first, *rest = self.entity_numeric_proj
            there = boxes[..., -1:].to(dtype=first.weight.dtype)
            told = first(boxes[..., :-1].to(dtype=first.weight.dtype)) + (1 - there) * self.no_box.weight.to(dtype=first.weight.dtype)
            for layer in rest:
                told = layer(told)
            if self.entity_config.told_distance is not None:
                found = self.entity_config.told_distance
                goal = told_distance.goal_rows(found, role_tokens, role_attention_mask, entity_mask)
                far = told_distance.shown(*told_distance.distance(found, boxes, joints, goal, entity_mask))
                extra = self.told_distance_proj(far.to(dtype=told.dtype))
                told = told + extra[:, None] * goal[..., None].to(dtype=told.dtype)
            embeddings = self.entity_norm(roles + told)
            return embeddings * entity_mask.unsqueeze(-1).to(dtype=embeddings.dtype)
        # Positive mean extent encodes a known 2-D box. Unknown geometry has
        # no coordinate contribution, while its role and measured visibility remain.
        # Padding alone removes the entire token via entity_mask below.
        boxes=torch.where(boxes[...,2:3]>0,boxes,torch.zeros_like(boxes))
        numeric = torch.cat(
            (
                boxes,
                visibility.unsqueeze(-1),
                depth_m.unsqueeze(-1),
                depth_known.unsqueeze(-1),
                camera_position,
            ),
            dim=-1,
        ).to(dtype=self.entity_numeric_proj[0].weight.dtype)
        numeric_embeddings = self.entity_numeric_proj(numeric)
        embeddings = self.entity_norm(roles + numeric_embeddings)
        return embeddings * entity_mask.unsqueeze(-1).to(dtype=embeddings.dtype)

    def _prefix_with_entities(
        self,
        images: list[Tensor],
        image_masks: list[Tensor],
        language_tokens: Tensor,
        language_masks: Tensor,
        state: Tensor,
        history_state: Tensor,
        history_action: Tensor,
        role_tokens: Tensor,
        role_attention_mask: Tensor,
        boxes: Tensor,
        visibility: Tensor,
        depth_m: Tensor,
        depth_known: Tensor,
        camera_position: Tensor,
        entity_mask: Tensor,
        hide_past: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """``hide_past`` marks the rows of the batch that show only the newest frame of the arm's history."""
        prefix, pad_mask, attention_mask = super().embed_prefix(
            images, image_masks, language_tokens, language_masks, state
        )
        entity_embeddings = self._entity_embeddings(
            role_tokens,
            role_attention_mask,
            boxes,
            visibility,
            depth_m,
            depth_known,
            camera_position,
            entity_mask,
            history_state[:, -1],
        )
        history = torch.cat((history_state, history_action), dim=-1)
        first, *rest = self.history_motion_proj
        history_embeddings = first(history.to(dtype=first.weight.dtype))
        if self.entity_config.motion_inputs is not None:
            motion = self._motion_inputs(history_state, history_action)
            history_embeddings = history_embeddings + self.history_motion_extra(
                motion.to(dtype=self.history_motion_extra.weight.dtype)
            ).to(dtype=history_embeddings.dtype)
        for layer in rest:
            history_embeddings = layer(history_embeddings)
        history_embeddings = history_embeddings.to(dtype=prefix.dtype)
        if hide_past is not None:
            if not self.entity_config.hideable_past or self.entity_config.motion_inputs is not None:
                raise ValueError("Hiding the past needs a model with a marker for it, and without motion inputs, which repeat it")
            marker = self.hidden_past.weight.to(dtype=history_embeddings.dtype)
            older = torch.where(hide_past.to(history_embeddings.device).bool()[:, None, None], marker, history_embeddings[:, :-1])
            history_embeddings = torch.cat((older, history_embeddings[:, -1:]), dim=1)
        steps = history_embeddings.shape[1]
        time_ids = torch.arange(steps, device=history_embeddings.device)
        history_embeddings = history_embeddings + self.history_time_embedding(time_ids)[None]
        history_mask = torch.ones(
            history_embeddings.shape[:2], dtype=torch.bool, device=history_embeddings.device
        )
        entity_mask = entity_mask.bool()
        prefix = torch.cat((prefix, history_embeddings, entity_embeddings), dim=1)
        pad_mask = torch.cat((pad_mask, history_mask, entity_mask), dim=1)
        added_attention = torch.ones(
            1,
            steps + entity_embeddings.shape[1],
            dtype=torch.bool,
            device=attention_mask.device,
        ).expand(attention_mask.shape[0], -1)
        attention_mask = torch.cat((attention_mask, added_attention), dim=1)
        if self.entity_config.open_prefix:
            attention_mask = torch.zeros_like(attention_mask)  # One block; what is padded or unused stays out by ``pad_mask``.
        if self.entity_config.role_only_tracking:
            entity_embeddings = self.entity_norm(role_embeddings(self, role_tokens, role_attention_mask)).detach()
        return prefix, pad_mask, attention_mask, entity_embeddings

    def _tracking_predictions(
        self,
        suffix_out: Tensor,
        entity_embeddings: Tensor,
        *,
        detach_features: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if detach_features:
            entity_embeddings = entity_embeddings.detach()
            shared = self.box_to_base
            # The same numbers either way; only the gradient into the base model is scaled.
            suffix_out = suffix_out.detach() + shared * (suffix_out - suffix_out.detach()) if shared else suffix_out.detach()
        entity_queries = self.entity_to_expert(
            entity_embeddings.to(dtype=self.entity_to_expert.weight.dtype)
        )
        action_features = suffix_out[:, :, None, :].expand(
            -1, -1, entity_queries.shape[1], -1
        )
        entity_features = entity_queries[:, None, :, :].expand(
            -1, suffix_out.shape[1], -1, -1
        )
        interaction = torch.cat((action_features, entity_features), dim=-1)
        raw = self.tracking_head(interaction)
        center = torch.sigmoid(raw[..., :2]) + raw[..., 7:9]
        mean_extent = torch.sigmoid(raw[..., 2:3])
        anisotropy_raw = raw[..., 3:5]
        anisotropy = (
            mean_extent
            * anisotropy_raw
            / (1 + torch.linalg.vector_norm(anisotropy_raw, dim=-1, keepdim=True))
        )
        if self.entity_config.box_sights or self.entity_config.seen_command:
            # The same image position, as a ray one unit deep; the extra output can turn it backward.
            ray = torch.cat(((center - .5) * center.new_tensor(IMAGE_PLANE), 1 + raw[..., 9:10]), dim=-1)
            ray = F.normalize(ray, dim=-1)
        if self.entity_config.seen_command:
            # The box of what can be seen lies about where the direction points; how far beside is predicted apart.
            boxes = torch.cat((ray, center + raw[..., 3:5], mean_extent, torch.sigmoid(raw[..., 10:11])), dim=-1)
        elif self.entity_config.box_sights:
            boxes = torch.cat((ray[..., :2], mean_extent, anisotropy, ray[..., 2:]), dim=-1)
        else:
            boxes = torch.cat((center, mean_extent, anisotropy), dim=-1)
        log_depth = raw[..., 5]
        visibility_logits = raw[..., 6]
        return boxes, log_depth, visibility_logits

    def _denoise_step_entity(
        self,
        prefix_pad_masks: Tensor,
        past_key_values,
        x_t: Tensor,
        timestep: Tensor,
    ) -> Tensor:
        suffix, suffix_pad, suffix_attention = self.embed_suffix(x_t, timestep)
        suffix_length = suffix_pad.shape[1]
        batch = prefix_pad_masks.shape[0]
        prefix_length = prefix_pad_masks.shape[1]
        prefix_attention = prefix_pad_masks[:, None, :].expand(
            batch, suffix_length, prefix_length
        )
        suffix_attention_2d = make_att_2d_masks(suffix_pad, suffix_attention)
        attention = torch.cat((prefix_attention, suffix_attention_2d), dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        positions = prefix_offsets + torch.cumsum(suffix_pad, dim=1) - 1
        outputs, _ = self.vlm_with_expert.forward(
            attention_mask=attention,
            position_ids=positions,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix],
            use_cache=self.config.use_cache,
        )
        if past_key_values is not None:
            past_key_values.crop(prefix_length)
        suffix_out = outputs[1][:, -self.config.chunk_size :].float()
        return self.action_out_proj(suffix_out)

    def _rl_velocity_function(
        self, inputs: tuple, frozen_observation: FrozenObservation | None = None,
        capture: Callable[[Tensor, Cache | None], None] | None = None,
    ) -> Callable[[Tensor, Tensor], Tensor]:
        full_gradients = getattr(self, "rl_train_full_model", False) and torch.is_grad_enabled()
        def prefix_features(prefix_inputs):
            prefix, prefix_pad, attention, _ = self._prefix_with_entities(*prefix_inputs)
            _, prefix_cache = self.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(prefix_pad, attention),
                position_ids=torch.cumsum(prefix_pad, dim=1) - 1,
                past_key_values=None, inputs_embeds=[prefix, None],
                use_cache=self.config.use_cache,
            )
            return prefix_pad, prefix_cache

        if full_gradients:
            if frozen_observation is None:
                with torch.no_grad():
                    pad, cache = prefix_features(inputs)
            else:
                if frozen_observation.replay_inputs is None or frozen_observation.row is None:
                    raise ValueError("Full-model replay requires the original observation batch")
                pad = frozen_observation.pad.to(inputs[4].device)
                cache = frozen_observation.cache
            if cache is None:
                raise ValueError("Full-model replay requires observation cache features")
            leaves = FrozenObservation.copy_cache(cache, inputs[4].device)
            tensors = [
                getattr(layer, name).requires_grad_(True)
                for layer in leaves.layers for name in ("keys", "values")
            ]

            def evaluate(latent, timestep):
                with torch.profiler.record_function("rl.denoise_replay"):
                    return self._denoise_step_entity(
                        pad, FrozenObservation.copy_cache(leaves, inputs[4].device, detach=False),
                        latent, timestep,
                    )

            def backward_prefix():
                gradients = [value.grad for value in tensors]
                if not any(value is not None for value in gradients):
                    raise ValueError("Full-model replay must backpropagate its losses before finalizing the prefix")
                pending = getattr(self, "_rl_pending_prefix", None)
                if pending is not None and frozen_observation is not None:
                    # Keep adjoints, not prefix graphs or per-decision images, off the GPU.
                    pending.setdefault(id(frozen_observation.replay_inputs), []).append(_PrefixAdjoint(
                        frozen_observation,
                        [value.detach().to("cpu", copy=True) if value is not None else None
                         for value in gradients],
                        prefix_features, inputs[4].device,
                    ))
                    for value in tensors:
                        value.grad = None
                    return
                with torch.profiler.record_function("rl.prefix_recompute"):
                    prefix_inputs = (inputs if frozen_observation is None else
                                     to_device(frozen_observation.replay_inputs, inputs[4].device))
                    original_pad, original = prefix_features(prefix_inputs)
                    if frozen_observation is not None:
                        frozen_observation.assert_matches(original_pad, original)
                        original = FrozenObservation.copy_cache(
                            original, inputs[4].device, frozen_observation.row, detach=False,
                        )
                sources = [
                    getattr(layer, name) for layer in original.layers for name in ("keys", "values")
                ]
                active = [(source, gradient) for source, gradient in zip(sources, gradients, strict=True)
                          if gradient is not None]
                # Accumulated cache derivatives give the exact prefix vector-Jacobian product.
                with torch.profiler.record_function("rl.prefix_backward"):
                    torch.autograd.backward(
                        [source for source, _ in active], [gradient for _, gradient in active],
                    )
                for value in tensors:
                    value.grad = None

            return ReplayVelocity(evaluate, backward_prefix)
        if frozen_observation is not None:
            pad = frozen_observation.pad.to(inputs[4].device)
            cache = FrozenObservation.copy_cache(frozen_observation.cache, inputs[4].device)
        else:
            with torch.no_grad():
                prefix, pad, attention, _ = self._prefix_with_entities(*inputs)
                _, cache = self.vlm_with_expert.forward(
                    attention_mask=make_att_2d_masks(pad, attention),
                    position_ids=torch.cumsum(pad, dim=1) - 1,
                    past_key_values=None,
                    inputs_embeds=[prefix, None],
                    use_cache=self.config.use_cache,
                )
        if capture is not None:
            capture(pad, cache)
        def velocity(latent: Tensor, timestep: Tensor) -> Tensor:
            result = self._denoise_step_entity(pad, cache, latent, timestep)
            if cache is not None:
                # Cropping removes suffix tokens, but not their autograd graph.
                for layer in cache.layers:
                    layer.keys = layer.keys.detach()
                    layer.values = layer.values.detach()
            return result

        return velocity

    @torch.no_grad()
    def sample_actions_entity_sde(
        self, inputs: tuple, noise_scale: float,
        final_action_shape: tuple[int, int] | None = None,
        record_noise: bool = False,
        generators: list[torch.Generator] | None = None,
        capture: Callable[[Tensor, Cache | None], None] | None = None,
    ) -> tuple[Tensor, list[FlowTransition]]:
        state = inputs[4]
        shape = (state.shape[0], self.config.chunk_size, self.config.max_action_dim)
        noise = (self.sample_noise(shape, state.device) if generators is None else
                 independent_noise_like(torch.empty(shape, device=state.device), generators))
        return sample_flow_path(
            self._rl_velocity_function(inputs, capture=capture), noise,
            self.config.num_steps, noise_scale,
            final_action_shape,
            record_noise,
            generators,
        )

    def denoising_log_probs_entity(
        self, inputs: tuple, path: list[FlowTransition],
        frozen_observation: FrozenObservation | None = None,
    ) -> Iterator[Tensor]:
        velocity = self._rl_velocity_function(inputs, frozen_observation)
        device = inputs[4].device
        for transition in path:
            latent = transition.latent.to(device)
            timestep = torch.full(
                (latent.shape[0],), transition.time,
                dtype=torch.float32, device=device,
            )
            mean, std = transition_distribution(
                latent, velocity(latent, timestep), transition.time,
                transition.step_size, transition.noise_scale,
            )
            yield gaussian_log_prob(
                transition.next_latent.to(device), mean, std, transition.active_shape
            )
        finish_velocity_backward(velocity)

    def forward_entity(
        self,
        images: list[Tensor],
        image_masks: list[Tensor],
        language_tokens: Tensor,
        language_masks: Tensor,
        state: Tensor,
        actions: Tensor,
        history_state: Tensor,
        history_action: Tensor,
        role_tokens: Tensor,
        role_attention_mask: Tensor,
        boxes: Tensor,
        visibility: Tensor,
        depth_m: Tensor,
        depth_known: Tensor,
        camera_position: Tensor,
        entity_mask: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        *,
        hide_past: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        time_expanded = time[:, None, None]
        noisy_actions = time_expanded * noise + (1 - time_expanded) * actions
        target_velocity = noise - actions
        prefix, prefix_pad, prefix_attention, entity_embeddings = self._prefix_with_entities(
            images,
            image_masks,
            language_tokens,
            language_masks,
            state,
            history_state,
            history_action,
            role_tokens,
            role_attention_mask,
            boxes,
            visibility,
            depth_m,
            depth_known,
            camera_position,
            entity_mask,
            **({} if hide_past is None else {"hide_past": hide_past}),
        )
        suffix, suffix_pad, suffix_attention = self.embed_suffix(noisy_actions, time)
        pad_mask = torch.cat((prefix_pad, suffix_pad), dim=1)
        attention_mask = torch.cat((prefix_attention, suffix_attention), dim=1)
        attention_2d = make_att_2d_masks(pad_mask, attention_mask)
        position_ids = torch.cumsum(pad_mask, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=attention_2d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix, suffix],
            use_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :].float()
        predicted_velocity = self.action_out_proj(suffix_out)
        action_losses = F.mse_loss(target_velocity, predicted_velocity, reduction="none")
        predicted_boxes, predicted_log_depth, visibility_logits = self._tracking_predictions(
            suffix_out, entity_embeddings, detach_features=True
        )
        return (
            action_losses,
            predicted_boxes,
            predicted_log_depth,
            visibility_logits,
            predicted_velocity,
            *(predicted_masks(self, suffix_out) if hasattr(self, "mask_head") else ()),
        )

    @torch.no_grad()
    def sample_actions_entity(
        self,
        images: list[Tensor],
        image_masks: list[Tensor],
        language_tokens: Tensor,
        language_masks: Tensor,
        state: Tensor,
        history_state: Tensor,
        history_action: Tensor,
        role_tokens: Tensor,
        role_attention_mask: Tensor,
        boxes: Tensor,
        visibility: Tensor,
        depth_m: Tensor,
        depth_known: Tensor,
        camera_position: Tensor,
        entity_mask: Tensor,
        noise: Tensor | None = None,
        return_tracking: bool = True,
        hide_past: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None, Tensor | None]:
        # Control-only consumers need the same actions, not a second full-prefix
        # transformer pass for tracking outputs they immediately discard.
        if type(return_tracking) is not bool:
            raise ValueError("return_tracking must be a boolean")
        batch = state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (batch, self.config.chunk_size, self.config.max_action_dim), state.device
            )
        prefix, prefix_pad, prefix_attention, entity_embeddings = self._prefix_with_entities(
            images,
            image_masks,
            language_tokens,
            language_masks,
            state,
            history_state,
            history_action,
            role_tokens,
            role_attention_mask,
            boxes,
            visibility,
            depth_m,
            depth_known,
            camera_position,
            entity_mask,
            **({} if hide_past is None else {"hide_past": hide_past}),
        )
        prefix_attention_2d = make_att_2d_masks(prefix_pad, prefix_attention)
        prefix_positions = torch.cumsum(prefix_pad, dim=1) - 1
        _, cache = self.vlm_with_expert.forward(
            attention_mask=prefix_attention_2d,
            position_ids=prefix_positions,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=self.config.use_cache,
        )
        actions = euler_integrate(
            lambda value, timestep: self._denoise_step_entity(
                prefix_pad_masks=prefix_pad,
                past_key_values=cache,
                x_t=value,
                timestep=timestep,
            ),
            noise,
            self.config.num_steps,
        )
        if not return_tracking:
            return actions, None, None, None
        timestep = torch.zeros(batch, device=state.device)
        suffix, suffix_pad, suffix_attention = self.embed_suffix(actions, timestep)
        pad_mask = torch.cat((prefix_pad, suffix_pad), dim=1)
        attention_mask = torch.cat((prefix_attention, suffix_attention), dim=1)
        attention_2d = make_att_2d_masks(pad_mask, attention_mask)
        positions = torch.cumsum(pad_mask, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=attention_2d,
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[prefix, suffix],
            use_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :].float()
        predicted_boxes, predicted_log_depth, visibility_logits = self._tracking_predictions(
            suffix_out, entity_embeddings
        )
        return actions, predicted_boxes, predicted_log_depth, visibility_logits


def attach_entity_modules(
    policy: SmolVLAPolicy, entity_config: EntityModelConfig
) -> SmolVLAPolicy:
    if not isinstance(policy.model, EntityVLAFlowMatching):
        policy.model.__class__ = EntityVLAFlowMatching
        policy.model.init_entity_modules(entity_config)
        if entity_config.image_layers is not None:
            from .image_parts import open_image_parts
            open_image_parts(policy.model, entity_config.image_layers)
    return policy


def prepare_history_images(policy: SmolVLAPolicy, images: Tensor) -> tuple[list[Tensor], list[Tensor]]:
    if images.ndim != 5:
        raise ValueError("Expected history images with shape (batch, time, channels, height, width)")
    prepared, masks = [], []
    for index in range(images.shape[1]):
        image = images[:, index]
        if policy.config.resize_imgs_with_padding is not None:
            image = resize_with_pad(
                image,
                policy.config.resize_imgs_with_padding[1],
                policy.config.resize_imgs_with_padding[0],
                pad_value=0,
            )
        prepared.append(image * 2 - 1)
        masks.append(torch.ones(image.shape[0], dtype=torch.bool, device=image.device))
    return prepared, masks


def save_entity_checkpoint(
    path: Path,
    policy: SmolVLAPolicy,
    entity_config: EntityModelConfig,
    source_checkpoint: str,
    normalization: dict[str, list[float]],
    *,
    exist_ok: bool = False,
) -> None:
    if entity_config.current_grasp_prediction != hasattr(policy.model, "current_grasp_head"):
        raise ValueError("Current-grasp configuration and model weights disagree")
    path.mkdir(parents=True, exist_ok=exist_ok)
    temporary = path / "model.pt.tmp"
    if hasattr(policy.model, "mask_head"):  # For training only: beside the model, whose own file stays as any reader knows it.
        torch.save(policy.model.mask_head.state_dict(), path / MASK_FILE)
    torch.save({name: value for name, value in policy.state_dict().items() if not name.startswith("model.mask_head.")}, temporary)
    temporary.replace(path / "model.pt")
    config_data = asdict(entity_config)
    if not entity_config.current_grasp_prediction:
        config_data.pop("current_grasp_prediction")
    if entity_config.motion_inputs is None:
        config_data.pop("motion_inputs")
    if entity_config.image_layers is None:
        config_data.pop("image_layers")
    if entity_config.told_distance is None:
        config_data.pop("told_distance")
    for name in ("role_only_tracking", "hideable_past", "open_prefix", "seen_command"):  # Older code can read a checkpoint without them.
        if not config_data[name]:
            config_data.pop(name)
    (path / "entity_config.json").write_text(json.dumps(config_data, indent=2))
    (path / "metadata.json").write_text(json.dumps({
        "source_checkpoint": portable_base(source_checkpoint),
        "normalization": normalization,
        "actions": "offsets from the last applied command" if "offset_std" in normalization else "absolute joint targets",
        "action_expert_dtype": str(next(
            policy.model.vlm_with_expert.lm_expert.parameters()
        ).dtype).removeprefix("torch."),
    }, indent=2))


def portable_base(source: str | Path) -> str:
    """How a checkpoint names its base model: a Hub snapshot as ``owner/name@revision``, whatever folder holds it."""
    found = re.search(r"models--([^/]+?)--([^/]+)/snapshots/([0-9a-f]{40})/?$", str(source))
    return f"{found[1]}/{found[2]}@{found[3]}" if found else str(source)


def base_model(source: str | Path) -> str:
    """Where that base model is now: in this machine's Hub cache, which ``HF_HOME`` places.

    Older checkpoints recorded the absolute path of the snapshot, which ends when the data move; it is read the same way.
    """
    found = re.fullmatch(r"([\w.-]+)/([\w.-]+)@([0-9a-f]{40})", portable_base(source))
    if not found:
        return str(source)
    from huggingface_hub import constants, snapshot_download

    folder = Path(constants.HF_HUB_CACHE) / f"models--{found[1]}--{found[2]}" / "snapshots" / found[3]
    return str(folder) if folder.is_dir() else snapshot_download(f"{found[1]}/{found[2]}", revision=found[3])


def load_smolvla(pretrained: str | Path) -> SmolVLAPolicy:
    """Load a SmolVLA checkpoint; the only place that does.

    A SmolVLA checkpoint already holds every vision-language tensor, so the SmolVLM2
    weights are never read. SmolVLM2 supplies only its config, tokenizer and processor.
    """
    pretrained = base_model(pretrained)
    config = SmolVLAConfig.from_pretrained(pretrained)
    config.load_vlm_weights = False
    policy = SmolVLAPolicy.from_pretrained(pretrained, config=config, strict=True)
    # A config-only backbone is built in float32; the stored format is bfloat16.
    for parameter in policy.model.vlm_with_expert.vlm.parameters():
        parameter.data = parameter.data.to(torch.bfloat16)
    return policy


def load_entity_checkpoint(
    path: Path, device: str, *, full_state: bool = False,
) -> tuple[SmolVLAPolicy, EntityModelConfig, dict]:
    metadata = json.loads((path / "metadata.json").read_text())
    entity_config = EntityModelConfig(**json.loads((path / "entity_config.json").read_text()))
    if full_state:
        config = SmolVLAConfig.from_pretrained(base_model(metadata["source_checkpoint"]))
        config.device = device
        config.load_vlm_weights = False
        policy = SmolVLAPolicy(config)
    else:
        policy = load_smolvla(metadata["source_checkpoint"])
    attach_entity_modules(policy, entity_config)
    if "action_expert_dtype" in metadata:
        dtypes = {
            "float32": torch.float32, "bfloat16": torch.bfloat16,
            "float16": torch.float16, "float64": torch.float64,
        }
        name = metadata["action_expert_dtype"]
        if name not in dtypes:
            raise ValueError(f"Unsupported checkpoint action expert dtype: {name}")
        policy.model.vlm_with_expert.lm_expert.to(dtype=dtypes[name])
    source_state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    target_state = policy.state_dict()
    if (entity_config.told_distance is not None) != ("model.told_distance_proj.weight" in source_state):
        raise ValueError("Settings and weights disagree about the told distance")
    grasp_keys = {"model.current_grasp_head.weight", "model.current_grasp_head.bias"}
    if entity_config.current_grasp_prediction:
        if any(key not in source_state or source_state[key].shape != target_state[key].shape
               for key in grasp_keys):
            raise ValueError("Enabled current-grasp checkpoint lacks compatible trained head weights")
    elif grasp_keys & source_state.keys():
        raise ValueError("Current-grasp checkpoint weights require the matching entity configuration")
    if source_state.keys() == target_state.keys() and all(
        key in source_state and source_state[key].shape == value.shape
        for key, value in target_state.items()
    ):
        if full_state:
            # Config-only backbones may default to BF16, rounding trained FP32 updates.
            # Convert storage before copying, preserving tied parameter identities.
            for name, tensor in list(policy.named_parameters()) + list(policy.named_buffers()):
                if name in source_state and tensor.dtype != source_state[name].dtype:
                    tensor.data = tensor.data.to(dtype=source_state[name].dtype)
        policy.load_state_dict(source_state)
    else:
        if full_state:
            raise ValueError("Full-state checkpoint requires every model tensor with matching shape")
        migrated = {
            key: (
                source_state[key]
                if key in source_state and source_state[key].shape == value.shape
                else value.clone()
            )
            for key, value in target_state.items()
        }
        numeric_key = "model.entity_numeric_proj.0.weight"
        if numeric_key in source_state and source_state[numeric_key].shape[1] == 8:
            migrated[numeric_key][:, :8] = source_state[numeric_key]
            migrated[numeric_key][:, 8:] = 0
        elif numeric_key in source_state and source_state[numeric_key].shape[1] == 7:
            migrated[numeric_key][:, :2] = source_state[numeric_key][:, :2]
            migrated[numeric_key][:, 2] = (
                source_state[numeric_key][:, 2] + source_state[numeric_key][:, 3]
            )
            migrated[numeric_key][:, 3:5] = 0
            migrated[numeric_key][:, 5:8] = source_state[numeric_key][:, 4:7]
            migrated[numeric_key][:, 8:] = 0
        interaction_key = "model.tracking_head.0.weight"
        if (
            interaction_key in source_state
            and source_state[interaction_key].shape[1] * 2
            == migrated[interaction_key].shape[1]
        ):
            hidden = source_state[interaction_key].shape[1]
            migrated[interaction_key][:, :hidden] = source_state[interaction_key]
            migrated[interaction_key][:, hidden:] = source_state[interaction_key]
        output_weight_key = "model.tracking_head.2.weight"
        output_bias_key = "model.tracking_head.2.bias"
        if (
            output_weight_key in source_state
            and source_state[output_weight_key].shape[0] == 6
            and migrated[output_weight_key].shape[0] >= 7
        ):
            migrated[output_weight_key][:2] = source_state[output_weight_key][:2]
            migrated[output_weight_key][2] = source_state[output_weight_key][2:4].mean(dim=0)
            migrated[output_weight_key][3:5] = 0
            migrated[output_weight_key][5:7] = source_state[output_weight_key][4:]
            migrated[output_bias_key][:2] = source_state[output_bias_key][:2]
            migrated[output_bias_key][2] = source_state[output_bias_key][2:4].mean()
            migrated[output_bias_key][3:5] = 0
            migrated[output_bias_key][5:7] = source_state[output_bias_key][4:]
            migrated[output_weight_key][7:] = 0
            migrated[output_bias_key][7:] = 0
        elif (
            output_weight_key in source_state
            and source_state[output_weight_key].shape[0] == 7
            and migrated[output_weight_key].shape[0] == 9
        ):
            migrated[output_weight_key][:7] = source_state[output_weight_key]
            migrated[output_bias_key][:7] = source_state[output_bias_key]
            migrated[output_weight_key][7:] = 0
            migrated[output_bias_key][7:] = 0
        policy.load_state_dict(migrated)
    return policy.to(device).eval(), entity_config, metadata["normalization"]


def pad_actions(actions: Tensor, max_action_dim: int) -> Tensor:
    return pad_vector(actions, max_action_dim)
