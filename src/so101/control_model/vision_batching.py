"""Opt-in actor-only same-call image batching, never a cross-observation cache.

This isolated serial-inference adapter leaves the original prefix assembly,
image order, masks and model weights unchanged. It temporarily supplies slices
of ONE batched encoder invocation to the existing per-image assembly calls.
Not a general concurrent-model API; no SFT/training-mode use is permitted.
"""
from __future__ import annotations

from unittest.mock import patch

import torch


def batched_history_prefix(original_prefix, vision_model, *values, statistics=None, **kwargs):
    if torch.is_grad_enabled() or vision_model.training:
        raise ValueError("History vision batching is actor-only eval/no-grad, not an SFT behavior change")
    images = values[0]
    if not images or any(image.ndim != 4 for image in images):
        raise ValueError("Expected actual BCHW history image tensors")
    first = images[0]
    if any(image.shape != first.shape or image.dtype != first.dtype or image.device != first.device or image.stride() != first.stride() for image in images):
        raise ValueError("Same-call vision batching requires matching shapes/dtypes/devices/strides")
    batch = first.shape[0]
    if batch <= 0:
        raise ValueError("Empty actor image batch")
    original_embed = vision_model.embed_image
    combined = torch.cat(images, dim=0)
    if first.is_contiguous(memory_format=torch.channels_last):
        combined = combined.contiguous(memory_format=torch.channels_last)
    features = original_embed(combined)
    if features.shape[0] != batch*len(images):
        raise ValueError("Vision encoder did not preserve the batched image population")
    chunks = features.split(batch, dim=0)
    position = 0
    def supplied(image):
        nonlocal position
        if position >= len(images) or image is not images[position]:
            raise ValueError("Original prefix changed history order/identity; refuse mismatched features")
        result = chunks[position]
        position += 1
        return result
    # This serial call owns the adapter. Nothing survives the prefix assembly;
    # the original callable is restored even if assembly raises.
    with patch.object(vision_model, "embed_image", supplied):
        result = original_prefix(*values, **kwargs)
    if position != len(images):
        raise ValueError("Original prefix did not consume every actual history image")
    if statistics is not None:
        statistics.update(history_images=len(images), actor_batch=batch, vision_encoder_invocations=1,
                          encoded_rows=batch*len(images), input_shape=list(first.shape),
                          feature_shape=list(features.shape), image_order_preserved=True,
                          input_stride=list(first.stride()), combined_stride=list(combined.stride()),
                          input_channels_last=first.is_contiguous(memory_format=torch.channels_last),
                          combined_channels_last=combined.is_contiguous(memory_format=torch.channels_last),
                          lifetime="one prefix call only; no cross-decision/optimizer-step feature reuse")
    return result
