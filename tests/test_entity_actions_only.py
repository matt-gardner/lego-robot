"""Skipping unused post-action tracking must not change action computation/default API."""
from types import SimpleNamespace

import pytest
import torch

from so101.control_model.modeling_entity_smolvla import EntityVLAFlowMatching


def fixture_model():
    calls = {"prefix": 0, "transformer": 0, "denoise": 0, "tracking": 0}
    prefix = torch.ones(1, 3, 4)
    pad = torch.ones(1, 3, dtype=torch.bool)
    attention = torch.zeros(1, 3, dtype=torch.bool)
    entities = torch.ones(1, 1, 4)
    def make_prefix(*args):
        calls["prefix"] += 1
        return prefix, pad, attention, entities
    def forward(**kwargs):
        calls["transformer"] += 1
        return (None, torch.ones(1, 2, 4)), SimpleNamespace()
    def denoise(**kwargs):
        calls["denoise"] += 1
        return torch.full_like(kwargs["x_t"], .25)
    def suffix(actions, time):
        return actions, torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    def tracking(*args):
        calls["tracking"] += 1
        return torch.ones(1, 2, 1, 5), torch.ones(1, 2, 1), torch.ones(1, 2, 1)
    model = SimpleNamespace(config=SimpleNamespace(chunk_size=2, max_action_dim=6, num_steps=2, use_cache=True),
                            _prefix_with_entities=make_prefix, vlm_with_expert=SimpleNamespace(forward=forward),
                            _denoise_step_entity=denoise, embed_suffix=suffix, _tracking_predictions=tracking,
                            sample_noise=lambda shape, device: torch.zeros(shape, device=device))
    inputs = [None]*15; inputs[4] = torch.zeros(1, 6)
    return model, calls, inputs


def test_actions_only_exact_actions_same_steps_but_no_unused_tracking_pass():
    model, calls, inputs = fixture_model()
    noise = torch.ones(1, 2, 6)
    reference = EntityVLAFlowMatching.sample_actions_entity(model, *inputs, noise=noise)
    assert calls == {"prefix": 1, "transformer": 2, "denoise": 2, "tracking": 1}
    candidate = EntityVLAFlowMatching.sample_actions_entity(model, *inputs, noise=noise, return_tracking=False)
    assert calls == {"prefix": 2, "transformer": 3, "denoise": 4, "tracking": 1}
    torch.testing.assert_close(reference[0], candidate[0], rtol=0, atol=0)
    assert all(value is not None for value in reference)
    assert candidate[1:] == (None, None, None)
    torch.testing.assert_close(noise, torch.ones_like(noise), rtol=0, atol=0)


def test_default_still_returns_full_tracking_and_flag_requires_boolean():
    model, calls, inputs = fixture_model()
    values = EntityVLAFlowMatching.sample_actions_entity(model, *inputs)
    assert len(values) == 4 and calls["tracking"] == 1
    for invalid in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="boolean"):
            EntityVLAFlowMatching.sample_actions_entity(model, *inputs, return_tracking=invalid)
