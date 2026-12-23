"""Scaled motion inputs: right numbers, no effect until trained, carried by weights and training states."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('lerobot')
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage_rolling_continuation import NEW_WEIGHT, add_motion_inputs
from lego_data_fixture import lego_data  # noqa: F401
from so101.control_model.modeling_entity_smolvla import EntityModelConfig, EntityVLAFlowMatching
from so101.sft_view import motion_statistics
from so101.trajectory_data import encode_joints, load_trajectory
from test_normalization import report_of

STATISTICS = dict(state_mean=[1.] * 6, state_std=[40.] * 6, action_mean=[-2.] * 6, action_std=[60.] * 6, gap_mean=[.5] * 6, gap_std=[2.] * 6, change_std=[.25] * 6)


def model(kind):
    """The history part of the policy, on a small stand-in for its language model."""
    class Text(nn.Module):
        expert_hidden_size = 8

        def __init__(self):
            super().__init__()
            self.config = type('C', (), dict(text_config=type('T', (), dict(hidden_size=16))()))()

    torch.manual_seed(0)
    made = object.__new__(EntityVLAFlowMatching)
    nn.Module.__init__(made)
    made.vlm_with_expert = Text()
    made.init_entity_modules(EntityModelConfig(motion_inputs=None if kind == 'off' else dict(STATISTICS, kind=kind)))
    return made


def embed(made, state, action, monkeypatch):
    monkeypatch.setattr(EntityVLAFlowMatching.__mro__[1], 'embed_prefix', lambda *_: (torch.zeros(2, 1, 16), torch.ones(2, 1, dtype=torch.bool), torch.zeros(1, 1, dtype=torch.bool)))
    monkeypatch.setattr(EntityVLAFlowMatching, '_entity_embeddings', lambda *_: torch.zeros(2, 4, 16))
    return made._prefix_with_entities(None, None, None, None, None, state, action, *[None] * 7, torch.ones(2, 4))[0]


def test_motion_is_given_in_its_own_spread_and_old_weights_keep_their_predictions(monkeypatch):
    joints = torch.randn(2, 4, 6, dtype=torch.float64).cumsum(1) * .2 + 30
    applied = joints + 1.5
    state, action = ((joints - 1) / 40).float(), ((applied + 2) / 60).float()
    off, both, changes = (model(kind) for kind in ('off', 'both', 'changes'))
    motion = both._motion_inputs(state, action)
    np.testing.assert_allclose(motion[..., :6].numpy(), .5, atol=1e-4)  # (1.5 - 0.5) / 2
    np.testing.assert_allclose(motion[:, 1:, 6:].numpy(), (joints.diff(dim=1) / .25).clamp(-8, 8).numpy(), atol=1e-3)
    assert not motion[:, 0, 6:].any() and not changes._motion_inputs(state, action)[..., :6].any()
    want = embed(off, state, action, monkeypatch)
    for made in (both, changes):
        assert not made.history_motion_extra.weight.any()
        made.load_state_dict({**made.state_dict(), **off.state_dict()})
        assert torch.equal(embed(made, state, action, monkeypatch), want)
        made.history_motion_extra.weight.data.normal_()
        assert not torch.allclose(embed(made, state, action, monkeypatch), want)
    assert set(both.state_dict()) - set(off.state_dict()) == {'history_motion_extra.weight'} and list(dict(both.named_parameters()))[-1] == 'history_motion_extra.weight'


def test_settings_survive_the_config_file_and_bad_ones_are_refused():
    config = EntityModelConfig(motion_inputs=dict(STATISTICS, kind='both'))
    assert EntityModelConfig(**json.loads(json.dumps(config.__dict__))) == config
    for wrong in (dict(STATISTICS), dict(STATISTICS, kind='off'), dict(STATISTICS, kind='both', gap_std=[0.] * 6)):
        with pytest.raises(ValueError):
            EntityModelConfig(motion_inputs=wrong)


def test_an_optimizer_continues_after_the_new_weight_was_added():
    old = nn.ModuleDict({'model': model('off')})
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        sum((p ** 2).sum() for p in old.parameters()).backward()
        optimizer.step()
    state = dict(step=3, model=dict(old.named_parameters()), optimizer=optimizer.state_dict(), log=dict(run_config={}))
    moments = {k: v['exp_avg'].clone() for k, v in state['optimizer']['state'].items()}
    add_motion_inputs(state, dict(STATISTICS, kind='both'))
    new = nn.ModuleDict({'model': model('both')})
    names = [name for name, _ in new.named_parameters()]
    assert names == list(state['model']) and names[-1] == NEW_WEIGHT and state['log']['run_config']['motion_inputs'] == 'both'
    again = torch.optim.AdamW(new.parameters(), lr=1e-3)
    again.load_state_dict(state['optimizer'])
    slots = again.state_dict()['state']
    assert all(int(slot['step']) == 3 for slot in slots.values()) and not slots[len(names) - 1]['exp_avg'].any()
    assert all(torch.equal(slots[k]['exp_avg'], value) for k, value in moments.items())
    with pytest.raises(ValueError):
        add_motion_inputs(state, dict(STATISTICS, kind='both'))


def test_statistics_match_the_recordings(lego_data):  # noqa: F811
    lego_data.recording('a')
    lego_data.view()
    report = report_of(lego_data)
    found = motion_statistics(report, lego_data.root / 'trajectories')
    gaps, changes = [], []
    for key in report['train_segments']:
        spec = report['segments'][key]
        saved, (low, high) = load_trajectory(lego_data.root / 'trajectories' / spec['trajectory']), spec['range']
        state = encode_joints(saved['joint_positions_rad'], saved.joint_limits)
        changes.append(np.diff(state[low:high], axis=0))
        gaps += [encode_joints(saved['applied_joint_targets_rad'][saved.observation_ticks[i] - 1], saved.joint_limits) - state[i] for i in range(low, high) if saved.observation_ticks[i]]
    np.testing.assert_allclose(found['gap_mean'], np.mean(gaps, 0), atol=1e-4)
    np.testing.assert_allclose(found['gap_std'], np.maximum(np.std(gaps, 0), .05), atol=1e-3)
    np.testing.assert_allclose(found['change_std'], np.maximum(np.sqrt(np.mean(np.concatenate(changes) ** 2, 0)), .05), atol=1e-3)
    EntityModelConfig(motion_inputs=dict(found, kind='both'))
