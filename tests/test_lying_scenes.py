"""How scenes that differ only in how the piece lies are taught: mostly from nearly pure noise, the roll weighted, and the action part's look at the other inputs learning faster."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from test_seen_command import outputs_and_batch  # noqa: E402

from so101.control_model.blind_grasps import ROLL  # noqa: E402
from so101.corrections import CorrectionBatches  # noqa: E402
from so101.train_entity_sim import noisier, picture_side, step_apart, supervised_loss_normalizers, supervised_loss_terms  # noqa: E402


def test_only_the_named_share_of_the_named_windows_moves_to_the_noisy_end():
    torch.manual_seed(1)
    times = torch.rand(4000) * .5
    share = torch.tensor([0., .75, 1., 0.]).repeat(1000)
    moved = noisier(times, share)
    changed = moved != times
    assert not changed[share == 0].any() and changed[share == 1].all() and .7 < changed[share == .75].float().mean() < .8
    assert moved[changed].min() >= .8 and moved[changed].max() <= .999 and moved.dtype == times.dtype


def test_the_roll_counts_more_until_the_jaws_close_and_nothing_else_changes():
    outputs, batch = outputs_and_batch()
    used, terms = torch.ones(6, 2, dtype=torch.bool), (.02, .8, 1., 0., .1)
    loss = lambda batch: supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=terms)
    weight = torch.ones(6, 50)
    plain, same = loss(batch), loss(dict(batch, roll_weight=weight))
    assert all(float(plain[name]) == float(same[name]) for name in plain)
    weight[2, :20] = 5.
    more = loss(dict(batch, roll_weight=weight))
    extra = 4 * outputs[0][2, :20, ROLL].sum() / (6 * 50 * 6)
    assert float(more['action_loss'] - plain['action_loss']) == pytest.approx(float(extra), rel=1e-4)
    from so101.control_model.mask_head import picture_weights
    heavy = dict(batch, roll_weight=weight)
    total = dict(supervised_loss_normalizers(heavy, used, 'cpu'), pictures=picture_weights(batch['target_mask'], 0.).sum())
    parts = [supervised_loss_terms(tuple(o if o is None else o[a:a + 2] for o in outputs), {k: v[a:a + 2] for k, v in heavy.items()}, used[a:a + 2], 'cpu', 1., 1., .1, total, terms) for a in (0, 2, 4)]
    assert float(sum(part['action_loss'] for part in parts)) == pytest.approx(float(more['action_loss']), rel=1e-4)


def test_the_whole_arm_can_count_more_in_some_rows():
    outputs, batch = outputs_and_batch()
    used, terms = torch.ones(6, 2, dtype=torch.bool), (.02, .8, 1., 0., .1)
    loss = lambda batch: float(supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=terms)['action_loss'])
    weight = torch.ones(6, 50)
    assert loss(dict(batch, arm_weight=weight)) == loss(batch)
    weight[1, :10] = 3.
    assert loss(dict(batch, arm_weight=weight)) - loss(batch) == pytest.approx(float(2 * outputs[0][1, :10, :5].sum() / (6 * 50 * 6)), rel=1e-4)


def test_a_batch_names_its_scenes_and_the_steps_until_the_jaws_close():
    batches = object.__new__(CorrectionBatches)
    keys = [f'single{i}' for i in range(4)] + ['a stay', 'a turn', 'b stay', 'b turn']
    batches.windows = SimpleNamespace(draw=lambda count: list(keys), command=dict.fromkeys(keys, 'grasp'), where=dict.fromkeys(keys, 'late'), state_of={key: f'turned {key[0]}' for key in keys[4:]}, more=dict(sets=['turns'], count=2, lies=2, noisy=.75, roll=5.))
    batches.packets = lambda keys: [dict(sample=dict(images=torch.zeros(1, 3, 2, 2, dtype=torch.uint8), actions=torch.zeros(50, 6))) for _ in keys]
    batches.closes = lambda key: 10 if 'stay' in key else 50
    batch = batches.batch(8)
    assert batch['noisy'].tolist() == [0.] * 4 + [.75] * 4 and batch['noise_of'].tolist() == [0, 1, 2, 3, 4, 4, 6, 6]
    assert (batch['roll_weight'][:4] == 1).all() and batch['roll_weight'][4].tolist() == [5.] * 11 + [1.] * 39 and (batch['roll_weight'][5] == 5).all()
    batches.windows.more = dict(sets=['turns'], count=2, lies=2)
    assert not {'noisy', 'roll_weight'} & set(batches.batch(8))


def test_some_weights_learn_faster_and_the_saved_order_stays():
    def made():
        torch.manual_seed(0)
        return [torch.nn.Parameter(torch.randn(3)) for _ in range(4)]
    ours, plain, fast = made(), made(), made()
    optimizers = [torch.optim.AdamW(ours, lr=1e-3), torch.optim.AdamW(plain, lr=1e-3), torch.optim.AdamW(fast, lr=5e-3)]
    for step in range(3):
        for parameters in (ours, plain, fast):
            for k, p in enumerate(parameters):
                p.grad = torch.full((3,), float(k + 1 + step))
        step_apart(optimizers[0], [ours[1], ours[3]], 5)
        [optimizer.step() for optimizer in optimizers[1:]]
    for k in range(4):
        assert torch.equal(ours[k], (fast if k % 2 else plain)[k])
    assert len(optimizers[0].param_groups) == 1 and optimizers[0].param_groups[0]['lr'] == 1e-3 and optimizers[0].state_dict()['param_groups'] == optimizers[1].state_dict()['param_groups']
    with pytest.raises(ValueError, match='does not hold'):
        step_apart(optimizers[0], [torch.nn.Parameter(torch.zeros(1))], 5)


def test_the_picture_side_are_the_layers_that_look_only_at_the_other_inputs():
    layer = lambda: SimpleNamespace(self_attn=SimpleNamespace(**{name: torch.nn.Linear(2, 2, bias=False) for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}))
    layers = [layer() for _ in range(4)]
    policy = SimpleNamespace(model=SimpleNamespace(vlm_with_expert=SimpleNamespace(self_attn_every_n_layers=2, lm_expert=SimpleNamespace(layers=layers))))
    found = picture_side(policy)
    assert len(found) == 6 and found[0] is layers[1].self_attn.q_proj.weight and all(p is not layers[1].self_attn.o_proj.weight for p in found)
