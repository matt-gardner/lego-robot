"""The box loss reaches the base model without a short cut, and the arm can be hidden from it; both change nothing when off."""
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('lerobot')

from lego_data_fixture import lego_data  # noqa: E402,F401
from so101.control_model import modeling_entity_smolvla as modeling  # noqa: E402
from test_corrections import correct, main_view  # noqa: E402
from so101.control_model.rolling_resident import Snapshot  # noqa: E402
from so101.corrections import CorrectionWindows, Prefetched, publish_corrections  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class Text(torch.nn.Module):
    expert_hidden_size = 8

    def __init__(self):
        super().__init__()
        self.config = type('C', (), dict(text_config=type('T', (), dict(hidden_size=16))()))()
        self.words = torch.nn.Embedding(50, 16)

    def embed_language_tokens(self, tokens):
        return self.words(tokens)


def model(monkeypatch, **parts):
    monkeypatch.setattr(modeling.VLAFlowMatching, 'embed_prefix', lambda self, images, masks, tokens, token_masks, state: (
        torch.cat((torch.ones(len(state), 3, 16), self.state_proj(state)[:, None]), 1), torch.ones(len(state), 4, dtype=torch.bool), torch.tensor([[False] * 3 + [True]])))
    torch.manual_seed(0)
    made = object.__new__(modeling.EntityVLAFlowMatching)
    torch.nn.Module.__init__(made)
    made.vlm_with_expert, made.state_proj, made.prefix_length = Text(), torch.nn.Linear(6, 16), -1
    made.init_entity_modules(modeling.EntityModelConfig(box_sights=True, **parts))
    return made


def inputs(seed=0, n=3):
    draw = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.rand(*shape, generator=draw)  # noqa: E731
    roles = torch.arange(n * 4 * 8).reshape(n, 4, 8) % 50
    return dict(images=[], image_masks=[], language_tokens=None, language_masks=None, state=rand(n, 6), history_state=rand(n, 4, 6), history_action=rand(n, 4, 6),
                role_tokens=roles, role_attention_mask=torch.ones(n, 4, 8), boxes=rand(n, 4, 9) + .1, visibility=torch.ones(n, 4), depth_m=torch.zeros(n, 4), depth_known=torch.zeros(n, 4),
                camera_position=torch.zeros(n, 4, 3), entity_mask=torch.ones(n, 4, dtype=torch.bool))


def test_the_share_scales_only_the_gradient_into_the_base_model(monkeypatch):
    made, found = model(monkeypatch), {}
    entity = torch.randn(2, 4, 16)
    for share in (0., .4, 1.):
        made.box_to_base = share
        features = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(1), requires_grad=True)
        made.zero_grad()
        box, *_ = made._tracking_predictions(features, entity, detach_features=True)
        box.square().sum().backward()
        found[share] = box.detach(), features.grad, made.tracking_head[0].weight.grad.clone()
    assert found[0.][1] is None
    torch.testing.assert_close(found[.4][1], .4 * found[1.][1])
    for share in (.4, 1.):
        torch.testing.assert_close(found[share][0], found[0.][0], rtol=0, atol=0)
        torch.testing.assert_close(found[share][2], found[0.][2])


def test_the_predictor_is_told_which_piece_but_not_where(monkeypatch):
    one, two = inputs(), dict(inputs(), boxes=inputs(9)['boxes'])
    for only in (False, True):
        made = model(monkeypatch, role_only_tracking=only)
        (prefix, _, _, told), (other, _, _, again) = made._prefix_with_entities(**one), made._prefix_with_entities(**two)
        assert not torch.equal(prefix, other)  # The transformer sees the box either way.
        assert torch.equal(told, again) == only
    assert not torch.equal(told[:, 0], told[:, 1]) and not told.requires_grad


def test_a_hidden_arm_leaves_no_trace_and_the_others_stay_the_same(monkeypatch):
    made = model(monkeypatch, hideable_arm=True)
    one, two = inputs(), dict(inputs(), **{name: inputs(9)[name] for name in ('state', 'history_state', 'history_action')})
    hide = torch.tensor([True, False, True])
    plain, hidden, moved = made._prefix_with_entities(**one)[0], made._prefix_with_entities(**one, hide_arm=hide)[0], made._prefix_with_entities(**two, hide_arm=hide)[0]
    assert torch.equal(hidden[hide], moved[hide]) and torch.equal(hidden[1], plain[1]) and not torch.equal(hidden[1], moved[1])
    changed = (hidden[0] != plain[0]).any(-1).nonzero().flatten().tolist()
    assert changed == [3, 4, 5, 6, 7]  # Position and four frames of history; pictures, text and boxes stay.
    hidden.sum().backward()
    assert made.hidden_arm.weight.grad.abs().sum(1).gt(0).all()
    with pytest.raises(ValueError, match='no markers'):
        model(monkeypatch)._prefix_with_entities(**one, hide_arm=hide)


def test_a_saved_state_continues_with_the_new_parts(monkeypatch):
    from stage_rolling_continuation import add_model_parts

    old = torch.nn.ModuleDict({'model': model(monkeypatch)})
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    sum((p ** 2).sum() for p in old.parameters()).backward()
    optimizer.step()
    state = dict(step=1, model={k: v.detach().clone() for k, v in old.named_parameters()}, optimizer=optimizer.state_dict(), log=dict(run_config={}))
    kept = {k: v.clone() for k, v in state['model'].items()}
    add_model_parts(state, role_only=True, hideable_arm=True)
    assert state['log']['model_parts'] == dict(role_only_tracking=True, hideable_arm=True)
    new = torch.nn.ModuleDict({'model': model(monkeypatch, role_only_tracking=True, hideable_arm=True)})
    assert list(state['model']) == [k for k, _ in new.named_parameters()]  # The optimizer goes by this order.
    new.load_state_dict(state['model'])
    assert all(torch.equal(state['model'][k], v) for k, v in kept.items())
    assert {int(slot['step']) for i, slot in state['optimizer']['state'].items()} == {1}
    again = torch.optim.AdamW(new.parameters(), lr=1e-3)
    again.load_state_dict(state['optimizer'])
    before = new['model'].hidden_arm.weight.detach().clone()
    new['model'].hidden_arm.weight.sum().backward()
    again.step()
    assert 0 < (new['model'].hidden_arm.weight - before).abs().max() < .02


def test_older_code_can_read_a_checkpoint_without_the_new_parts(tmp_path, monkeypatch):
    import json

    for parts, expected in (({}, set()), (dict(hideable_arm=True), {'hideable_arm'})):
        config = modeling.EntityModelConfig(**parts)
        policy = type('P', (), dict(model=type('M', (), dict(vlm_with_expert=type('V', (), dict(lm_expert=torch.nn.Linear(1, 1)))()))(), state_dict=lambda self: {}))()
        modeling.save_entity_checkpoint(tmp_path, policy, config, 'x', {}, exist_ok=True)
        saved = json.loads((tmp_path / 'entity_config.json').read_text())
        assert {'role_only_tracking', 'hideable_arm'} & saved.keys() == expected and asdict(modeling.EntityModelConfig(**saved)) == asdict(config)


def moments(lego_data):
    main = main_view(lego_data)
    for name, attempt, decision, extra in (('a0', 'p001a', 0, {}), ('a3', 'p001a', 3, {}), ('b4', 'p002a', 4, dict(moment='hovering'))):
        correct(lego_data, name, attempt, decision, entry=extra)
    publish_corrections(lego_data.root / 'corrections/first', main)
    return Snapshot(lego_data.root / 'corrections/first/sft')


def test_moments_get_their_shares(lego_data):  # noqa: F811
    windows, count = CorrectionWindows(moments(lego_data), seed=1), {}
    for key in (key for _ in range(500) for key in windows.draw(2)):
        count[windows.where[key]] = count.get(windows.where[key], 0) + 1
    # .15, .3 and .4 of what these three make up together.
    np.testing.assert_allclose([count[name] / 1000 for name in ('early', 'late', 'hovering')], np.array([.15, .3, .4]) / .85, atol=.05)


def test_a_continued_run_gets_the_batches_it_has_not_had(lego_data):  # noqa: F811
    snapshot = moments(lego_data)

    class Batches:
        def __init__(self, seed):
            self.windows, self.drawn = CorrectionWindows(snapshot, seed), {}

        def batch(self, count):
            return self.windows.draw(count)

        def close(self):
            pass

    one = Prefetched(Batches(4), 4)
    first = [one.next() for _ in range(3)]
    state = one.state
    after = [one.next() for _ in range(3)]
    one.close()
    two = Prefetched(Batches(99), 4, state)
    assert [two.next() for _ in range(3)] == after != first
    two.close()
    other = Prefetched(Batches(99), 4, dict(state, pin='0' * 64))  # New corrections were added: a new order, no error.
    assert len(other.next()) == 4
    other.close()
