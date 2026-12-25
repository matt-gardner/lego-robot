"""The box loss reaches the base model without a short cut, and the arm's past can be hidden from it; both change nothing when off."""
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


def test_only_the_older_frames_are_hidden_and_the_other_windows_stay_the_same(monkeypatch):
    made = model(monkeypatch, hideable_past=True)
    one, two = inputs(), inputs()
    for name in ('history_state', 'history_action'):
        two[name][:, :-1] = inputs(9)[name][:, :-1]  # The same present, another past.
    hide = torch.tensor([True, False, True])
    plain, hidden, moved = made._prefix_with_entities(**one)[0], made._prefix_with_entities(**one, hide_past=hide)[0], made._prefix_with_entities(**two, hide_past=hide)[0]
    assert torch.equal(hidden[hide], moved[hide]) and torch.equal(hidden[1], plain[1]) and not torch.equal(hidden[1], moved[1])
    # Three pictures' tokens, the position, four frames of history, four boxes.
    assert (hidden[0] != plain[0]).any(-1).nonzero().flatten().tolist() == [4, 5, 6]
    hidden.sum().backward()
    assert made.hidden_past.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match='a marker'):
        model(monkeypatch)._prefix_with_entities(**one, hide_past=hide)


def test_a_saved_state_continues_with_the_new_parts(monkeypatch):
    from stage_rolling_continuation import add_model_parts

    old = torch.nn.ModuleDict({'model': model(monkeypatch)})
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    sum((p ** 2).sum() for p in old.parameters()).backward()
    optimizer.step()
    state = dict(step=1, model={k: v.detach().clone() for k, v in old.named_parameters()}, optimizer=optimizer.state_dict(), log=dict(run_config={}))
    kept = {k: v.clone() for k, v in state['model'].items()}
    add_model_parts(state, role_only=True, hideable_past=True)
    assert state['log']['model_parts'] == dict(role_only_tracking=True, hideable_past=True)
    new = torch.nn.ModuleDict({'model': model(monkeypatch, role_only_tracking=True, hideable_past=True)})
    assert list(state['model']) == [k for k, _ in new.named_parameters()]  # The optimizer goes by this order.
    new.load_state_dict(state['model'])
    assert all(torch.equal(state['model'][k], v) for k, v in kept.items())
    assert {int(slot['step']) for i, slot in state['optimizer']['state'].items()} == {1}
    again = torch.optim.AdamW(new.parameters(), lr=1e-3)
    again.load_state_dict(state['optimizer'])
    before = new['model'].hidden_past.weight.detach().clone()
    new['model'].hidden_past.weight.sum().backward()
    again.step()
    assert 0 < (new['model'].hidden_past.weight - before).abs().max() < .02


def test_older_code_can_read_a_checkpoint_without_the_new_parts(tmp_path, monkeypatch):
    import json

    for parts, expected in (({}, set()), (dict(hideable_past=True), {'hideable_past'})):
        config = modeling.EntityModelConfig(**parts)
        policy = type('P', (), dict(model=type('M', (), dict(vlm_with_expert=type('V', (), dict(lm_expert=torch.nn.Linear(1, 1)))()))(), state_dict=lambda self: {}))()
        modeling.save_entity_checkpoint(tmp_path, policy, config, 'x', {}, exist_ok=True)
        saved = json.loads((tmp_path / 'entity_config.json').read_text())
        assert {'role_only_tracking', 'hideable_past'} & saved.keys() == expected and asdict(modeling.EntityModelConfig(**saved)) == asdict(config)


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


def test_places_near_the_goal_get_a_quarter_and_the_rest_keeps_its_split():
    from so101.corrections import MOMENTS, shares_of

    place, grasp = shares_of('place'), shares_of('grasp')
    assert grasp == MOMENTS and np.isclose(sum(place.values()), 1)
    np.testing.assert_allclose([place['near goal'], place['set down beside'], place['hovering']], [1 / 6, 1 / 12, .3])


def test_closing_can_be_drawn_more_often_and_the_other_moments_keep_their_proportions():
    from so101.corrections import MOMENTS, shares_of

    grasp, place = shares_of('grasp', .4), shares_of('place', .4)
    assert np.isclose(sum(grasp.values()), 1) and np.isclose(sum(place.values()), 1)
    assert grasp['close and lift'] == .4 and np.isclose(grasp['hovering'] / grasp['late'], MOMENTS['hovering'] / MOMENTS['late'])
    np.testing.assert_allclose([place['near goal'], place['close and lift']], [1 / 6, .3])
    assert shares_of('grasp', MOMENTS['close and lift']) == pytest.approx(MOMENTS)
    with pytest.raises(ValueError):
        shares_of('grasp', 1.)


@pytest.mark.parametrize('beside, up, lifted, expected', [
    (.02, .05, True, 'near goal'), (.05, .05, True, None), (.02, 0., True, 'set down beside'), (.005, 0., True, None), (.02, 0., False, None),
])
def test_where_the_piece_is_tells_the_moment_of_a_place(monkeypatch, beside, up, lifted, expected):
    from types import SimpleNamespace

    from so101 import arm_planner, corrections

    monkeypatch.setattr(arm_planner, 'surface_points', lambda raw: np.array([[-.01, -.01, 0.], [.01, .01, .02]]))
    poses = np.zeros((3, 1, 7))
    poses[..., 3], poses[..., 2] = 1., arm_planner.TABLE_Z
    poses[1, 0, 2] += .05 * lifted
    poses[2, 0, :3] = .2 + beside, 0., arm_planner.TABLE_Z + up

    class Place(dict):
        command, pile = dict(phrase='place', target_index=0, goal_xy=[.2, 0.]), SimpleNamespace(part_bytes=[b''])
    monkeypatch.setattr(corrections, 'decision_frame', lambda t: 2)
    assert corrections.moment_near_goal(Place(body_poses_xyz_wxyz=poses)) == expected
    Place.command = dict(Place.command, phrase='grasp')
    assert corrections.moment_near_goal(Place(body_poses_xyz_wxyz=poses)) is None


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


def test_targets_of_one_state_come_together_with_the_same_noise(lego_data):  # noqa: F811
    from so101.corrections import CorrectionBatches

    main = main_view(lego_data)
    for i in range(6):
        correct(lego_data, f'g{i}', 'state-1', 2, state='s', entry=dict(same_state=dict(id='state-1')))
    correct(lego_data, 'alone', 'p009a', 2)
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    windows, together = CorrectionWindows(snapshot, seed=2, at_decision=1., groups=1), 0
    for _ in range(30):
        keys = windows.draw(8)
        assert len(set(keys)) == 8
        sizes = [sum(windows.state_of.get(key) == state for key in keys) for state in windows.states]
        together += sizes[0] >= 4
    assert together > 20 and not skipped
    batches = object.__new__(CorrectionBatches)
    batches.windows, batches.packets = windows, lambda keys: [dict(sample=dict(images=torch.zeros(1, 2, 2, 3, dtype=torch.uint8))) for _ in keys]
    keys = []
    draw, windows.draw = windows.draw, lambda count: keys.extend(draw(count)) or keys
    noise_of = batches.batch(8)['noise_of'].tolist()
    for i, key in enumerate(keys):
        assert keys[noise_of[i]] == key or windows.state_of[keys[noise_of[i]]] == windows.state_of[key]
    assert len(set(noise_of)) < 8


def test_a_state_that_is_not_the_same_is_refused(lego_data):  # noqa: F811
    main = main_view(lego_data)
    correct(lego_data, 'one', 'state-1', 2, state='s', entry=dict(same_state=dict(id='state-1')))
    folder = correct(lego_data, 'two', 'state-1', 2, state='s', entry=dict(same_state=dict(id='state-1')), nudge=1e-9)
    _, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    assert list(skipped.values()) == ['its beginning differs from the others of the same state'], folder


@pytest.mark.parametrize('entry,reason', [(dict(use='evaluation only'), 'kept for evaluation only'), (dict(weights=None), 'names no weights')])
def test_what_is_not_for_training_stays_out(lego_data, entry, reason):  # noqa: F811
    main = main_view(lego_data)
    correct(lego_data, 'good', 'p001a', 2, entry=dict(weights=None, source_state='recording'))
    correct(lego_data, 'other', 'p002a', 2, entry=entry)
    view, skipped = publish_corrections(lego_data.root / 'corrections/first', main)
    assert len(view.report['recordings']) == 1 and reason in next(iter(skipped.values()))


def test_a_batch_has_its_groups_and_every_command_its_share(lego_data, monkeypatch):  # noqa: F811
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)  # These pieces have no shape.
    main = main_view(lego_data)
    for phrase in ('grasp', 'place', 'view'):
        for state in range(3):
            for target in range(3):
                command = dict(phrase=phrase, target_index=1, goal_xy=[.2, 0.] if phrase == 'place' else None, **(dict(goal_point='resting box centre') if phrase == 'place' else {}))
                correct(lego_data, f'{phrase}{state}{target}', f'{phrase}{state}', 3, state=f'{phrase}{state}', entry=dict(same_state=dict(id=f'{phrase}{state}')), command=command)
    correct(lego_data, 'alone', 'x', 3)
    publish_corrections(lego_data.root / 'corrections/first', main)
    windows, commands = CorrectionWindows(Snapshot(lego_data.root / 'corrections/first/sft'), seed=1, groups=2), []
    for _ in range(300):
        keys = windows.draw(16)
        sizes = [sum(windows.state_of.get(key) == state for key in keys) for state in windows.states]
        assert len(set(keys)) == 16 and sum(size == 3 for size in sizes) >= 2
        commands += [windows.command[key] for key in keys]
    np.testing.assert_allclose([commands.count(name) / len(commands) for name in ('grasp', 'place', 'view')], np.array([.5, .2, .1]) / .8, atol=.06)
    snapshot = Snapshot(lego_data.root / 'corrections/first/sft')
    entries = snapshot.view.report['corrections']

    def at_decision(share):
        windows = CorrectionWindows(snapshot, seed=1, at_decision=share)
        keys = [key for _ in range(200) for key in windows.draw(4)]
        return np.mean([int(key.rsplit(':', 1)[1]) == entries[snapshot.segments[snapshot.data[key][2]][0]['recording_id']]['decision_frame'] for key in keys])
    # Not quite 0 and 1: a window is never drawn twice in a batch, and this set is small.
    assert at_decision(1.) > .9 and at_decision(0.) < .1 and abs(at_decision(.8) - .8) < .1
