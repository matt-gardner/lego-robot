"""How a piece lies between the jaws is read from the box alone, says the right thing, and changes nothing until it is trained."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('lerobot')

from so101.control_model import modeling_entity_smolvla as modeling  # noqa: E402
from so101.control_model.live_amodal import sight  # noqa: E402
from test_box_to_base_and_hidden_past import inputs, model  # noqa: E402

RIG = Path(modeling.__file__).parents[1] / 'renderer_profiles/dense_arm_visual_v1.npz'


def rig():
    with np.load(RIG, allow_pickle=False) as file:
        return json.loads(file['meta'].item())


def about(axis, angle):
    x, y, z = np.eye(3)[axis]
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def seen(size, yaw, hand=0., lean=0., beside=(0., 0.), above=0.):
    """What the box says of a brick on the table, turned by ``yaw``, under a hand turned by ``hand`` and leaning."""
    camera = rig()['camera']
    turn = about(2, hand) @ about(1, lean)
    corners = np.stack(np.meshgrid(*[[-s / 2, s / 2] for s in size], indexing='ij'), -1).reshape(-1, 3) @ about(2, yaw).T
    link = -(turn @ [0., 0., -.096]) + [*beside, above]  # The grasp point is 96 mm before the gripper's origin.
    return torch.tensor(sight(corners, np.zeros(3), link + turn @ camera['pos'], turn @ camera['rot']), dtype=torch.float32)


def read(box):
    c, s = modeling.lie_between_jaws(box).numpy()
    return np.degrees(np.arctan2(s, c) / 2), np.hypot(c, s)


def apart(a, b):
    return abs((a - b + 90) % 180 - 90)


def test_the_camera_is_where_the_robot_carries_it():
    camera = rig()['camera']
    assert camera['link'] == 4
    np.testing.assert_allclose(np.asarray(camera['rot']) * [1, -1, -1], modeling.CAMERA_ON_GRIPPER, atol=1e-6)


@pytest.mark.parametrize('beside, above', [((0., 0.), 0.), ((.01, -.01), .02), ((-.02, .01), .05)])
def test_a_long_brick_is_read_from_every_side_and_with_the_hand_turned(beside, above):
    for yaw in np.radians(range(0, 180, 15)):
        for hand in np.radians((0, 40, -75)):
            angle, long = read(seen((.032, .008, .010), yaw, hand, beside=beside, above=above))
            assert apart(angle, np.degrees(yaw - hand)) < 12 and long > .5, (np.degrees(yaw), np.degrees(hand), angle, long)


def test_both_ways_round_are_the_same_and_a_square_says_nothing():
    torch.testing.assert_close(modeling.lie_between_jaws(seen((.032, .008, .010), .4)), modeling.lie_between_jaws(seen((.032, .008, .010), .4 + np.pi)), atol=1e-4, rtol=0)
    assert read(seen((.016, .016, .010), .4))[1] < .25 < .6 < read(seen((.032, .008, .010), .4))[1]

def test_nothing_jumps():
    way = [modeling.lie_between_jaws(seen((.024, .016, .010), a, hand=2 * a, lean=.5 * np.sin(a), beside=(.02 * np.cos(a), .02 * np.sin(a)), above=.03)).numpy() for a in np.linspace(0, 2 * np.pi, 2000)]
    assert np.abs(np.diff(way, axis=0)).max() < .02 and np.abs(way).max() <= 1
    # From long one way through square to long the other way.
    size = [modeling.lie_between_jaws(seen((.008 + s, .040 - s, .01), .3)).numpy() for s in np.linspace(0, .032, 500)]
    assert np.abs(np.diff(size, axis=0)).max() < .02


def test_it_starts_without_any_effect_learns_and_can_be_switched_off(monkeypatch):
    plain, made = model(monkeypatch), model(monkeypatch, lie_input=True)
    assert [k for k, _ in made.named_parameters()][:-1] == [k for k, _ in plain.named_parameters()]
    made.load_state_dict(plain.state_dict(), strict=False)
    given = inputs()
    first = plain._prefix_with_entities(**given)[0]
    assert torch.equal(first, made._prefix_with_entities(**given)[0])
    (made._prefix_with_entities(**given)[0] * torch.randn_like(first)).sum().backward()
    assert made.entity_lie.weight.grad.abs().sum() > 0
    with torch.no_grad():
        made.entity_lie.weight += .1
    changed = made._prefix_with_entities(**given)[0]
    assert (changed[0] != first[0]).any(-1).nonzero().flatten().tolist() == [8, 9, 10, 11]  # Only the four pieces' tokens.
    made.use_lie = False
    assert torch.equal(first, made._prefix_with_entities(**given)[0])
    given['boxes'][:, 2, :] = 0.  # An unknown box.
    made.use_lie = True
    assert torch.equal(made._prefix_with_entities(**given)[0][:, 10], plain._prefix_with_entities(**given)[0][:, 10])


def test_a_larger_scale_counts_more_but_leaves_the_gradient_as_it_is(monkeypatch):
    found = {}
    for scale in (1., 100.):
        made = model(monkeypatch, lie_input=True, lie_scale=scale)
        made.load_state_dict(model(monkeypatch).state_dict(), strict=False)
        torch.manual_seed(0)
        given = inputs()
        first = made._prefix_with_entities(**given)[0]
        (first * torch.linspace(-1, 1, first.numel()).reshape(first.shape)).sum().backward()
        with torch.no_grad():
            made.entity_lie.weight += 1e-3 * torch.linspace(-1, 1, 32).reshape(16, 2)  # The same for all would be taken out by the norm.
        found[scale] = made.entity_lie.weight.grad, (made._prefix_with_entities(**given)[0] - first).norm()
    torch.testing.assert_close(found[1.][0].norm(), found[100.][0].norm(), rtol=.5, atol=0)
    assert found[100.][1] > 20 * found[1.][1]


def test_only_its_direction_reaches_the_new_layer(monkeypatch):
    """The same outline elsewhere in the hand's plane is no other lie: a function of the nine numbers and nothing else."""
    boxes = torch.stack([seen((.032, .008, .010), a) for a in (0., .5, 1.)])
    torch.testing.assert_close(modeling.lie_between_jaws(boxes), torch.stack([modeling.lie_between_jaws(b) for b in boxes]))
    assert modeling.lie_between_jaws(boxes.double()).dtype == torch.float32


def test_a_saved_state_continues_with_it(monkeypatch):
    from stage_rolling_continuation import add_model_parts

    old = torch.nn.ModuleDict({'model': model(monkeypatch, role_only_tracking=True)})
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    sum((p ** 2).sum() for p in old.parameters()).backward()
    optimizer.step()
    state = dict(step=1, model={k: v.detach().clone() for k, v in old.named_parameters()}, optimizer=optimizer.state_dict(), log=dict(run_config={}, model_parts=dict(role_only_tracking=True)))
    with pytest.raises(ValueError, match='box_sights'):
        add_model_parts(state, lie_input=True)
    state['log']['box_sights'] = True
    kept = {k: v.clone() for k, v in state['model'].items()}
    add_model_parts(state, lie_input=30.)
    add_model_parts(state, lie_input=30.)  # Once is enough.
    assert state['log']['model_parts'] == dict(role_only_tracking=True, lie_input=True, lie_scale=30.)
    assert modeling.EntityModelConfig(box_sights=True, **state['log']['model_parts']).lie_scale == 30
    new = torch.nn.ModuleDict({'model': model(monkeypatch, role_only_tracking=True, lie_input=True)})
    assert list(state['model']) == [k for k, _ in new.named_parameters()]
    new.load_state_dict(state['model'])
    assert all(torch.equal(state['model'][k], v) for k, v in kept.items()) and not new['model'].entity_lie.weight.any()
    again = torch.optim.AdamW(new.parameters(), lr=1e-3)
    again.load_state_dict(state['optimizer'])
    new['model'].entity_lie.weight.sum().backward()
    again.step()
    assert 0 < new['model'].entity_lie.weight.abs().max() < .02


def test_a_checkpoint_says_so_only_with_it(tmp_path):
    for parts in ({}, dict(lie_input=True, lie_scale=30.)):
        config = modeling.EntityModelConfig(box_sights=True, **parts)
        policy = type('P', (), dict(model=type('M', (), dict(vlm_with_expert=type('V', (), dict(lm_expert=torch.nn.Linear(1, 1)))()))(), state_dict=lambda self: {}))()
        modeling.save_entity_checkpoint(tmp_path, policy, config, 'x', {}, exist_ok=True)
        saved = json.loads((tmp_path / 'entity_config.json').read_text())
        assert ('lie_input' in saved) == bool(parts) and asdict(modeling.EntityModelConfig(**saved)) == asdict(config)
