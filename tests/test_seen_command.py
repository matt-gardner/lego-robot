"""What a real robot can be told: a direction and a box, the same in training and in play, with errors that can be repeated."""
from copy import copy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from so101.control_model.seen_command import (FOCAL, HEIGHT, IN_HAND, LABEL_FRAMES, SIZE, WIDTH, Belief, Errors, box_of_pixels, box_of_spot, command_numbers, in_stretch,
                                              spot_points, true_numbers)

RIG = dict(link=0, pos=[0., 0., 0.], rot=np.diag([1., -1., -1.]).tolist())  # Right, down, forward are the world's axes.
LINK, LYING = np.array([0., 0, 0, 1, 0, 0, 0]), [1., 0, 0, 0]
CLOSED = np.radians(-10)


def masks(x0=100, y0=60, x1=140, y1=80):
    mask = np.zeros((HEIGHT, WIDTH), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def knows(place=(.02, .01, .2), errors=Errors(), held=False):
    belief = Belief(CLOSED, errors)
    belief.held, belief.place = held, np.array([*place, *LYING], float)
    return belief


def told(frame=0, belief=None, errors=Errors(), seed='a', mask=None, link=LINK, **options):
    shown = masks() if mask is None else mask
    return np.array(command_numbers(frame, link, RIG, belief or knows(), np.zeros(3), pixels=lambda age: shown, errors=errors, seed=seed, **options))


def degrees(a, b):
    return np.degrees(np.arccos(np.clip(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def test_without_errors_it_is_the_direction_and_the_box_of_the_visible_pixels():
    piece, = told()
    np.testing.assert_allclose(piece[:3], np.array([.02, .01, .2]) / np.linalg.norm([.02, .01, .2]))
    np.testing.assert_allclose(piece[3:], [120 / 320, 70 / 240, 40 / 320, 20 / 240, 1])
    away, = told(belief=knows((0, .1, -.2)), mask=np.zeros((HEIGHT, WIDTH), bool))
    assert away[2] < 0 and not away[3:].any() and len(away) == SIZE  # Behind the camera there is still a direction, but no box.
    few = masks(10, 10, 15, 15)  # 25 pixels.
    assert not told(mask=few)[0, 3:].any() and told(mask=few, errors=Errors(least_px=25))[0, 7] == 1


def test_it_says_nothing_about_how_a_piece_lies_or_how_large_it_is():
    one, two = knows(), knows()
    two.place[3:] = Rotation.from_euler('xyz', [.4, .2, 1.3]).as_quat()[[3, 0, 1, 2]]
    np.testing.assert_allclose(told(belief=one), told(belief=two), atol=1e-12)


def test_the_direction_turns_with_the_camera():
    turn = Rotation.from_euler('xyz', [.3, 1.1, -2.])
    link = np.array([.2, -.1, .3, *turn.as_quat()[[3, 0, 1, 2]]])
    belief = knows(turn.apply([.02, .01, .2]) + link[:3])
    np.testing.assert_allclose(told(belief=belief, link=link), told(), atol=1e-12)


def test_the_goals_box_is_the_marked_spot_whatever_covers_it():
    goal = dict(goal=[.03, .0, .25], radius=.01)
    _, spot = told(mask=np.ones((HEIGHT, WIDTH), bool), **goal)  # The piece fills the whole picture.
    assert spot[7] == 1
    np.testing.assert_allclose(spot[3:5], [.5 + FOCAL * .03 / .25 / WIDTH, .5], atol=1e-3)
    np.testing.assert_allclose(spot[5] * WIDTH, 2 * FOCAL * .01 / .25, rtol=.02)
    middle = lambda x: box_of_spot(spot_points(np.array([x, 0, .25]), .02))
    edge = .25 * WIDTH / 2 / FOCAL
    assert middle(edge - .002)[2] == WIDTH  # Partly outside: cut off.
    assert middle(edge + .002) is None and box_of_spot(spot_points(np.array([0., 0, -.2]), .01)) is None  # Its middle outside, or behind.
    assert np.isfinite(box_of_spot(spot_points(np.array([0., 0, .002]), .01))).all()


def test_an_error_of_place_counts_more_from_near_and_moves_the_goals_box_with_its_direction():
    errors = Errors(place_mm=5)
    off = {far: np.mean([degrees(told(belief=knows((0, 0, far)), errors=errors, seed=s)[0, :3], [0, 0, 1]) for s in range(200)]) for far in (.05, .3)}
    assert 4 < off[.05] / off[.3] < 7
    for seed in range(20):
        _, spot = told(errors=Errors(place_mm=8, turn_deg=2, jitter_deg=1), seed=seed, goal=[.01, .02, .2], radius=.01)
        if spot[7]:
            np.testing.assert_allclose(spot[3:5], [.5 + FOCAL / WIDTH * spot[0] / spot[2], .5 + FOCAL / HEIGHT * spot[1] / spot[2]], atol=.01)


def test_fixed_errors_last_for_an_attempt_and_everything_repeats():
    errors = Errors(place_mm=5, turn_deg=2, edge_px=2, gone=.3, neighbour=.2)
    attempt = np.array([told(frame, errors=errors)[0] for frame in range(60)])
    np.testing.assert_allclose(attempt[:, :3], attempt[:1, :3].repeat(60, 0))
    assert degrees(attempt[0, :3], told(errors=errors, seed='b')[0, :3]) > .1
    np.testing.assert_array_equal(attempt, [told(frame, errors=errors)[0] for frame in range(60)])
    shaky = np.array([told(frame, errors=Errors(jitter_deg=1))[0, :3] for frame in range(200)])
    assert .5 < np.mean([degrees(a, told()[0, :3]) for a in shaky]) < 3


def test_a_box_is_missing_for_stretches_that_take_up_their_share():
    there = np.array([in_stretch('a', 'gone', frame, .2, .5) for frame in range(60000)])
    changes = np.flatnonzero(np.diff(there.astype(int)))
    assert abs(there.mean() - .2) < .03 and np.diff(changes).min() >= 15 - 1
    assert not any(in_stretch(s, 'gone', 5, 0, .5) for s in range(50)) and all(in_stretch(s, 'gone', 5, 1, .5) for s in range(50))
    errors = Errors(gone=.5)
    boxes = np.array([told(frame, errors=errors)[0] for frame in range(300)])
    assert .2 < boxes[:, 7].mean() < .8 and (boxes[:, 2] > .9).all()  # The direction stays.


def test_sometimes_the_box_is_a_neighbours():
    other = masks(200, 100, 260, 160)
    errors, kinds = Errors(neighbour=.5), set()
    for frame in range(300):
        numbers, = told(frame, errors=errors, neighbour=lambda age: other)
        kinds.add(round(numbers[3] * WIDTH))
    assert kinds == {120, 230}
    assert all(told(frame, errors=errors, neighbour=lambda age: None)[0, 3] * WIDTH == 120 for frame in range(50))  # Nobody beside it.


def test_a_late_box_with_the_direction_of_now():
    asked = []

    def pixels(age):
        asked.append(age)
        return masks()
    for seed in range(40):
        command_numbers(50, LINK, RIG, knows(), np.zeros(3), pixels=pixels, errors=Errors(delay=3), seed=seed)
    assert set(asked) == {0, 1, 2, 3} and len(asked) == 40
    asked.clear()
    for seed in range(40):
        command_numbers(1, LINK, RIG, knows(), np.zeros(3), pixels=pixels, errors=Errors(delay=3), seed=seed)
    assert set(asked) == {0, 1}  # Nothing is older than the attempt.


def test_wrong_settings_are_refused():
    for wrong in (dict(gone=2.), dict(place_mm=-1), dict(delay=4), dict(delay=1.5), dict(neighbour_s=0), dict(least_px=0), dict(turn_deg=float('nan'))):
        with pytest.raises(ValueError):
            Errors(**wrong)


def lead(belief, steps, piece=(.5, 0, 0)):
    """``steps`` of (measured, told) jaw angles in degrees, the hand above the origin."""
    found = []
    for step in steps:
        jaw, order, *place = step
        belief.step(np.array([*(place[0] if place else piece), *LYING], float), np.zeros(3), np.radians(jaw), np.radians(order))
        found.append(belief.held)
    return found


def test_holding_is_what_the_jaws_say_not_the_simulator():
    assert not any(lead(Belief(CLOSED), [(31, 30)] * 20))  # Open jaws that friction keeps a degree wider.
    assert not any(lead(Belief(CLOSED), [(20 - 2 * i, -10) for i in range(14)] + [(-9.9, -10)] * 20))  # Closed on nothing.
    held = lead(Belief(CLOSED), [(20 - 2 * i, -10) for i in range(10)] + [(-1, -10)] * 10)
    assert not any(held[:12]) and all(held[14:])
    assert lead(Belief(CLOSED), [(-9.1, -10)] * 5)[-1]  # An attempt may begin with a thin piece in the jaws.


def test_a_held_piece_is_in_the_hand_and_a_lost_one_is_missed_only_later():
    belief = Belief(CLOSED, Errors(loss_s=.5))
    lead(belief, [(0, -10)] * 5)
    np.testing.assert_allclose(told(belief=belief)[0, :3], IN_HAND / np.linalg.norm(IN_HAND))
    assert sum(lead(belief, [(-10, -10)] * 30)) == 15  # It slips out; for half a second nothing gives that away.
    belief = Belief(CLOSED, Errors(loss_s=5, hidden_mm=60))
    lead(belief, [(0, -10)] * 5)
    assert lead(belief, [(0, 30, (.01, 0, 0))]) == [False]  # Told to open, it knows at once,
    np.testing.assert_allclose(belief.place[:3], 0)  # and goes by where it let go while the arm hides the piece.
    lead(belief, [(30, 30, (.1, 0, 0))])
    np.testing.assert_allclose(belief.place[:3], [.1, 0, 0])


def test_the_table_view_loses_a_piece_under_the_hand():
    belief = Belief(CLOSED, Errors(hidden_mm=60))
    lead(belief, [(30, 30, (.1, 0, 0)), (30, 30, (.05, 0, 0)), (30, 30, (.02, .03, 0))])
    np.testing.assert_allclose(belief.place[:3], [.1, 0, 0])
    exact = Belief(CLOSED)
    lead(exact, [(30, 30, (.1, 0, 0)), (30, 30, (.02, .03, 0))])
    np.testing.assert_allclose(exact.place[:3], [.02, .03, 0])
    first = Belief(CLOSED, Errors(hidden_mm=60))
    lead(first, [(30, 30, (.02, 0, 0))])
    np.testing.assert_allclose(first.place[:3], [.02, 0, 0])  # It was seen before the arm came.


def test_what_to_predict_is_the_truth_at_the_known_steps():
    links = np.repeat(LINK[None], 50, 0)
    middles = np.array([[.001 * i, 0, .2] for i in range(50)])
    shown = np.array([masks(100 + i, 60, 140 + i, 80) for i in LABEL_FRAMES])
    shown[-1] = False
    found, known = true_numbers(links, RIG, middles, [0, 0, .3], .01, shown, LABEL_FRAMES)
    assert found.shape == (50, 2, SIZE) and np.flatnonzero(known[:, 0]).tolist() == list(LABEL_FRAMES) and known[:, 1].all()
    np.testing.assert_allclose(np.linalg.norm(found[..., :3], axis=-1), 1, atol=1e-6)
    np.testing.assert_allclose(found[11, 0, 3] * WIDTH, 131, atol=1e-4)
    assert found[43, 0, 7] == 1 and found[49, 0, 7] == 0 and not found[6, 0, 3:].any() and (found[:, 1, 7] == 1).all()


def scene(frames=40):
    """A made-up scene whose renderer marks a square around each body's projection."""
    bodies = np.zeros((frames, 3, 7))
    bodies[..., 3] = 1
    bodies[:, 0, :3], bodies[:, 1, :3], bodies[:, 2, :3] = [.01, 0, .2], [.05, .01, .2], [.03, -.3, .2]
    bodies[:, 0, 0] += np.arange(frames) * .001
    links = np.repeat(LINK[None, None], frames, 0)

    def visible(poses, _, target, disk=None):
        found = np.zeros((1 if disk is None else 2, len(poses), HEIGHT, WIDTH), bool)
        for n, pose in enumerate(poses[:, target]):
            x, y = (pose[:2] / pose[2] * FOCAL + [WIDTH / 2, HEIGHT / 2]).round().astype(int)
            found[0, n, max(y - 8, 0):max(y + 8, 0), max(x - 10, 0):max(x + 10, 0)] = True
        return list(found), None
    return SimpleNamespace(_bodies=bodies, _links=links, _rig=dict(camera=RIG), phrase='place', goal=np.array([0., .02, .25]), target_index=0, renderer=SimpleNamespace(visible=visible))


def test_a_window_of_a_recording_and_a_running_episode_are_told_the_same():
    pytest.importorskip('drjit')
    from so101.control_model.seen_scene import SeenCommand, believe

    whole, errors = scene(), Errors(place_mm=4, turn_deg=1, jitter_deg=.5, hidden_mm=30, loss_s=.3, edge_px=1, edge_share=.02, gone=.3, neighbour=.3)
    jaws = np.radians(np.r_[np.full(10, 30), np.full(30, 0.)]), np.radians(np.r_[np.full(10, 30), np.full(30, -10.)])
    recorded, belief, sent = SeenCommand(whole, np.zeros(3), CLOSED), Belief(CLOSED, errors), 0
    for frame in (5, 9, 14, 30, 39):
        window = recorded.now(frame, recorded.belief(frame, jaws, errors), 'attempt', errors)
        fresh = slice(sent, frame + 1)
        believe(belief, whole._bodies[fresh, 0], whole._links[fresh, 0], RIG, jaws[0][fresh], jaws[1][fresh])
        sent = frame + 1
        now = copy(whole)
        now._bodies, now._links = whole._bodies[[frame]], whole._links[[frame]]  # A player knows only the newest state.
        np.testing.assert_array_equal(window, SeenCommand(now, np.zeros(3), CLOSED).now(0, belief, 'attempt', errors, at=frame))
    assert belief.held
    assert recorded.beside(0) == 1  # The third piece is out of the picture.


# The model.

def small_model(**settings):
    torch = pytest.importorskip('torch')
    pytest.importorskip('lerobot')
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig, EntityVLAFlowMatching

    class Text(torch.nn.Module):
        expert_hidden_size = 8

        def __init__(self):
            super().__init__()
            self.config = type('C', (), dict(text_config=type('T', (), dict(hidden_size=16))()))()

        def embed_language_tokens(self, tokens):
            return torch.zeros(*tokens.shape, 16)

    torch.manual_seed(0)
    made = object.__new__(EntityVLAFlowMatching)
    torch.nn.Module.__init__(made)
    made.vlm_with_expert = Text()
    made.init_entity_modules(EntityModelConfig(hideable_past=True, **settings))
    return made


def embed(model, numbers):
    import torch
    n = len(numbers)
    blank, one = torch.zeros(n, 1), torch.ones(n, 1)
    return model._entity_embeddings(torch.zeros(n, 1, 8, dtype=torch.long), torch.ones(n, 1, 8), torch.tensor(np.array(numbers), dtype=torch.float32)[:, None], one, blank, blank, torch.zeros(n, 1, 3), one)


def test_without_a_box_the_learned_state_stands_in_and_the_simulators_visibility_is_not_told():
    torch = pytest.importorskip('torch')
    model = small_model(seen_command=True)
    one, none = [0, 0, 1, .5, .5, .1, .1, 1.], [0, 0, 1, 0, 0, 0, 0, 0.]
    before = embed(model, [one, none])
    with torch.no_grad():
        model.no_box.weight.add_(1)
    after = embed(model, [one, none])
    assert torch.equal(before[0], after[0]) and not torch.allclose(before[1], after[1])
    n, blank = torch.tensor([one, none])[:, None], torch.zeros(2, 1)
    call = lambda view: model._entity_embeddings(torch.zeros(2, 1, 8, dtype=torch.long), torch.ones(2, 1, 8), n, torch.full((2, 1), view), blank, blank, torch.zeros(2, 1, 3), torch.ones(2, 1))
    assert torch.equal(call(0.), call(1.))
    with pytest.raises(ValueError, match='numbers'):
        embed(model, [[0.] * 9])
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    with pytest.raises(ValueError, match='box_sights'):
        EntityModelConfig(seen_command=True, box_sights=True)


def converted():
    """A state trained for three steps on ``sight``, converted: ``(old model, new model, state, moments before)``."""
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from stage_rolling_continuation import use_seen_command

    old, new = (torch.nn.ModuleDict({'model': small_model(**kind)}) for kind in (dict(box_sights=True), dict(seen_command=True)))
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        sum((p ** 2).sum() for p in old.parameters()).backward()
        optimizer.step()
    state = dict(step=3, model={k: v.detach().clone() for k, v in old.named_parameters()}, optimizer=optimizer.state_dict(), average=dict(old=1), log=dict(box_sights=True, run_config=dict(box_sights=True)))
    names = list(state['model'])
    before = {names[i]: slot['exp_avg'].clone() for i, slot in state['optimizer']['state'].items()}
    use_seen_command(state, Errors(place_mm=3))
    with pytest.raises(ValueError):
        use_seen_command(state, Errors())
    return old['model'], new, state, before


def test_a_trained_state_continues():
    torch = pytest.importorskip('torch')
    old, new, state, before = converted()
    assert list(state['model']) == [name for name, _ in new.named_parameters()]  # The optimizer goes by this order.
    new.load_state_dict(state['model'])
    assert 'box_sights' not in state['log'] and state['log']['seen_command']['place_mm'] == 3 == state['log']['run_config']['seen_command']['place_mm'] and 'average' not in state
    optimizer = torch.optim.AdamW(new.parameters(), lr=1e-3)
    optimizer.load_state_dict(state['optimizer'])
    changed = {'model.entity_numeric_proj.0.weight', 'model.tracking_head.2.weight', 'model.tracking_head.2.bias', 'model.no_box.weight'}
    for (name, value), slot in zip(new.named_parameters(), optimizer.state_dict()['state'].values(), strict=True):
        assert int(slot['step']) == 3 and slot['exp_avg'].shape == slot['exp_avg_sq'].shape == value.shape and (slot['exp_avg_sq'] >= 0).all()
        assert name in changed or torch.equal(slot['exp_avg'], before[name])
        assert name not in changed or (slot['exp_avg_sq'] > 0).all()
    moment = optimizer.state_dict()['state'][list(state['model']).index('model.entity_numeric_proj.0.weight')]['exp_avg']
    assert torch.equal(moment[:, :3], before['model.entity_numeric_proj.0.weight'][:, [0, 1, 5]]) and not moment[:, 3:].any()
    kept = {name: value.detach().clone() for name, value in new.named_parameters()}
    optimizer.zero_grad()
    sum((p * torch.randn_like(p)).sum() for p in new.parameters()).backward()
    optimizer.step()
    assert max((value - kept[name]).abs().max() for name, value in new.named_parameters()) < .2


def test_a_piece_seen_whole_and_straight_ahead_means_at_first_what_it_did():
    torch = pytest.importorskip('torch')
    from so101.control_model.live_amodal import sight
    from so101.control_model.modeling_entity_smolvla import USUAL_SIZE

    old, new, state, _ = converted()
    new.load_state_dict(state['model'])
    new = new['model']
    before, after = [], []
    for wide, high, far in ((.016, .008, .2), (.01, .02, .15), (.012, .012, .3)):
        points = np.array([[a * wide / 2, b * high / 2, -far] for a in (-1, 1) for b in (-1, 1)])  # A flat piece, square to the picture.
        before.append(sight(points, np.array([0, 0, -far]), np.zeros(3), np.eye(3)))
        after.append([0, 0, 1, .5, .5, FOCAL * wide / far / WIDTH, FOCAL * high / far / HEIGHT, 1])
    with torch.no_grad():
        want, got = embed(old, before), embed(new, after)
        assert (got - want).abs().max() < .1 * want.std()
        # Out of view: as a piece of the usual size and no lie, which was marked as not visible.
        n, blank = torch.zeros(1, 1, 9), torch.zeros(1, 1)
        n[..., 5], n[..., 2] = -1, USUAL_SIZE
        want = old._entity_embeddings(torch.zeros(1, 1, 8, dtype=torch.long), torch.ones(1, 1, 8), n, blank, blank, blank, torch.zeros(1, 1, 3), torch.ones(1, 1))
        assert torch.allclose(embed(new, [[0, 0, -1, 0, 0, 0, 0, 0]]), want, atol=1e-5)
        feature, entity = torch.randn(2, 5, 8), torch.randn(2, 4, 16)
        (sights, *rest), (seen, *others) = old._tracking_predictions(feature, entity), new._tracking_predictions(feature, entity)
    assert seen.shape[-1] == SIZE - 1 and torch.allclose(seen[..., :3], sights[..., [0, 1, 5]]) and all(torch.equal(a, b) for a, b in zip(rest, others))


# The losses.

def outputs_and_batch(rows=6, steps=50):
    import torch
    torch.manual_seed(0)
    known = torch.zeros(rows, steps, 2)
    known[:, list(LABEL_FRAMES), 0] = 1
    known[..., 1] = 1
    target = torch.rand(rows, steps, 2, SIZE)
    target[..., -1] = (torch.rand(rows, steps, 2) > .4).float()
    batch = dict(action_is_pad=torch.zeros(rows, steps, dtype=torch.bool), future_visibility=torch.ones(rows, steps, 2), future_center_valid=torch.ones(rows, steps, 2), future_shape_valid=torch.ones(rows, steps, 2),
                 future_box=target, future_box_known=known, future_depth_m=torch.ones(rows, steps, 2), future_depth_valid=torch.ones(rows, steps, 2), target_mask=torch.rand(rows, 240, 320) > .97,
                 goal_mask=torch.rand(rows, 240, 320) > .99, has_goal=torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.bool)[:rows])
    outputs = torch.rand(rows, steps, 6), torch.rand(rows, steps, 2, SIZE - 1), torch.zeros(rows, steps, 2), torch.randn(rows, steps, 2), None, torch.randn(rows, 96, 128), torch.randn(rows, 96, 128)
    return outputs, batch


def test_boxes_are_learned_only_where_they_are_known_and_directions_everywhere():
    torch = pytest.importorskip('torch')
    from so101.train_entity_sim import supervised_loss_terms

    outputs, batch = outputs_and_batch()
    loss = lambda batch, outputs=outputs: supervised_loss_terms(outputs, batch, torch.ones(6, 2, dtype=torch.bool), 'cpu', 1., 1., .1)
    whole = loss(batch)
    unknown = batch['future_box_known'] == 0
    changed = batch['future_box'].clone()
    changed[..., 3:][unknown] += 1
    assert loss(dict(batch, future_box=changed))['box_loss'] == whole['box_loss'] and loss(dict(batch, future_box=changed))['visibility_loss'] == whole['visibility_loss']
    changed = batch['future_box'].clone()
    changed[..., :3][unknown] += 1
    assert loss(dict(batch, future_box=changed))['box_loss'] > whole['box_loss']
    right = (outputs[0], batch['future_box'][..., :-1], outputs[2], (batch['future_box'][..., -1] - .5) * 40, *outputs[4:])
    assert loss(batch, right)['box_loss'] == 0 and loss(batch, right)['visibility_loss'] < 1e-6


def test_in_parts_the_losses_are_the_same_as_at_once():
    torch = pytest.importorskip('torch')
    from so101.control_model.mask_head import picture_weights
    from so101.train_entity_sim import supervised_loss_normalizers, supervised_loss_terms

    outputs, batch = outputs_and_batch()
    used, terms = torch.ones(6, 2, dtype=torch.bool), (.02, .8, 1., 0., .1)
    whole = supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=terms)
    total = dict(supervised_loss_normalizers(batch, used, 'cpu'), pictures=picture_weights(batch['target_mask'], 0.).sum())
    parts = [supervised_loss_terms(tuple(o if o is None else o[a:a + 2] for o in outputs), {k: v[a:a + 2] for k, v in batch.items()}, used[a:a + 2], 'cpu', 1., 1., .1, total, terms) for a in (0, 2, 4)]
    for name, value in whole.items():  # The last part has no goal at all.
        assert float(sum(part[name] for part in parts)) == pytest.approx(float(value), rel=1e-4), name
    assert 'goal_mask_loss' in whole and whole['loss'] > supervised_loss_terms(outputs, batch, used, 'cpu', 1., 1., .1, depth=terms[:4])['loss']


# The masks.

def test_a_mask_is_judged_by_what_it_says_beyond_the_box():
    torch = pytest.importorskip('torch')
    from so101.control_model.mask_head import better_than_the_box, filled_boxes, picture_weights

    shown = torch.zeros(3, 240, 320, dtype=torch.bool)
    shown[0, 50:90, 60:140] = True  # Fills its box.
    shown[1, 50:52, 60:140] = shown[1, 50:90, 60:62] = True  # An angle that fills hardly any of it.
    box = filled_boxes(shown)
    assert box[1, 50:90, 60:140].all() and box[1].sum() == 40 * 80 and not box[2].any()
    others = torch.zeros_like(shown)
    others[1, 60:80, 80:120] = True
    lazy, right = better_than_the_box(box, shown, others), better_than_the_box(shown, shown, others)
    assert not lazy['gain'].any() and right['gain'][0] == 0 and right['gain'][1] > .9
    assert lazy['loose'].tolist() == lazy['neighbour'].tolist() == [False, True, False] and lazy['there'].tolist() == [True, True, False]
    weights = picture_weights(shown, 0.)
    assert weights[0] == weights[2] == .25 and weights[1] > 1.1


def test_a_saved_mask_head_learns_the_goals_question_as_well():
    torch = pytest.importorskip('torch')
    from test_mask_head import policy, run
    from so101.control_model.mask_head import MaskTraining, predicted_masks

    old = policy()
    training = MaskTraining(old, 1e-3)
    patches, action = torch.randn(2, 1024, 6), torch.randn(2, 5, 12)
    for _ in range(3):
        training.zero_grad()
        run(old, patches, action).square().mean().backward()
        training.step()
    saved = training.state()
    new = policy()
    again = MaskTraining(new, 1e-3, saved, goal=True)
    names = [name.removeprefix('model.mask_head.') for name in again.own]
    slots = again.optimizer.state_dict()['state']
    for i, name in enumerate(saved['model']):
        assert torch.equal(slots[names.index(name)]['exp_avg'], saved['optimizer']['state'][i]['exp_avg'])
    assert not slots[names.index('goal_question')]['exp_avg'].any() and again.taken == 3
    vlm = new.model.vlm_with_expert.vlm
    vlm.connector(patches)
    kept = new.model.picture_features
    new.model.picture_features = kept[0], kept[1][:, :64]
    piece, goal = predicted_masks(new.model, action)
    assert torch.allclose(piece, run(old, patches, action), atol=1e-6) and piece.shape == goal.shape == (2, 96, 128) and not torch.equal(piece, goal)
    goal.mean().backward()
    assert new.model.mask_head.goal_question.grad.abs().sum() > 0
    again.step()
    third = MaskTraining(policy(), 1e-3, again.state(), goal=True)  # And goes on from there.
    assert third.taken == 4


# Loader and player.

def test_the_windows_reach_the_model_through_the_ordinary_loader(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    from lego_data_fixture import LegoData
    from test_corrections import Pool, correct, main_view
    from so101.control_model.simulation_dataset import ROLE_PROMPTS, EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches, publish_corrections

    monkeypatch.setattr('so101.outcome_check.problem', lambda _: '')
    monkeypatch.setattr('so101.corrections.moment_near_goal', lambda trajectory: None)
    root = tmp_path / 'data'
    root.mkdir()
    data, asked = LegoData(root), []
    place = dict(phrase='place', target_index=1, goal_xy=[.2, 0.], goal_point='resting box centre')
    main = main_view(data)
    correct(data, 'g', 'g')
    correct(data, 'p', 'p', command=place)
    publish_corrections(root / 'corrections/first', main)

    class Seen(Pool):
        def result(self, slot, ordinal, timeout):
            request, found = self.jobs[slot][1], super().result(slot, ordinal, timeout)
            asked.append(request)
            count = len(request['roles'])
            for label in found['labels']:
                label.update({key: value * count for key, value in label.items() if isinstance(value, list) and key != 'command_roles'})
            told = [[role + n / 10 for n in range(SIZE)] for role in range(count)]
            found['labels'][0].update(seen_now=told, seen_future=np.full((50, count, SIZE), .5), seen_known=np.ones((50, count)))
            found['target_mask'] = np.packbits(masks()).tobytes()
            if count > 1:
                found['goal_mask'] = np.packbits(masks(0, 0, 5, 5)).tobytes()
            return found

    def make(folder):
        made = EntityTrajectoryDataset(folder, 50, 4, 4, normalization=main.report['normalization'], wrist_rgb_provider=object(), current_rgb_only=True, seen_command=Errors(place_mm=2))
        made.target_mask = True
        return made

    batches = CorrectionBatches(root / 'corrections/first/sft', make, pool=Seen(), at_decision=1.)
    batch = batches.batch(8)
    assert batch['entity_box'].shape == (8, 4, SIZE) and batch['future_box'].shape == (8, 50, 4, SIZE) and batch['future_box_known'].shape == (8, 50, 4) and not batch['entity_visibility'].any()
    has = batch['has_goal']
    assert has.any() and not has.all() and torch.equal(batch['goal_mask'].flatten(1).any(1), has) and torch.equal(batch['entity_mask'].sum(1), 1 + has.long())
    for row in range(8):  # The order of piece and goal is drawn anew; each keeps its own numbers.
        for entity in range(int(batch['entity_mask'][row].sum())):
            first = float(batch['entity_box'][row, entity, 0])
            assert torch.allclose(batch['entity_box'][row, entity], first + torch.arange(SIZE) / 10) and batch['roles'][entity][row] == ROLE_PROMPTS[('object', 'destination')[round(first)]]
    assert all(request['seen']['errors']['place_mm'] == 2 for request in asked) and len({request['seen']['attempt'] for request in asked}) > 1
    again = asked.copy()
    batches.batch(8)
    assert {request['seen']['attempt'] for request in again}.isdisjoint(request['seen']['attempt'] for request in asked[len(again):])  # New errors every time.


def test_windows_of_one_state_are_told_the_same():
    from so101.corrections import CorrectionBatches

    batches, names = object.__new__(CorrectionBatches), []
    batches.batches, batches.count, batches.workers = 0, 0, 1
    batches.windows = SimpleNamespace(state_of={'a:1': 's', 'b:1': 's'})
    batches.snapshot, batches.index = SimpleNamespace(data=dict.fromkeys(('a:1', 'b:1', 'c:1'), ('pile',))), {'a:1': 0, 'b:1': 1, 'c:1': 2}
    batches.pool = SimpleNamespace(poll_ready=lambda slot: True)
    batches.bridge = SimpleNamespace(submit=lambda *a, attempt=None: names.append(attempt), receive=lambda slot, timeout: {})
    batches.packets(['a:1', 'b:1', 'c:1'])
    assert names[0] == names[1] != names[2]


def test_an_episode_knows_what_all_its_observations_said():
    pytest.importorskip('torch')
    pytest.importorskip('drjit')
    from so101.rollout_policy import Episode, known_by_now

    limits = np.tile([-2., 2.], (6, 1))
    limits[5, 0] = CLOSED
    beliefs, episode = {}, Episode('e', 'start', 1)

    def answer(count, jaw, order):
        joints, applied = np.zeros((count, 6)), np.zeros((count, 6))
        joints[:, 5], applied[:, 5] = np.radians(jaw), np.radians(order)
        poses = np.zeros((count, 6, 7))
        poses[..., 3] = 1
        return dict(since_joints=joints, since_applied=applied, since_arm=poses, since_piece=np.tile([.3, 0, 0, *LYING], (count, 1)))
    first = known_by_now(beliefs, episode, answer(15, 30, 30), limits)
    second = known_by_now(beliefs, episode, answer(15, 0, -10), limits)
    assert not first.held and second.held and beliefs['e'] is not second  # What was sent to a render worker does not change later.
    with pytest.raises(ValueError, match='too old'):
        known_by_now(beliefs, episode, dict(joints=np.zeros((4, 6))), limits)


def test_the_box_of_pixels_has_the_last_ones_inside():
    np.testing.assert_array_equal(box_of_pixels(masks(3, 4, 5, 9)), [3, 4, 5, 9])
    assert box_of_pixels(None) is None and box_of_pixels(masks(3, 4, 3, 4)) is None and box_of_pixels(masks(3, 4, 5, 9), 11) is None
