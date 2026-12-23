"""Piece and goal as a direction and apparent size: defined all around the camera, without jumps, and usable by trained weights."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from so101.control_model.live_amodal import SIGHT_SIZE, UnrepresentableProjection, project, sight

BRICK = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * [.016, .008, .0048]
DISK = .01 * np.stack([np.cos(np.arange(256) * np.pi / 128), np.sin(np.arange(256) * np.pi / 128), np.zeros(256)], 1)
FOCAL = 120 / np.tan(np.deg2rad(61) / 2)


def look(place, points=BRICK, turn=None):
    """``place`` in the optical frame: right, down, forward. The camera sits at the origin and looks along -z."""
    centre = np.asarray(place, float) * [1, -1, -1]
    return np.array(sight(points @ (np.eye(3) if turn is None else turn).T + centre, centre, np.zeros(3), np.eye(3)))


def tensor(value):
    _, _, half, even, odd, _, zz, xz, yz = value
    both = 2 * half - zz
    return np.array([[both / 2 + even, odd, xz], [odd, both / 2 - even, yz], [xz, yz, zz]])


def test_straight_ahead_it_agrees_with_the_box_in_the_image():
    for degrees in (0, 25, 90, 140):
        turn = Rotation.from_euler('z', degrees, degrees=True).as_matrix()
        for place in ([0, 0, .2], [.01, -.006, .25]):
            centre = np.array(place) * [1, -1, -1]
            thin = BRICK * [1, 1, .01]
            box = project(thin @ turn.T + centre, np.zeros(3), np.eye(3), FOCAL, 'object')
            x, y, *size, z, zz, xz, yz = look(place, thin, turn)
            np.testing.assert_allclose([.5 + FOCAL / 320 * x / z, .5 + FOCAL / 240 * y / z], box[:2], atol=1e-3)
            np.testing.assert_allclose(size, box[2:], atol=1.5e-3)
            assert abs(zz) + abs(xz) + abs(yz) < .006


def test_front_and_back_differ_where_the_image_box_does_not():
    front, back = look([.03, .02, .2]), look([-.03, -.02, -.2])
    assert front[5] > .9 and back[5] < -.9
    np.testing.assert_allclose(front[:2], -back[:2])
    boxes = [project(BRICK + centre, np.zeros(3), np.eye(3), FOCAL, 'object', signed=True) for centre in (np.array([.03, -.02, -.2]), np.array([-.03, .02, .2]))]
    np.testing.assert_allclose(boxes[0][:2], boxes[1][:2], atol=1e-6)


def test_every_position_is_known_and_bounded():
    crossing = np.array([.05, 0, 0]) * [1, -1, -1]
    with pytest.raises(UnrepresentableProjection):
        project(BRICK + crossing, np.zeros(3), np.eye(3), FOCAL, 'object', signed=True)
    for points in (BRICK, DISK, BRICK * 8):
        # Beside, above, directly behind, very close, and with the camera inside the hull.
        for place in ([.05, 0, 0], [0, -.05, 0], [0, 0, -.2], [0, 0, -.001], [0, .002, .0005], [.4, .3, -.5]):
            value = look(place, points)
            assert value.shape == (SIGHT_SIZE,) and np.isfinite(value).all()
            np.testing.assert_allclose(np.linalg.norm(value[[0, 1, 5]]), 1)
            assert 0 < value[2] < 1 and np.hypot(value[3], value[4]) <= value[2] + 1e-6
            np.testing.assert_allclose(tensor(value) @ value[[0, 1, 5]], 0, atol=1e-9)  # Size lies across the line of sight.
    with pytest.raises(ValueError):
        look([0, 0, 0])


def test_closer_looks_larger():
    sizes = [look([0, .02, -depth])[2] for depth in (.5, .2, .1, .05, .01)]
    assert sizes == sorted(sizes)


@pytest.mark.parametrize('points', [BRICK, DISK], ids=['brick', 'disk'])
def test_small_motions_give_small_changes_everywhere(points):
    """Paths through the lens plane, the image border, directly behind, straight above, and a turning square."""
    steps = np.linspace(0, 2 * np.pi, 3000)
    ring = lambda a, b: np.stack([.12 * np.cos(steps)[:, None] * a, .12 * np.sin(steps)[:, None] * b]).sum(0)
    x, y, z = np.eye(3)
    paths = [ring(z, x), ring(z, y), ring(x, y), ring((z + x) / 2 ** .5, y)]  # The first two pass exactly behind.
    paths += [np.stack([np.linspace(-.05, .05, 3000), np.full(3000, 1e-6), np.full(3000, -.1)], 1)]
    for path in paths:
        values = np.array([look(place, points) for place in path])
        moved = np.linalg.norm(np.diff(path, axis=0), axis=1).max() / .1
        assert np.abs(np.diff(values, axis=0)).max() < 1.5 * moved
    square = BRICK * [.5, 1, 1]
    values = np.array([look([0, .03, -.1], square, Rotation.from_euler('xz', [a, 2 * a]).as_matrix()) for a in steps])
    assert np.abs(np.diff(values, axis=0)).max() < 1.5 * 2 * steps[1]


def test_the_frame_follows_the_camera():
    turn, origin = Rotation.from_euler('xyz', [.3, 1.1, -2.]).as_matrix(), np.array([.2, -.1, .3])
    for centre in ([.03, -.02, -.2], [.1, .1, .05]):
        moved = sight((BRICK + centre) @ turn.T + origin, turn @ centre + origin, origin, turn)
        np.testing.assert_allclose(moved, sight(BRICK + centre, np.array(centre), np.zeros(3), np.eye(3)), atol=2e-3)


def test_piece_and_goal_of_a_scene_use_it():
    pytest.importorskip('drjit')
    from types import SimpleNamespace
    from so101.control_model.live_amodal import LiveAmodal

    part = BRICK + [.02, 0, .01]
    scene = SimpleNamespace(library=SimpleNamespace(hull=lambda _: part), parts=[None], target_index=0, goal=np.array([.1, .2, -.003]), phrase='place',
                            _bodies=np.array([[[.2, .1, 0, 1, 0, 0, 0.]]]), _links=np.array([[[.2, 0, .3, 1, 0, 0, 0.]]]),
                            _rig=dict(camera=dict(link=0, pos=np.zeros(3), rot=np.eye(3)), wrist_fovy=61.))
    piece, goal = LiveAmodal(scene).sights(scene, 0)
    np.testing.assert_allclose(piece, sight(part + [.2, .1, 0], np.array([.22, .1, .01]), np.array([.2, 0, .3]), np.eye(3)))
    np.testing.assert_allclose(goal[:2], np.array([-.1, -.2]) / np.linalg.norm([.1, .2, .303]))


def small_model(box_sights):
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
    made.init_entity_modules(EntityModelConfig(box_sights=box_sights))
    return made


def test_trained_weights_continue_with_fresh_moments_only_where_the_meaning_changed():
    torch = pytest.importorskip('torch')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from stage_rolling_continuation import use_box_sights

    old, new = (torch.nn.ModuleDict({'model': small_model(kind)}) for kind in (False, True))
    optimizer = torch.optim.AdamW(old.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        sum((p ** 2).sum() for p in old.parameters()).backward()
        optimizer.step()
    state = dict(step=3, model={k: v.detach().clone() for k, v in old.named_parameters()}, optimizer=optimizer.state_dict(), log=dict(run_config={}))
    before = {k: v['exp_avg'].clone() for k, v in state['optimizer']['state'].items()}
    use_box_sights(state)
    new.load_state_dict(state['model'])
    names, again = list(state['model']), torch.optim.AdamW(new.parameters(), lr=1e-3)
    again.load_state_dict(state['optimizer'])
    changed = {'model.entity_numeric_proj.0.weight', 'model.entity_numeric_proj.0.bias', 'model.tracking_head.2.weight', 'model.tracking_head.2.bias'}
    for i, slot in again.state_dict()['state'].items():
        fresh = names[i] in changed
        assert int(slot['step']) == (0 if fresh else 3) and (not slot['exp_avg'].any() if fresh else torch.equal(slot['exp_avg'], before[i]))
    assert state['log']['box_sights'] and state['log']['run_config']['box_sights']
    with pytest.raises(ValueError):
        use_box_sights(state)

    def embed(made, boxes):
        n = len(boxes)
        blank, one = torch.zeros(n, 1), torch.ones(n, 1)
        return made._entity_embeddings(torch.zeros(n, 1, 8, dtype=torch.long), torch.ones(n, 1, 8), torch.tensor(np.array(boxes), dtype=torch.float32)[:, None],
                                       one, blank, blank, torch.zeros(n, 1, 3), one)

    places = [[0, 0, .2], [.02, .01, .2], [-.03, .02, .25]]
    boxes = [project(BRICK + np.array(p) * [1, -1, -1], np.zeros(3), np.eye(3), FOCAL, 'object') for p in places]
    with torch.no_grad():
        want, got = embed(old['model'], boxes), embed(new['model'], [look(p) for p in places])
        assert (got - want).abs().max() < .1 * want.std()
        feature, entity = torch.randn(2, 5, 8), torch.randn(2, 4, 16)
        (box, *rest), (ray, *others) = old['model']._tracking_predictions(feature, entity), new['model']._tracking_predictions(feature, entity)
    np.testing.assert_allclose(torch.linalg.vector_norm(ray[..., [0, 1, 5]], dim=-1), 1, atol=1e-6)
    np.testing.assert_allclose(.5 + FOCAL / 320 * ray[..., 0] / ray[..., 5], box[..., 0], atol=1e-5)
    np.testing.assert_allclose(.5 + FOCAL / 240 * ray[..., 1] / ray[..., 5], box[..., 1], atol=1e-5)
    assert torch.equal(ray[..., 2:5], box[..., 2:5]) and all(torch.equal(a, b) for a, b in zip(rest, others))


def test_the_loss_also_sees_forward_against_backward():
    torch = pytest.importorskip('torch')
    from so101.train_entity_sim import supervised_loss_terms

    z = torch.zeros(1, 2, 1)
    target = torch.zeros(1, 2, 1, SIGHT_SIZE)
    target[..., 5], target[..., 2] = -1., .1
    batch = dict(action_is_pad=torch.zeros(1, 2, dtype=torch.bool), future_visibility=z, future_center_valid=z + 1, future_shape_valid=z + 1, future_depth_m=z, future_depth_valid=z, future_box=target)
    losses = []
    for forward in (-1., 1.):
        guess = target[..., :6].clone()
        guess[..., 5] = forward
        losses.append(supervised_loss_terms((torch.zeros(1, 2, 6), guess, z, z, None), batch, torch.ones(1, 1, dtype=torch.bool), 'cpu', 1., 1., .1)['box_loss'].item())
    assert losses[0] == 0 < losses[1]
