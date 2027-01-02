"""About how far the piece still lies from the goal: one number, worked out inside the model from what it is told anyway.

Matt, Dec 30: "Just give an approximate distance between the piece and the target". So a distance along the table and no direction.
It comes ONLY from the two told directions (``seen_command``), the measured joints of the newest frame and the table's height;
nothing of the simulator can reach it, and training, corrections, panels, play and the simulator page cannot differ in it.
Approximate, because nobody tells how high the piece's middle is: ``HEIGHT`` above the table is assumed, right to 1-3 mm for
flat pieces, wrong by centimetres for one that stands. While the piece is held, its direction is that of the place between the
jaws, which the robot knows; then that place counts and no height is assumed. Where a direction does not meet the table the
model gets a learned "no distance". Grasp and view have no goal, so there is no token to give it to.
The constants stand in the model's settings (``EntityModelConfig.told_distance``): a checkpoint carries its own arm and
normalization, and code that does not know the setting refuses it.
"""
import torch

from so101.control_model.seen_command import IN_HAND

HEIGHT, TABLE = .003, -.003  # Metres: the piece's middle over the table, the table in the arm's frame.
SIZE = 4  # What the number is given as, see ``shown``.
FLAT, FARTHEST = .02, .6  # A direction less steep than this, or meeting the table farther from the camera (metres), says nothing.
SAME = 1e-4  # The told direction of a held piece is a constant.
KEYS = 'goal_tokens', 'state_mean', 'state_std', 'steps', 'turns', 'axes', 'camera_pos', 'camera_rot'


def settings(robot, rig, goal_tokens, normalization):
    """The constants for one arm (``off_path.RobotGeometry``), its wrist camera (``wrist_rig``) and one normalization."""
    count = rig['link'] + 1
    if not count <= 5:
        raise ValueError('the camera has to sit before the jaws, whose unit is another one')
    return dict(goal_tokens=[int(t) for t in goal_tokens], state_mean=[float(v) for v in normalization['state_mean'][:count]], state_std=[float(v) for v in normalization['state_std'][:count]],
                steps=[[float(v) for v in step] for step, _ in robot.steps[:count]], turns=[[[float(v) for v in row] for row in turn] for _, turn in robot.steps[:count]], axes=[[float(v) for v in axis] for axis in robot.axes[:count]],
                camera_pos=[float(v) for v in rig['pos']], camera_rot=[[float(v) for v in row] for row in rig['rot']])


def check(found):
    if set(found) != set(KEYS):
        raise ValueError(f'the told distance needs exactly {sorted(KEYS)}')
    count = len(found['steps'])
    if not found['goal_tokens'] or any(len(found[key]) != count for key in ('state_mean', 'state_std', 'turns', 'axes')) or not all(v > 0 for v in found['state_std']):
        raise ValueError('the constants of the told distance do not fit together')


def camera(found, state):
    """The wrist camera's place and its axes right, down and forward as columns, from normalized joints ``[B, 6]``."""
    make = lambda key: torch.tensor(found[key], dtype=torch.float32, device=state.device)
    steps, turns, axes = make('steps'), make('turns'), make('axes')
    angles = torch.deg2rad(state[:, :len(steps)].float() * make('state_std') + make('state_mean'))
    place, base = state.new_zeros(len(state), 3, dtype=torch.float32), torch.eye(3, device=state.device).expand(len(state), 3, 3)
    for i, axis in enumerate(axes):
        x, y, z = axis.unbind()
        none = torch.zeros_like(x)
        cross = torch.stack((none, -z, y, z, none, -x, -y, x, none)).reshape(3, 3)
        sine, cosine = torch.sin(angles[:, i])[:, None, None], torch.cos(angles[:, i])[:, None, None]
        place = place + base @ steps[i]
        base = base @ turns[i] @ (torch.eye(3, device=state.device) + sine * cross + (1 - cosine) * (cross @ cross))
    return place + base @ make('camera_pos'), base @ make('camera_rot') * torch.tensor([1., -1., -1.], device=state.device)


def goal_rows(found, role_tokens, role_mask, there):
    """Which entity is the goal, ``[B, E]``: by its word, as it is tokenized (``goal_tokens``, 0 where nothing is)."""
    words = role_tokens * role_mask.to(role_tokens.dtype)
    return (words == torch.tensor(found['goal_tokens'], dtype=words.dtype, device=words.device)).all(-1) & there.bool()


def distance(found, told, state, goal, there):
    """Millimetres from piece to goal along the table ``[B]``, and whether it is known. ``told``: ``[B, E, 8]``, ``state``: normalized joints now."""
    with torch.autocast(told.device.type, enabled=False):
        origin, axes = camera(found, state)
        piece = there.bool() & ~goal
        both = goal.any(1) & (piece.sum(1) == 1)
        rows = torch.arange(len(told), device=told.device)
        views = torch.stack([told[rows, which.float().argmax(1), :3].float() for which in (piece, goal)], 1)
        rays = views @ axes.transpose(1, 2)
        level = torch.tensor([TABLE + HEIGHT, TABLE], device=told.device) - origin[:, 2:3]
        steep = rays[..., 2] < -FLAT
        far = level / torch.where(steep, rays[..., 2], -torch.ones_like(level))
        points = origin[:, None] + far[..., None] * rays
        met = steep & (far > 0) & (far < FARTHEST)
        hand = torch.tensor(IN_HAND, dtype=torch.float32, device=told.device)
        held = (views[:, 0] - hand / hand.norm()).abs().amax(1) < SAME
        place = torch.where(held[:, None], origin + axes @ hand, points[:, 0])
        known = both & (met[:, 0] | held) & met[:, 1]
        return torch.where(known, 1000 * (points[:, 1] - place)[:, :2].norm(dim=1), torch.zeros_like(far[:, 0])), known


def shown(mm, known):
    """The one number in three fixed forms, fine near the goal and bounded or slow far away, and whether there is none: ``[B, 4]``."""
    return torch.stack((torch.log1p(mm / 5) / 3, mm.clamp(max=40) / 40, mm.clamp(max=15) / 15, (~known).float()), 1)
