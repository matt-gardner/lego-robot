"""What a real robot can be told about the piece and the goal: a direction, and a box in the wrist picture while it is in view.

For each of the two the policy gets eight numbers: the unit direction from the wrist camera (right, down, forward), the
box's middle, width and height as shares of the picture, and whether there is a box. That last one is not an input of its
own: it chooses between the box and a learned "no box" state.

The direction stands for the table view: it is always there, but only as good as that view. The box stands for what finds
the piece in the wrist picture: it surrounds the pixels that can be seen. The goal is a marked spot on the table, nothing
that could be found in a picture, so its box is the spot's projection. It stays when something covers the spot; the robot
could not tell. Neither says how a piece lies, how large it is or how far.

``command_numbers`` is the only place that makes these numbers, for training, corrections, validation and play alike.
``Errors`` says how far they are from the truth. All of it is repeatable: what lasts for a whole attempt follows from the
attempt's seed, what lasts for a stretch from the seed and the time, what flickers from the seed and the frame. So a window
of a recording and a running episode at the same moment get the same.
"""
from dataclasses import asdict, dataclass
import hashlib
import math

import numpy as np
from scipy.spatial.transform import Rotation

from so101.control_model.command import WRIST_CAMERA_FOV_Y_DEGREES

SIZE = 8  # x, y, z, middle across, middle down, width, height, whether there is a box.
WIDTH, HEIGHT, FPS = 320, 240, 30
FOCAL = HEIGHT / 2 / math.tan(math.radians(WRIST_CAMERA_FOV_Y_DEGREES) / 2)
IN_HAND = np.array([0., .018, .071])  # Where the middle of a held piece is, metres right, down and forward of the camera (middle of 60 recordings).
SPOT = {'push': .008, 'place': .010}  # Radius of the marked spot.
IN_FRONT = .001  # Metres in front of the lens; nearer points have no place in the picture.
MOST_DELAY = 3  # Frames. The arm of a shifted window only fits its history this far back.
LABEL_FRAMES = 5, 11, 17, 24, 30, 36, 43, 49  # Steps of a window whose visible box is known for training.
JAW = 5


@dataclass(frozen=True)
class Errors:
    """How the numbers differ from the truth. Zero everywhere: exact. The values to train with are guesses until the real rig is measured."""
    place_mm: float = 0.  # Spread of a fixed error of the place in the table view, for each axis; for the goal along the table.
    turn_deg: float = 0.  # Spread of a fixed error of the camera's mounting, about each axis; the same for piece and goal.
    jitter_deg: float = 0.  # Spread of the direction from frame to frame.
    hidden_mm: float = 0.  # The table view loses the piece while the hand is this near over it: the direction then points to its last known place.
    loss_s: float = 0.  # How long the robot goes on believing that it holds a piece it has lost.
    edge_px: float = 0.  # Spread of each edge of the piece's box, in pixels,
    edge_share: float = 0.  # and as a share of the box's side.
    least_px: int = 30  # Fewer visible pixels give no box.
    gone: float = 0.  # Share of the time in which a box is missing though the piece is in view,
    gone_s: float = .5  # in stretches of this length.
    neighbour: float = 0.  # Share of the time in which the box is a neighbour's,
    neighbour_s: float = .5  # in stretches of this length.
    delay: int = 0  # The box is up to this many frames old, fixed for an attempt.

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} cannot be {value}')
        if self.delay > MOST_DELAY or self.delay != int(self.delay):
            raise ValueError(f'a box can be 0 to {MOST_DELAY} whole frames old')
        if self.gone > 1 or self.neighbour > 1 or self.gone_s <= 0 or self.neighbour_s <= 0 or self.least_px < 1:
            raise ValueError('shares lie from 0 to 1, stretches have a length, and a box needs a pixel')


def rng(seed, *what):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(':'.join(map(str, (seed, *what))).encode()).digest()[:8], 'big'))


def in_stretch(seed, what, frame, share, seconds):
    """Whether ``frame`` lies in one of the stretches that take up ``share`` of the time. Where they begin differs between attempts."""
    if not share:
        return False
    length = max(1, round(seconds * FPS))
    return bool(rng(seed, what, (frame + int(rng(seed, what, 'from').integers(length))) // length).random() < share)


class Belief:
    """What the robot knows between looks: where the table view last saw the piece, and whether something is in its jaws.

    It never uses the simulator's word for either. The jaws hold something when they are told to close all the way, stand
    still, and stay open further than that. (Open jaws also stay up to a degree wider than told, by friction, so the command
    has to be the closed one. This saw 99.5% of the held moments of 240 recordings.) Give it every observation of an
    attempt once, in order.
    """
    STALL, STILL, SHUT, FRAMES = math.radians(.7), math.radians(.3), math.radians(3.), 3

    def __init__(self, closed, errors=Errors()):
        """``closed``: the jaws' angle when shut, the lower end of the joint's range."""
        self.closed, self.errors, self.held, self.place = closed, errors, False, None
        self.before, self.firm, self.slack = None, 0, 0

    def step(self, piece, hand, jaw, told):
        """One observation: the piece's pose (x, y, z, w, x, y, z), the place between the jaws, the jaws' measured and commanded angle."""
        shut, firm = told < self.closed + self.SHUT, jaw - told > self.STALL
        still = self.before is None or abs(jaw - self.before) < self.STILL
        self.before = jaw
        if self.held:
            self.slack = 0 if firm else self.slack + 1
            if not shut or self.slack > self.errors.loss_s * FPS:
                self.held, self.firm = False, 0
                self.place = np.concatenate([hand, [np.nan] * 4])  # Where it let go, until the table view sees the piece again.
        else:
            self.firm = self.firm + 1 if shut and firm and still else 0
            if self.firm >= self.FRAMES:
                self.held, self.slack = True, 0
        if not self.held and (self.place is None or math.hypot(piece[0] - hand[0], piece[1] - hand[1]) * 1e3 >= self.errors.hidden_mm):
            self.place = np.array(piece, float)
        return self


def camera_frame(link, rig):
    """The wrist camera's place and its axes right, down and forward as columns, from the pose of the link it sits on."""
    turn = Rotation.from_quat(np.roll(link[3:], -1)).as_matrix()
    return link[:3] + turn @ np.asarray(rig['pos'], float), turn @ np.asarray(rig['rot'], float) * [1., -1., -1.]


def between_jaws(link, rig):
    origin, frame = camera_frame(link, rig)
    return origin + frame @ IN_HAND


def middle_of(place, middle):
    """The middle of the piece's shape in the world; ``place`` is its pose, or a bare point where nothing says how it lies."""
    if np.isnan(place[3]):
        return np.array(place[:3])
    return place[:3] + Rotation.from_quat(np.roll(place[3:], -1)).as_matrix() @ middle


def box_of_pixels(mask, least=1):
    """``[x0, y0, x1, y1]`` around the marked pixels, in pixels, or None."""
    if mask is None or mask.sum() < least:
        return None
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return np.array([columns[0], rows[0], columns[-1] + 1, rows[-1] + 1], float)


def box_of_spot(points):
    """The box around the marked spot's outline, given in the camera's frame with its middle first, cut to the picture. None unless its middle is in the picture."""
    front = points[points[:, 2] > IN_FRONT]
    if points[0, 2] <= IN_FRONT:
        return None
    pixels = front[:, :2] / front[:, 2:] * FOCAL + [WIDTH / 2, HEIGHT / 2]
    if not (0 <= pixels[0, 0] < WIDTH and 0 <= pixels[0, 1] < HEIGHT):
        return None
    return cut([*pixels.min(0), *pixels.max(0)])


def cut(box):
    x0, y0, x1, y1 = box
    x0, x1, y0, y1 = max(x0, 0.), min(x1, float(WIDTH)), max(y0, 0.), min(y1, float(HEIGHT))
    return np.array([x0, y0, x1, y1]) if x1 - x0 >= 1 and y1 - y0 >= 1 else None


def numbers(direction, box):
    """The eight numbers. Without a box the last five are zero."""
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    if box is None:
        return (*direction.tolist(), 0., 0., 0., 0., 0.)
    x0, y0, x1, y1 = box
    return (*direction.tolist(), (x0 + x1) / 2 / WIDTH, (y0 + y1) / 2 / HEIGHT, (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT, 1.)


def spot_points(goal, radius):
    angle = np.arange(64) * np.pi / 32
    return np.concatenate([[goal], goal + radius * np.stack([np.cos(angle), np.sin(angle), np.zeros(64)], 1)])


def command_numbers(frame, link, rig, belief, middle, goal=None, radius=None, *, pixels, neighbour=None, errors=Errors(), seed=0):
    """What the policy is told at ``frame``: one tuple of eight numbers for the piece and, if there is one, for the goal.

    ``link``: pose of the camera's link now. ``belief``: a ``Belief`` that has seen every observation up to now. ``middle``:
    of the piece's shape in its own frame. ``pixels(age)``: the mask of the piece's visible pixels ``age`` frames ago; it is
    asked for once, with the attempt's delay. ``neighbour(age)``: the same of a piece beside it, or None. The box is measured
    in the picture of that time, the direction is worked out from where the arm is now.
    """
    origin, axes = camera_frame(link, rig)
    fixed = rng(seed, 'fixed')
    shift, goal_shift = fixed.normal(size=3) * errors.place_mm / 1e3, np.r_[fixed.normal(size=2) * errors.place_mm / 1e3, 0.]
    mounting = Rotation.from_rotvec(np.radians(fixed.normal(size=3) * errors.turn_deg)).as_matrix()
    age = min(int(fixed.integers(errors.delay + 1)), frame) if errors.delay else 0
    now = rng(seed, 'frame', frame)
    jitter = [Rotation.from_rotvec(np.radians(now.normal(size=3) * errors.jitter_deg)).as_matrix() for _ in range(2)]
    if belief.held:
        direction = IN_HAND  # The robot knows its own hand: no error of the table view or the mounting's.
    else:
        direction = jitter[0] @ mounting @ ((middle_of(belief.place, middle) + shift - origin) @ axes)
    box = None
    if not in_stretch(seed, 'gone', frame, errors.gone, errors.gone_s):
        if neighbour is not None and in_stretch(seed, 'neighbour', frame, errors.neighbour, errors.neighbour_s):
            box = box_of_pixels(neighbour(age), errors.least_px)
        if box is None:  # Also with no neighbour in view.
            box = box_of_pixels(pixels(age), errors.least_px)
    if box is not None and (errors.edge_px or errors.edge_share):
        side = np.tile(box[2:] - box[:2], 2)
        box = cut(box + now.normal(size=4) * np.hypot(errors.edge_px, errors.edge_share * side))
    found = [numbers(direction, box)]
    if goal is not None:
        outline = (spot_points(np.asarray(goal, float) + goal_shift, radius) - origin) @ axes @ (jitter[1] @ mounting).T
        found.append(numbers(outline[0], box_of_spot(outline)))
    return found


def true_numbers(links, rig, middles, goal=None, radius=None, masks=None, known=(), least=Errors.least_px):
    """What to predict for each of some later moments, without any error: ``[moments, 1 or 2, SIZE]`` and which boxes are known.

    ``middles``: the piece's middle at each moment. ``masks``: its visible pixels at the moments ``known``.
    """
    found, sure = np.zeros((len(links), 1 if goal is None else 2, SIZE), np.float32), np.zeros((len(links), 1 if goal is None else 2), np.float32)
    at = {int(i): mask for i, mask in zip(known, () if masks is None else masks, strict=True)}
    for i, link in enumerate(links):
        origin, axes = camera_frame(link, rig)
        found[i, 0] = numbers((middles[i] - origin) @ axes, box_of_pixels(at.get(i), least))
        sure[i, 0] = i in at
        if goal is not None:
            outline = (spot_points(np.asarray(goal, float), radius) - origin) @ axes
            found[i, 1], sure[i, 1] = numbers(outline[0], box_of_spot(outline)), 1.
    return found, sure
