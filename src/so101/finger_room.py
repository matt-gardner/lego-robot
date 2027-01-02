"""Which grasps leave no room for the fingers, asked for many at once before each is looked at by itself.

In a crowded pile most candidate grasps fail because a finger would stand in a neighbour when the jaws meet the piece. A grid of
cells, made once, tells for each place near the hand at which jaw angles it lies inside a finger. What is refused here
``grasp_continuation.fit`` would refuse as well.
"""
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from so101 import arm_planner as planner

CELL = .0005  # Metres.
CLOSING = 24  # Jaw angles at which ``Arm.contact`` asks whether the closing hand meets the piece.
FIXED = 1 << CLOSING  # The bit of the finger that stands still; the hinged one has a bit for each angle, widest first.
NEAR = .06  # Metres from a grasp within which points are asked about. ``fit`` asks about all, and most of what is in the way is near the fingertips.
GRIDS, KEPT = [], 2  # Grids made last, and how many are kept.
BLOCK, FIRST = 64, 16  # Options asked at once; and as many go to ``fit`` unasked, as mostly one of them fits and the grid takes half a second to make.


def touch_of(arm):
    return getattr(arm, 'touch', planner.TOUCH)


def box_planes(half):
    return np.c_[np.vstack([np.eye(3), -np.eye(3)]), -np.r_[half, half]], np.stack(np.meshgrid(*np.c_[-half, half], indexing='ij'), -1).reshape(-1, 3)


class Fingers:
    """Both fingers as a grid in the frame of the grasp site, shrunk as for loose neighbours. A cell has the bits of the jaw angles
    at which all of it lies inside a finger (``sure``), and of those at which some of it may (``maybe``)."""

    def __init__(self, arm):
        parts = []
        for number, jaw in enumerate(np.linspace(arm.opened, planner.CLOSED, CLOSING)):
            arm.hand_hits(np.zeros(3), np.eye(3), float(jaw), cKDTree([[9., 9., 9.]]))  # Fills ``arm.hands``.
            for link, kind, position, turn, shapes, radius in arm.shapes:
                if link not in planner.FINGERS or link == planner.FINGERS[0] and number:
                    continue
                if kind == 'mesh':
                    planes, corners = ConvexHull(shapes[1].points).equations, shapes[1].points
                else:  # Of other shapes only a box round them is known.
                    planes, corners = box_planes(np.asarray(shapes[1]) - touch_of(arm) if kind == 'box' else np.full(3, float(radius)))
                offset, base = arm.hands[float(jaw)][link]
                frame, at = base @ turn, offset + base @ position
                normals = planes[:, :3] @ frame.T
                planes = np.unique(np.c_[normals, planes[:, 3] - normals @ at].round(12), axis=0)
                parts.append((FIXED if link == planner.FINGERS[0] else 1 << number, kind in ('mesh', 'box'), planes, at + corners @ frame.T))
        self.low = np.min([corners.min(0) for *_, corners in parts], 0) - 2 * CELL  # With an empty rim, in which all places outside are looked up.
        self.size = np.ceil((np.max([corners.max(0) for *_, corners in parts], 0) - self.low) / CELL).astype(int) + 2
        self.sure, self.maybe = np.zeros(self.size, np.uint32), np.zeros(self.size, np.uint32)
        for bit, exact, planes, corners in parts:
            first, last = ((corners.min(0) - self.low) / CELL).astype(int) - 1, ((corners.max(0) - self.low) / CELL).astype(int) + 2
            block = tuple(slice(max(a, 0), b) for a, b in zip(first, last))
            x, y, z = (self.low[k] + (np.arange(self.size[k])[block[k]] + .5) * CELL for k in range(3))
            for cells, side in ((self.sure, -1), (self.maybe, 1)):
                if side < 0 and not exact:
                    continue
                room = side * (np.abs(planes[:, :3]).sum(1) * CELL / 2 + 1e-6) - planes[:, 3]  # How far a cell's middle may go along each normal.
                left = room - x[:, None, None] * planes[:, 0] - y[:, None] * planes[:, 1]
                up = planes[:, 2]
                flat, above, below = np.abs(up) < 1e-9, up >= 1e-9, up <= -1e-9
                high, low = (left[..., above] / up[above]).min(-1, initial=np.inf), (left[..., below] / up[below]).max(-1, initial=-np.inf)
                inside = (z >= low[..., None]) & (z <= high[..., None]) & (left[..., flat] >= 0).all(-1)[..., None]
                cells[block] |= inside * np.uint32(bit)
        self.strides = np.array([self.size[1] * self.size[2], self.size[2], 1])
        self.reach = float(np.linalg.norm(np.maximum(np.abs(self.low), np.abs(self.low + self.size * CELL)))) + 1e-3  # No finger point is farther from the grasp site.

    def places(self, sites, turns, points):
        """Which cell each point lies in, for each pose of the hand."""
        middle = sites.mean(0)  # Single precision near the hand is good to a tenth of the 1e-6 m by which cells are on the safe side.
        turns = turns.astype(np.float32)
        at = (points - middle).astype(np.float32) @ turns  # Row vectors times a rotation: into the hand's frame.
        at -= ((sites - middle).astype(np.float32)[:, None] @ turns) + self.low.astype(np.float32)
        at /= np.float32(CELL)
        np.maximum(at, 0, out=at)
        np.minimum(at, (self.size - 1).astype(np.float32), out=at)
        at = at.astype(np.int32)
        return at[..., 0] * int(self.strides[0]) + at[..., 1] * int(self.strides[1]) + at[..., 2]

    def bits(self, cells, places):
        return np.bitwise_or.reduce(cells.ravel()[places], axis=1, initial=0).astype(np.int64)


def grid_of(arm, grids, make):
    """The grid ``make(arm)`` for the arm's shapes, from ``grids`` if it is there: ``(shapes, grid)`` rows, the last used at the end.

    Each takes 67 MB and a second. Every command makes new ``shoving`` arms, but of the same few shapes; and no more than two are asked for at once, the arm's and the shover's.
    """
    at = next((i for i, (shapes, _) in enumerate(grids) if shapes is arm.shapes), None)
    row = (arm.shapes, make(arm)) if at is None else grids.pop(at)
    grids.append(row)
    del grids[:-KEPT]
    return row[1]


def fingers_of(arm):
    return grid_of(arm, GRIDS, Fingers)


def blocks(left, points):
    """The options ``left`` in parts that take little memory when each is asked about all ``points``: for a large plate all at once took 4 GB."""
    return np.array_split(left, int(len(left) * len(points) / 3e5) + 1)


def room(arm, options, own, points, steps=(40, 8, 2)):
    """``(free, first)`` for each option. ``free``: whether the fingers may have room, False only where one surely stands in one of ``points`` as the jaws meet the piece, whose points are ``own``. A few points answer most of it, so every 40th is asked first.

    ``first``: of the ``CLOSING`` jaw angles the number of the first at which a finger may meet the piece, ``CLOSING`` if none does; 0 where it was not asked."""
    others = getattr(arm, 'shover', None) or arm
    mine, theirs = fingers_of(arm), fingers_of(others)
    sites, turns = np.array([o[1] for o in options]), np.array([o[2] for o in options])
    beside = sites - np.array([o[3][:, 2] for o in options]) * touch_of(others)
    free, hit, at_contact = np.ones(len(options), bool), np.zeros(len(options), np.int64), np.full(len(options), FIXED)
    angle = np.zeros(len(options), int)
    for number, step in enumerate(steps):
        if not free.any():
            break
        some = points[::step]
        for left in blocks(np.flatnonzero(free), some):
            hit[left] |= theirs.bits(theirs.sure, theirs.places(beside[left], turns[left], some))
        free &= hit & FIXED == 0
        if not number and free.any():
            for left in blocks(np.flatnonzero(free), own):
                places = mine.places(sites[left], turns[left], own)
                sure, maybe = (np.where(b & FIXED, 1, b) for b in (mine.bits(mine.sure, places), mine.bits(mine.maybe, places)))
                angle[left] = [int(bit).bit_length() - 1 if bit else CLOSING for bit in maybe & -maybe]
                met, first = sure & -sure, maybe & -maybe  # The jaws meet the piece at one of the angles from ``first`` to ``met``.
                at_contact[left] = np.where(sure > 0, met | (met - first), FIXED)  # If never surely, ``fit`` has to say.
        free &= hit & at_contact != at_contact
    return free, angle


class Option(tuple):
    """A grasp as ``grasp_continuation`` lists them, which knows its list and its place there."""


def numbered(found):
    """The same list, its entries as ``Option``."""
    options = []
    for number, row in enumerate(found):
        option = Option(row)
        option.options, option.number = found, number  # Not the new list: each would hold all others in a circle, and a gigabyte of them pile up before Python clears such circles away.
        options.append(option)
    return options


class Roomy:
    """``roomy(number)``: ``(free, first)`` of ``room`` for one option, asked ``BLOCK`` at a time and only as far as one looks."""

    def __init__(self, arm, options, own, points):
        self.arm, self.options, self.own, self.points, self.known = arm, options, own, points, {}

    def __call__(self, number):
        if number < FIRST:
            return True, 0
        first = number - number % BLOCK
        if first not in self.known:
            some = self.options[first:first + BLOCK]
            sites = np.array([option[1] for option in some])
            around = lambda points, reach: points[((points > sites.min(0) - reach) & (points < sites.max(0) + reach)).all(1)]
            self.known[first] = room(self.arm, some, around(self.own, fingers_of(self.arm).reach), around(self.points, NEAR))
        free, angle = self.known[first]
        return bool(free[number - first]), int(angle[number - first])
