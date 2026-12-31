"""Which grasps leave no room for the fingers, asked for many at once before each is looked at by itself.

In a crowded pile most candidate grasps fail because a finger would stand in a neighbour when the jaws meet the piece. A grid of
cells, made once, tells for each place near the hand at which jaw angles it lies inside a finger. What is refused here
``grasp_continuation.fit`` would refuse as well.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from so101 import arm_planner as planner

CELL = .0005  # Metres.
CLOSING = 24  # Jaw angles at which ``Arm.contact`` asks whether the closing hand meets the piece.
FIXED = 1 << CLOSING  # The bit of the finger that stands still; the hinged one has a bit for each angle, widest first.
NEAR = .15  # Metres from a grasp within which points can be in the fingers at all.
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

    def places(self, sites, turns, points):
        """Which cell each point lies in, for each pose of the hand."""
        at = (points[None] - sites[:, None]) @ turns  # Row vectors times a rotation: into the hand's frame.
        at = np.clip((at - self.low) / CELL, 0, self.size - 1).astype(np.int64)
        return at @ self.strides

    def bits(self, cells, places):
        return np.bitwise_or.reduce(cells.ravel()[places], axis=1, initial=0).astype(np.int64)


@lru_cache(maxsize=16)
def fingers_of(arm):
    return Fingers(arm)


def room(arm, options, own, points, steps=(40, 8, 2)):
    """For each option whether the fingers may have room: False only where one surely stands in one of ``points`` as the jaws meet the piece, whose points are ``own``. A few points answer most of it, so every 40th is asked first."""
    others = getattr(arm, 'shover', None) or arm
    mine, theirs = fingers_of(arm), fingers_of(others)
    sites, turns = np.array([o[1] for o in options]), np.array([o[2] for o in options])
    beside = sites - np.array([o[3][:, 2] for o in options]) * touch_of(others)
    free, hit, at_contact = np.ones(len(options), bool), np.zeros(len(options), np.int64), np.full(len(options), FIXED)
    for number, step in enumerate(steps):
        some = points[::step]
        for left in np.array_split(np.flatnonzero(free), int(free.sum() * len(some) / 3e5) + 1):  # Not too much memory at once.
            hit[left] |= theirs.bits(theirs.sure, theirs.places(beside[left], turns[left], some))
        free &= hit & FIXED == 0
        if not number and free.any():
            left = np.flatnonzero(free)
            places = mine.places(sites[left], turns[left], own)
            sure, maybe = (np.where(b & FIXED, 1, b) for b in (mine.bits(mine.sure, places), mine.bits(mine.maybe, places)))
            met, first = sure & -sure, maybe & -maybe  # The jaws meet the piece at one of the angles from ``first`` to ``met``.
            at_contact[left] = np.where(sure > 0, met | (met - first), FIXED)  # If never surely, ``fit`` has to say.
        free &= hit & at_contact != at_contact
    return free


class Option(tuple):
    """A grasp as ``grasp_continuation`` lists them, which knows its list and its place there."""


def numbered(found):
    """The same list, its entries as ``Option``."""
    options = []
    for number, row in enumerate(found):
        option = Option(row)
        option.options, option.number = options, number
        options.append(option)
    return options


class Roomy:
    """``roomy(number)``: whether option ``number`` may have room, asked ``BLOCK`` at a time and only as far as one looks."""

    def __init__(self, arm, options, own, points):
        self.arm, self.options, self.own, self.points, self.known = arm, options, own, points, {}

    def __call__(self, number):
        if number < FIRST:
            return True
        first = number - number % BLOCK
        if first not in self.known:
            some = self.options[first:first + BLOCK]
            sites = np.array([option[1] for option in some])
            near = self.points[((self.points > sites.min(0) - NEAR) & (self.points < sites.max(0) + NEAR)).all(1)]
            self.known[first] = room(self.arm, some, self.own, near)
        return bool(self.known[first][number - first])
