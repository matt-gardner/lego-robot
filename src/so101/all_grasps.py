"""All pieces of a pile that can be grasped from one place of the robot, each with its good grasps, and robot places from which to look.

In a crowded pile most candidate grasps fail because the fixed jaw would stand in a neighbour. That part of the hand does not
move with the jaws, so it is asked first, for all candidates of a piece at once: the neighbours' points are looked up in a
grid of cells that lie wholly inside its shapes, as ``fit`` takes them. So what is left out here ``fit`` would refuse as
well; the rest goes through ``fit`` itself. The answers are ``fit``'s, only sooner.
"""
from functools import lru_cache
import math

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from so101 import arm_planner as planner
from so101 import grasp_continuation as grasping

FINE_LEANS = tuple(math.radians(d) for d in (0, -7.5, 7.5, -15, 15, -22.5, 22.5, -30, 30, -37.5, 37.5, -45, 45, -52.5, -60))
FINE_TURNS = tuple(math.radians(d) for d in (0, 6))  # Between the way the jaws close and the piece's sides. At 12 degrees 2 of 27 pieces were lifted without disturbing others, at 6 degrees 10 of 34.
FIXED, CELL = 4, .0004  # The link with the fixed jaw; metres.
NEIGHBOURS = .045  # Metres from a piece's middle within which others' points are asked first; ``fit`` asks all.
PATIENCE = 100  # Candidates of one kind that leave room for the fixed jaw: 127 of 133 pieces that a usual grasp fits had one among so many.
APART = .004, math.radians(10)  # Two grasps of a piece closer than both are one.
BAND = .15, .36  # Metres from the robot's foot within which a piece's middle must lie.
MIDDLE = .19, .27  # Metres from the foot to the middle of a pile that is to lie in the band as a whole.


class Solid:
    """The fixed jaw and the body of the hand as a grid of ``CELL``, in the frame of the grasp site: a cell counts only if all of it lies inside one of the shapes, shrunk as for loose neighbours."""

    def __init__(self, arm):
        arm.hand_hits(np.zeros(3), np.eye(3), float(arm.opened), cKDTree([[9., 9., 9.]]))  # Fills ``arm.hands``.
        offset, base = arm.hands[float(arm.opened)][FIXED]
        parts = []
        for link, kind, position, turn, shapes, _ in arm.shapes:
            if link != FIXED:
                continue
            if kind == 'mesh':
                planes, corners = ConvexHull(shapes[1].points).equations, shapes[1].points
            elif kind == 'box':
                half = np.asarray(shapes[1]) - arm.touch
                planes, corners = np.c_[np.vstack([np.eye(3), -np.eye(3)]), -np.r_[half, half]], np.stack(np.meshgrid(*np.c_[-half, half], indexing='ij'), -1).reshape(-1, 3)
            else:
                continue
            frame, at = base @ turn, offset + base @ position
            normals = planes[:, :3] @ frame.T
            parts.append((normals, planes[:, 3] - normals @ at, at + corners @ frame.T))
        self.low = np.min([corners.min(0) for *_, corners in parts], 0)
        self.size = np.ceil((np.max([corners.max(0) for *_, corners in parts], 0) - self.low) / CELL).astype(int) + 1
        self.cells = np.zeros(self.size, bool)
        for normals, offsets, corners in parts:
            first, last = ((corners.min(0) - self.low) / CELL).astype(int), np.minimum(((corners.max(0) - self.low) / CELL).astype(int) + 1, self.size)
            axes = [self.low[k] + (np.arange(first[k], last[k]) + .5) * CELL for k in range(3)]
            middles = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
            inside = (middles @ normals.T + offsets <= -np.abs(normals).sum(1) * CELL / 2 - 1e-7).all(-1)
            self.cells[tuple(slice(a, b) for a, b in zip(first, last))] |= inside
        self.reach = float(np.linalg.norm(np.maximum(np.abs(self.low), np.abs(self.low + self.size * CELL))))

    def holds(self, sites, turns, points):
        """For each hand pose whether one of ``points`` lies in a cell."""
        local = (points[None] - sites[:, None]) @ turns  # Row vectors times a rotation: into the hand's frame.
        at = np.floor((local - self.low) / CELL).astype(np.int32)
        inside = ((at >= 0) & (at < self.size)).all(-1)
        found = np.zeros(len(sites), bool)
        which, point = np.nonzero(inside)
        found[which[self.cells[tuple(at[which, point].T)]]] = True
        return found


@lru_cache(maxsize=16)
def solid(arm):
    return Solid(arm)


class Pile:
    """A scene's points with the piece that each belongs to, so that a piece's neighbours are found without collecting them anew."""

    def __init__(self, scene):
        self.scene = scene
        self.points = np.vstack([*scene.clouds, *scene.wall_points])
        self.owner = np.repeat(np.r_[np.arange(len(scene.clouds)), np.full(len(scene.wall_points), -1)], [len(c) for c in (*scene.clouds, *scene.wall_points)])

    def beside(self, target, reach=NEIGHBOURS):
        centre = self.scene.centre(target)
        return self.points[(self.owner != target) & (np.abs(self.points - centre) < reach).all(1)]


def jaw_free(arm, options, points, steps=(40, 8, 2)):
    """For each option whether the fixed jaw may stand there: False only where it surely stands in one of ``points``. A few of them answer most of it, so every 40th is asked first."""
    hand = solid(arm)
    sites = np.array([o[1] - o[3][:, 2] * arm.touch for o in options])
    turns = np.array([o[2] for o in options])
    free = np.ones(len(options), bool)
    for step in steps:
        some = points[::step]
        for left in np.array_split(np.flatnonzero(free), int(free.sum() * len(some) / 1e6) + 1):  # Not too much memory at once.
            if len(left):
                free[left] = ~hand.holds(sites[left], turns[left], some)
    return free


def finer(arm, scene, target, toward, seed, askew):
    """Options with finer leans and the jaws ``askew`` radians from the piece's sides, either way, least lean first."""
    cloud, piece, found = scene.clouds[target], planner.rotation(scene.poses[target][3:]), []
    for pitch in FINE_LEANS:
        lean = arm.lean(seed, pitch)
        axes, leant = lean.T @ piece, cloud @ lean
        for x, y in axes[:2, np.linalg.norm(axes[:2], axis=0) > .5].T:
            for more in dict.fromkeys((askew, -askew)):
                for half in (0., math.pi):
                    heading = math.atan2(y, x) + half + more
                    sites = [lean @ local for local in planner.grasp_sites(leant, heading, planner.TABLE_Z if abs(pitch) < .05 else None)]
                    if not sites:
                        continue
                    turn = lean @ planner.rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
                    turned = grasping.LEVER * grasping.turn_between(grasping.quaternion(turn), toward[3:])
                    found += [(float(np.linalg.norm(site - toward[:3]) + turned), site, turn, lean, heading, pitch) for site in sites]
    return sorted(found, key=lambda option: (abs(option[5]), option[0]))


def candidates(arm, scene, target, toward, fine=True):
    """Yields ``(seed, options)`` in the order in which they should be tried: those of recordings, then finer leans, then jaws more and more askew. Made only when asked for."""
    seed, options = grasping.recorded_grasps(arm, scene, target, toward)
    yield seed, options
    if fine:
        for askew in FINE_TURNS:
            yield seed, finer(arm, scene, target, toward, seed, askew)


def like(one, other):
    return np.linalg.norm(one[1] - other[1]) < APART[0] and grasping.turn_between(grasping.quaternion(one[2]), grasping.quaternion(other[2])) < APART[1]


def in_band(scene, target, band=BAND):
    x, y = scene.centre(target)[:2]
    return band[0] <= math.hypot(x, y) <= band[1] and abs(math.atan2(y, x)) <= planner.AZIMUTH


def grasps_of(arm, pile, target, toward=None, fine=True, most=1, patience=PATIENCE):
    """Up to ``most`` different grasps of a piece, best first, as ``(option, fit's answer)``. ``toward``: a hand pose, site and quaternion, which they shall be near to; without it right over the piece, turned as at home.

    Of each kind of candidates ``patience`` are asked whether they fit; ``math.inf`` for all of them.
    """
    scene = pile.scene
    toward = np.r_[scene.centre(target), arm.site(arm.home)[3:]] if toward is None else toward
    fingers, obstacles, points, found = arm.shover or arm, None, pile.beside(target), []
    for seed, options in candidates(arm, scene, target, toward, fine):
        for number, i in enumerate(np.flatnonzero(jaw_free(fingers, options, points)) if options else ()):
            if number >= patience:
                break
            if any(like(options[i], option) for option, _ in found):
                continue
            obstacles = obstacles or grasping.Obstacles(scene, target)
            answer = grasping.fit(arm, obstacles, options[i], seed)
            if answer is not None:
                found.append((options[i], answer))
                if len(found) == most:
                    return found
    return found


def graspable(arm, scene, targets=None, fine=True, most=1, under=3, patience=PATIENCE):
    """``{piece: [(option, fit's answer), ...]}`` for every piece in the band, with at most ``under`` others partly above it, that has a grasp."""
    pile = Pile(scene)
    targets = [i for i in (range(len(scene.clouds)) if targets is None else targets) if in_band(scene, i) and planner.covered(scene, i) <= under]
    return {i: found for i in targets if (found := grasps_of(arm, pile, i, None, fine, most, patience))}


def robot_places(arm, parts, poses, walls, rng, count=4, tries=40):
    """Up to ``count`` scenes of one pile as seen by a robot at different sides of it, near enough for all of the pile. The pile is turned instead of the robot. Yields ``(scene, placement)``."""
    flat = planner.Scene(parts, poses, [])
    middles = np.array([flat.centre(i)[:2] for i in range(len(poses))])
    middle, start, made = int(np.linalg.norm(middles - np.median(middles, 0), axis=1).argmin()), rng.uniform(-math.pi, math.pi), 0
    for number in range(tries):
        turn = (start + number * math.radians(137.5) + math.pi) % (2 * math.pi) - math.pi  # Each as far as can be from all before.
        placement = dict(target_azimuth_rad=float(rng.uniform(-1., 1.)), target_radius_m=float(rng.uniform(*MIDDLE)), pile_turn_rad=float(turn))
        scene = planner.place_scene(parts, poses, walls, middle, *placement.values())
        if planner.base_is_clear(arm, scene):
            yield scene, placement
            made += 1
            if made == count:
                return
