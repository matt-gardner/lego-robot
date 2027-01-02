"""All pieces of a pile that can be grasped from one place of the robot, each with its good grasps, and robot places from which to look.

In a crowded pile most candidate grasps fail because a finger would stand in a neighbour when the jaws meet the piece. That is
asked first, for all candidates of a piece at once: a grid of cells, made once, tells for each place near the hand at which jaw
angles it lies inside a finger. What is refused here ``fit`` would refuse as well; the rest goes through ``fit`` itself. The
answers are ``fit``'s, only sooner.
"""
import math

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from so101 import arm_planner as planner
from so101 import finger_room
from so101 import grasp_continuation as grasping

FINE_LEANS = tuple(math.radians(d) for d in (0, -7.5, 7.5, -15, 15, -22.5, 22.5, -30, 30, -37.5, 37.5, -45, 45, -52.5, -60))
FINE_TURNS = tuple(math.radians(d) for d in (0, 6))  # Between the way the jaws close and the piece's sides. At 12 degrees 5 of 34 pieces were lifted without disturbing others, at 6 degrees 11 of 39.
LAST_TURNS = (*FINE_TURNS, math.radians(12))  # For one ordered piece that no usual grasp fits.
OPEN, OPEN_STEP, HOLD = .02, .004, .008  # Metres: room beside a piece that counts as free; difference of it that counts; how far from the grasp site a piece's surface is looked at.
CELL = .0005  # Metres.
CLOSING = 24  # Jaw angles at which ``Arm.contact`` asks whether the closing hand meets the piece.
FIXED = 1 << CLOSING  # The bit of the finger that stands still; the hinged one has a bit for each angle, widest first.
GRIDS = []  # Made last, see ``finger_room.grid_of``.
NEIGHBOURS = .045  # Metres from a piece's middle within which others' points are asked first; ``fit`` asks all.
APART = .004, math.radians(10)  # Two grasps of a piece closer than both are one.
BAND = .15, .36  # Metres from the robot's foot within which a piece's middle must lie.
MIDDLE = .19, .27  # Metres from the foot to the middle of a pile that is to lie in the band as a whole.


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
                    planes, corners = box_planes(np.asarray(shapes[1]) - arm.touch if kind == 'box' else np.full(3, float(radius)))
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


def fingers_of(arm):
    return finger_room.grid_of(arm, GRIDS, Fingers)


class Pile:
    """A scene's points with the piece that each belongs to, so that a piece's neighbours are found without collecting them anew."""

    def __init__(self, scene):
        self.scene = scene
        self.points = np.vstack([*scene.clouds, *scene.wall_points])
        self.owner = np.repeat(np.r_[np.arange(len(scene.clouds)), np.full(len(scene.wall_points), -1)], [len(c) for c in (*scene.clouds, *scene.wall_points)])

    def beside(self, target, reach=NEIGHBOURS):
        """Points of other pieces, walls and the table near a piece."""
        centre = self.scene.centre(target)
        return np.vstack([self.points[(self.owner != target) & (np.abs(self.points - centre) < reach).all(1)], planner.table_points(centre)])


def room(arm, options, own, points, steps=(40, 8, 2)):
    """For each option whether the fingers may have room: False only where one surely stands in one of ``points`` as the jaws meet the piece, whose points are ``own``. A few points answer most of it, so every 40th is asked first."""
    others = arm.shover or arm
    mine, theirs = fingers_of(arm), fingers_of(others)
    sites, turns = np.array([o[1] for o in options]), np.array([o[2] for o in options])
    beside = sites - np.array([o[3][:, 2] for o in options]) * others.touch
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


def facing(arm, centre, seed):
    """``seed`` with the base turned toward a piece that is too far out for an upright hand. Leans are in the plane of the arm, so it must point there."""
    for share in (.9, .8, .7, .6, .5):
        start = arm.ik([*(share * np.asarray(centre[:2])), max(centre[2], planner.TABLE_Z + .015)], 0., arm.home)
        if start is not None:
            return np.r_[start[0], seed[1:]]
    return seed


def candidates(arm, scene, target, toward, fine=True):
    """Yields ``(seed, options)`` in the order in which they should be tried: those of recordings, then finer leans, then jaws more and more askew. Made only when asked for."""
    seed, options = grasping.recorded_grasps(arm, scene, target, toward, finer=False)
    yield seed, options
    if fine:
        if np.array_equal(seed[:5], arm.home[:5]):  # No upright hand gets there.
            seed = facing(arm, scene.centre(target), seed)
        for askew in FINE_TURNS:
            yield seed, finer(arm, scene, target, toward, seed, askew)


def openness(scene, target, sites):
    """How free the piece is where a hand at each of ``sites`` takes hold of it: metres from its surface there to the nearest other piece or wall beside or above, ``OPEN`` at most."""
    cloud, others = scene.clouds[target], scene.others(target)
    others = others[((others > cloud.min(0) - OPEN) & (others < cloud.max(0) + OPEN)).all(1)]
    free = np.full(len(cloud), OPEN)
    if len(others):
        for number, near in enumerate(cKDTree(others).query_ball_point(cloud, OPEN)):
            beside = others[near]
            beside = beside[beside[:, 2] > cloud[number, 2] - .001]  # What lies below is in no finger's way.
            if len(beside):
                free[number] = np.linalg.norm(beside - cloud[number], axis=1).min()
    own = cKDTree(cloud)
    gap, nearest = own.query(sites)
    return np.array([free[near].mean() if near else free[one] for near, one in zip(own.query_ball_point(sites, np.maximum(HOLD, gap + .001)), nearest)])


def exposed_first(arm, scene, target, toward, turns=LAST_TURNS):
    """``(seed, options)`` like ``recorded_grasps``, but of finer leans and jaws askew, without those whose fingers have no room. Where the piece is exposed comes first; where it is as free, least askew and least leaning."""
    start = arm.ik([*scene.centre(target)[:2], max(scene.centre(target)[2], planner.TABLE_Z + .015)], 0., arm.home)
    seed = np.r_[arm.home[:5], 0.] if start is None else np.r_[start, 0.]
    if start is None:
        seed = facing(arm, scene.centre(target), seed)
    options = [(askew, option) for askew in turns for option in finer(arm, scene, target, toward, seed, askew)]
    if not options:
        return seed, []
    free = room(arm, [option for _, option in options], scene.clouds[target], Pile(scene).beside(target))
    options = [options[i] for i in np.flatnonzero(free)]
    if not options:
        return seed, []
    steps = np.round(openness(scene, target, np.array([option[1] for _, option in options])) / OPEN_STEP)
    order = sorted(range(len(options)), key=lambda i: (-steps[i], options[i][0], abs(options[i][1][5]), options[i][1][0]))
    return seed, [options[i][1] for i in order]


def like(one, other):
    return np.linalg.norm(one[1] - other[1]) < APART[0] and grasping.turn_between(grasping.quaternion(one[2]), grasping.quaternion(other[2])) < APART[1]


def in_band(scene, target, band=BAND):
    x, y = scene.centre(target)[:2]
    return band[0] <= math.hypot(x, y) <= band[1] and abs(math.atan2(y, x)) <= planner.AZIMUTH


def grasps_of(arm, pile, target, toward=None, fine=True, most=1):
    """Up to ``most`` different grasps of a piece, best first, as ``(option, fit's answer)``. ``toward``: a hand pose, site and quaternion, which they shall be near to; without it right over the piece, turned as at home."""
    scene = pile.scene
    toward = np.r_[scene.centre(target), arm.site(arm.home)[3:]] if toward is None else toward
    obstacles, points, found = None, pile.beside(target), []
    for seed, options in candidates(arm, scene, target, toward, fine):
        for i in np.flatnonzero(room(arm, options, scene.clouds[target], points)) if options else ():
            if any(like(options[i], option) for option, _ in found):
                continue
            obstacles = obstacles or grasping.Obstacles(scene, target)
            answer = grasping.fit(arm, obstacles, options[i], seed)
            if answer is not None:
                found.append((options[i], answer))
                if len(found) == most:
                    return found
    return found


def graspable(arm, scene, targets=None, fine=True, most=1, under=3):
    """``{piece: [(option, fit's answer), ...]}`` for every piece in the band, with at most ``under`` others partly above it, that has a grasp."""
    pile = Pile(scene)
    targets = [i for i in (range(len(scene.clouds)) if targets is None else targets) if in_band(scene, i) and planner.covered(scene, i) <= under]
    return {i: found for i in targets if (found := grasps_of(arm, pile, i, None, fine, most))}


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
