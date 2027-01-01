"""Scripted SO-101 motion planning on a settled pile, in the robot frame (base axis at the origin).

Planning only reads geometry: it needs a robot model for kinematics, never a
simulated pile. ``plan`` returns joint waypoints for one command or raises
``NoPlan``. The recorder executes the plan and decides whether it worked.
"""
import copy
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import json
import math
import os
import time
import traceback
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree

TABLE_Z = -0.003
KNOWN = 200_000  # Answers that an arm remembers of each kind, some 60 MB.
CLOSED = -0.17453
OPEN_FRACTION = 0.3  # Wider openings sweep the hinged jaw through neighbouring pieces.
OPENINGS = np.array([.15, .08])  # Jaw angles beyond contact, tried before the full opening; about 12 and 6 mm.
REACH = (0.15, 0.26)
AZIMUTH = math.radians(75)
MARGIN = 0.001  # Added to every arm shape in clearance tests.
FINGERS = (4, 5)  # Gripper body with the fixed jaw, and the hinged jaw.
TOUCH = 0.002  # Overlap with loose neighbours the fingers may have while reaching in.
FULL_LEAD = 0.04  # Jaw angle over which the full-size finger touches a piece before the one shrunk by TOUCH; 3 mm.
PITCHES = tuple(math.radians(d) for d in (0, -15, 15, -30, 30, -45, -60))
PAD_BELOW, PAD_ABOVE = 0.0084, 0.0021  # Fixed-jaw pad extent about the grasp site.
TABLE_CLEARANCE = 0.001  # Fixed pad to table.
SWEEP_CLEARANCE = 0.0007  # Lowest finger point to table while the jaw swings.
JAW_CLEARANCE = 0.002  # Pad to piece while descending; a wider gap drags low pieces out of the closing jaws.
MAX_GRASP_WIDTH = 0.018
EASY_GRASP_WIDTH = 0.012  # Tried first: opened wider, the hinged jaw hangs low and barely overlaps a flat tile.
MIN_PAD_CONTACT = 0.0035  # Least height of piece between the pads.
FINGER_HALF_WIDTH = 0.005
MAX_SIDE_SLOPE = math.tan(math.radians(15))  # Steeper leans squeeze a piece out of the vertical jaws.
BOLD_SIDE_SLOPE = math.tan(math.radians(25))  # For hands that shove; carrying it out decides whether the piece stays in the jaws.
LOW_HEIGHT = 0.0065  # Tiles and plates lying flat, studs included.
UNSUITED_SHARE = 0.1  # Chance of trying a low piece for a pickup, or a taller one for a push, relative to the suited kind.
VIEW_PIXELS = 3072  # Visible target pixels required in a 640x480 wrist frame.
PUSH = (.03, .30)  # Push distances in metres; reach is the real limit.
PUSH_PART = .04  # A first stroke that cannot reach the goal must get this far.
JAW_FACE = np.array([-.005, 0., 0.])  # Middle of the closed jaws' broad side, seen from the grasp site.
JAW_ROOM = .016  # Between the piece's outline and the grasp site while the jaws circle it.
ROOM_OVER, ROOM_BESIDE = .008, .005  # Metres that a hand keeps above and beside pieces on its way to the next stroke. Policies follow a way to within some millimetres; closer, they drag the piece along.
LETS_GO, COMES_DOWN = .004, .012  # Metres, level, from the ends of such a way within which it may be nearer.
SAME_HEIGHT = .008  # A hand that rode up on the piece farther than this must rise to get off it.
STEER_GAIN, STEER_MOST, STEER_UNTIL = 130., math.radians(60), .012  # Radians for each metre beside the jaws, at most; and metres from the goal.
PUSH_GAP, CLEAR_GAP = .04, .07  # Least room around a push goal, and the room beyond which more is no better.
STILL_STEP = .0002  # A piece that moves less than this between two camera frames is not being carried.
CARRIED_ALONG = .08  # Another piece may come along this far with a placed one. Pieces that slipped off early came up to 65 mm.
PUSH_NEAR, ANY_LENGTH_SHARE = .15, .25  # Longer pushes fail more often, so only this share of plans treats them alike.
CLOSE_SHARE = 1 / 3  # Places that look for a goal beside other pieces first.
CLOSE = 0.015  # Room between a piece at its goal and the nearest other piece that counts as beside it.


class NoPlan(ValueError):
    """This piece, placement and command have no acceptable motion."""


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def place_poses(poses, yaw, offset):
    """Rigidly turn poses about the vertical axis, then shift them; the pile itself is unchanged."""
    c, s = math.cos(yaw), math.sin(yaw)
    w, z = math.cos(yaw / 2), math.sin(yaw / 2)
    poses = np.asarray(poses, float)
    result = poses.copy()
    result[:, 0] = c * poses[:, 0] - s * poses[:, 1] + offset[0]
    result[:, 1] = s * poses[:, 0] + c * poses[:, 1] + offset[1]
    a, b, d, e = poses[:, 3:].T
    result[:, 3:] = np.c_[w * a - z * e, w * b - z * d, w * d + z * b, w * e + z * a]
    result[:, 3:] /= np.linalg.norm(result[:, 3:], axis=1)[:, None]
    return result


@lru_cache(maxsize=4096)
def surface_points(raw, spacing=0.002):
    """Local points covering every collision shape of one catalog part."""
    points = []
    for shape in json.loads(raw)['shapes']:
        kind, turn = shape['kind'], rotation(shape['pose']['quat'])
        if kind == 'box':
            half = np.asarray(shape['half_extents_m'], float)
            axes = [np.linspace(-h, h, max(2, int(2 * h / spacing) + 1)) for h in half]
            local = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
            local = local[(np.abs(np.abs(local) - half) < 1e-12).any(1)]
        elif kind in ('cylinder', 'annular_tube'):
            radius = shape['radius_m'] if kind == 'cylinder' else shape['outer_radius_m']
            half = shape['half_length_m']
            angle = np.linspace(0, 2 * math.pi, 12, endpoint=False)
            rim = [(r * math.cos(a), r * math.sin(a), z) for r in (radius, radius / 2) for a in angle for z in (-half, half)]
            side = [(radius * math.cos(a), radius * math.sin(a), z) for a in angle for z in np.arange(-half, half, spacing)]
            local = np.asarray(rim + side)
        elif kind == 'convex_hull':
            corners = np.asarray(shape['vertices_m'], float).reshape(-1, 3)
            local = corners
            try:
                faces = corners[ConvexHull(corners).simplices]
                local = np.vstack([corners, faces.mean(1), *((faces[:, i] + faces[:, i - 1]) / 2 for i in range(3))])
            except QhullError:
                pass
        else:
            raise ValueError(f'unsupported collision shape {kind}')
        points.append(np.asarray(shape['pose']['xyz'], float) + local @ turn.T)
        for plane in shape.get('end_clip_planes', ()):  # In the part's frame: tubes under a slope end at its inner face.
            normal = np.asarray(plane['normal'], float)
            along = turn[:, 2] if abs(normal @ turn[:, 2]) > .3 else normal  # Shorten the tube, or trim its side.
            beyond = np.maximum(0., points[-1] @ normal - plane['offset_m'])
            points[-1] = points[-1] - np.outer(beyond / (normal @ along), along)
    points = np.vstack(points)
    points.flags.writeable = False
    return points


@lru_cache(maxsize=512)
def dense_points(raw, spacing=.003):
    """``surface_points`` and more, so that no face of a convex hull has a hole wider than ``spacing``. Of a large plate ``surface_points`` has only the rim and a few points in between."""
    points = [surface_points(raw)]
    for shape in json.loads(raw)['shapes']:
        if shape['kind'] != 'convex_hull':
            continue
        corners = np.asarray(shape['vertices_m'], float).reshape(-1, 3)
        try:
            faces = corners[ConvexHull(corners).simplices]
        except QhullError:
            continue
        for a, b, c in faces:
            parts = math.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / spacing)
            u, v = (grid.ravel() / parts for grid in np.meshgrid(np.arange(parts + 1), np.arange(parts + 1)))
            inside = u + v <= 1 + 1e-9
            local = a + np.outer(u[inside], b - a) + np.outer(v[inside], c - a)
            points.append(np.asarray(shape['pose']['xyz'], float) + local @ rotation(shape['pose']['quat']).T)
    points = np.vstack(points)
    points.flags.writeable = False
    return points


def box_centre(points):
    """Middle of the points' bounding box along the robot's axes. This is where a piece is: catalog origins may lie centimetres off."""
    return (points.min(0) + points.max(0)) / 2


def resting_centre(raw, pose):
    """Bounding-box centre of a piece as it lies at ``pose``. A place goal is where this ends up, whichever side the piece rests on."""
    return box_centre(surface_points(raw) @ rotation(pose[3:]).T) + pose[:3]


def carried_along(hands, bodies, target):
    """Metres that each piece travelled fixed to the hand while the target did too; rows are matching gripper and body poses.

    The target's own entry is how far it was carried. A piece that only got pushed aside does not keep its place in the hand.
    """
    hands, bodies = np.asarray(hands, float), np.asarray(bodies, float)[..., :3]
    turns = np.stack([rotation(hand[3:]) for hand in hands])
    local = np.einsum('kji,knj->kni', turns, bodies - hands[:, None, :3])  # Every piece in the gripper's frame.
    fixed = np.einsum('kij,knj->kni', turns[1:], local[:-1]) + hands[1:, None, :3]  # Where it goes if it stays there.
    way = np.linalg.norm(fixed - bodies[:-1], axis=2)
    along = (way > STILL_STEP) & (np.linalg.norm(fixed - bodies[1:], axis=2) < .3 * way)
    return np.where(along & along[:, [target]], way, 0.).sum(0)


def box_points(centre, half, quat, spacing=0.004):
    axes = [np.linspace(-h, h, max(2, int(2 * h / spacing) + 1)) for h in half]
    return np.asarray(centre) + np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3) @ rotation(quat).T


class Camera:
    """The wrist camera's lens and circuit board. The engine lets them pass through pieces; a real camera would not."""

    PLATE_GAP = .0011  # Between the board and the solid plate behind it.

    def __init__(self, mjcf):
        parts = {geom.get('name'): {name: np.array(geom.get(name).split(), float) for name in ('pos', 'quat', 'size')}
                 for geom in ElementTree.fromstring(mjcf).iter('geom') if geom.get('name') in ('wrist_camera_lens', 'wrist_camera_pcb')}
        lens, board = parts['wrist_camera_lens'], parts['wrist_camera_pcb']
        self.lens, self.board, self.turn = lens['pos'], board['pos'], rotation(board['quat'] / np.linalg.norm(board['quat']))
        self.lens_radius, self.lens_half = lens['size']
        self.board_half = board['size']
        self.outward = np.sign((self.lens - self.board) @ self.turn[:, 2])  # From the board toward the lens.
        self.reach = float(np.linalg.norm(self.board_half) + np.linalg.norm(self.lens - self.board) + self.lens_half)

    def centre(self, hand):
        return np.asarray(hand[:3]) + rotation(hand[3:]) @ self.board

    def depth(self, hand, points):
        """How far any of ``points`` lies inside the lens or past the board's outer face, in metres, with the gripper at pose ``hand``.

        The board is too thin to have an inside worth measuring, so what has passed its outer face counts, up to the solid plate.
        """
        local = (np.asarray(points) - hand[:3]) @ rotation(hand[3:])
        lens, board = (local - self.lens) @ self.turn, (local - self.board) @ self.turn
        inside = np.minimum(self.lens_radius - np.hypot(lens[:, 0], lens[:, 1]), self.lens_half - np.abs(lens[:, 2]))
        past = self.board_half[2] - self.outward * board[:, 2]
        sideways = (self.board_half[:2] - np.abs(board[:, :2])).min(1)
        inside = np.maximum(inside, np.where(past <= 2 * self.board_half[2] + self.PLATE_GAP, np.minimum(past, sideways), 0.))
        return max(0., float(inside.max())) if len(inside) else 0.

    def overlap(self, hands, bodies, parts):
        """Deepest overlap with any piece over matching rows of gripper poses and body poses."""
        clouds = [surface_points(raw) for raw in parts]
        reach = self.reach + np.array([np.linalg.norm(cloud, axis=1).max() for cloud in clouds])
        deepest = 0.
        for hand, poses in zip(np.asarray(hands, float), np.asarray(bodies, float), strict=True):
            for i in np.flatnonzero(np.linalg.norm(poses[:, :3] - self.centre(hand), axis=1) < reach):
                deepest = max(deepest, self.depth(hand, clouds[i] @ rotation(poses[i, 3:]).T + poses[i, :3]))
        return deepest


@lru_cache(maxsize=8)
def thinned(tree, step=24, least=5000):
    """A tree of every ``step``-th point of a large ``tree``, made once; None for a small one."""
    return cKDTree(np.asarray(tree.data)[::step]) if tree.n >= least else None


@lru_cache(maxsize=32)
def contents(tree):
    """What tells a tree from others with other points. The planner makes the same trees anew for each of its tries."""
    return hashlib.sha256(np.ascontiguousarray(tree.data).tobytes()).digest()


def any_within(tree, points, reach):
    """Whether any of ``points`` is nearer than ``reach`` to one in ``tree``. Far quicker than to measure how near each is."""
    return bool(np.isfinite(tree.query(points, distance_upper_bound=reach)[0]).any())


def remembered(known, key, find):
    """``find()``, asked once for each ``key``."""
    if key not in known:
        if len(known) >= KNOWN:
            known.clear()
        known[key] = find()
    return known[key]


def ball_of(hull):
    """Middle and radius of a ball that holds a ``Delaunay`` hull, made once."""
    if not hasattr(hull, 'ball'):
        middle = (hull.points.min(0) + hull.points.max(0)) / 2
        hull.ball = middle, float(np.linalg.norm(hull.points - middle, axis=1).max()) + 1e-4
    return hull.ball


def box_of(hull):
    """Lowest and highest corner of a box that holds a ``Delaunay`` hull, made once. Whether a point is in the box is far quicker to tell than whether it is in the hull."""
    if not hasattr(hull, 'box'):
        hull.box = hull.points.min(0) - 1e-6, hull.points.max(0) + 1e-6
    return hull.box


class Arm:
    """Kinematics and collision volumes of the robot file; holds no pile."""
    touch, slope, shover = TOUCH, MAX_SIDE_SLOPE, None  # Set ``shover`` to a ``shoving`` arm where continuations may shove neighbours aside.
    pitches, twists, width = None, None, None  # Of a shover: leans, radians between the jaws' closing way and a piece's sides, both in the order in which they are tried, and widest grasp. None: as usual, ``PITCHES``, ``grasp_continuation.TWISTS`` and ``MAX_GRASP_WIDTH``.
    raised = ()  # Of a shover: instead of every grasp, the same with the hand leaning by so many radians less and so many metres across the jaws' way, one after the other.
    other_grasps = None  # Set to a function like ``all_grasps.exposed_first`` where continuations shall choose from its grasps instead of the usual ones.
    avoid = ()  # Grasps, as ``(site, wxyz)`` rows, that failed before.
    slanted = False  # Whether continuations may put a piece down with a slanted hand where an upright one does not get to.
    closes_here = False  # Whether a hand that stands with the piece between its jaws first tries to close them there, even where no listed grasp is like it.
    lessons = True  # Whether a policy is to learn from what the planner does. Then the hand does not stand still between two motions, starts gently, keeps some room from pieces it passes,
    # turns the wrist the shorter way to one of two like grasps, and finer grasps follow right after the usual ones. The play page only wants the piece moved: there it is off,
    # and pushes end, tries to place are given up, and hands turn past the arm by rules that the loops do without so far.
    near_twins = True  # Whether, for a shorter turn of the wrist, a grasp like the very twin but with another lean or jaws askew will do where the very twin is blocked.
    faces = True  # Whether the leans of a grasp are taken for a base that faces the piece where the hand's own base does not.
    straight_lift = False  # Whether a grasped piece is lifted straight up with the hand turned as it is, so that what lies loose on it slides off; else the joints go straight to the end of the lift.
    shut_again_s = 0.  # Seconds in which jaws that hold a piece and had begun to open go back to their order to press; 0: at once.

    def __init__(self, path):
        from legophys import robot_file  # Optional native simulator dependency.

        self.world, self.robot = robot_file.load(path)
        self.camera = Camera(self.robot.doc['mjcf_source'])
        self.home = np.asarray(self.world.joints(), float)
        low, high = np.asarray(self.world.arm_limits())[5]
        self.opened, self.fully_open = low + OPEN_FRACTION * (high - low), high
        self.shapes, self.hands = self.collision_shapes(self.robot.doc['description']), {}
        self.known, self.solved, self.dropped, self.shoved = {}, {}, {}, {}  # Answers of ``hand_hits``, ``ik`` and ``finger_drop``, and shapes by how far they may shove; shared with the ``shoving`` arms made from this one.
        boxes = [[box_points(shape['pose']['xyz'], shape['size'], shape['pose']['quat']) for shape in shapes if shape['kind'] == 'box'] for shapes in self.robot.doc['description']['links'][:2]]
        self.body = [(link, cKDTree(np.vstack(points))) for link, points in enumerate(boxes)]  # Shoulder and upper arm, which the hand can meet.

    @staticmethod
    def collision_shapes(description, touch=TOUCH):
        """(link, kind, position, turn, [shape with margin, shape shrunk by ``touch``], reach) of every arm shape."""
        found = []
        for link, shapes in enumerate(description['links']):
            for shape in shapes:
                kind, size = shape['kind'], np.asarray(shape['size'], float)
                if kind == 'mesh':
                    corners = np.asarray(shape['vertices'], float).reshape(-1, 3)
                    out = corners - corners.mean(0)
                    length = np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
                    data = [Delaunay(corners.mean(0) + out * np.maximum(1 + margin / length, .1)) for margin in (MARGIN, -touch)]
                    radius = np.linalg.norm(corners, axis=1).max()
                elif kind == 'box':
                    data, radius = [size, size], np.linalg.norm(size)
                elif kind in ('sphere', 'capsule'):
                    data = [(size[0], size[1] if kind == 'capsule' else 0.)] * 2
                    radius = sum(data[0])
                else:
                    raise ValueError(f'unsupported arm shape {kind}')
                found.append((link, kind, np.asarray(shape['pose']['xyz'], float), rotation(shape['pose']['quat']), data, radius + 2 * MARGIN))
        return found

    def ik(self, position, heading, seed, pitch=0.):
        """Joints holding the grasp site at ``position``; ``pitch`` leans the gripper within the arm's own plane."""
        key = np.r_[np.asarray(position, float), float(heading), np.asarray(seed, float), float(pitch)].tobytes()
        found = remembered(self.solved, key, lambda: self._ik(position, heading, seed, pitch))
        return None if found is None else found.copy()

    def _ik(self, position, heading, seed, pitch):
        solve = lambda seed, **extra: self.robot.ik(self.world, 'grasp', list(map(float, position)), float(heading), seed=list(map(float, seed)), **extra)
        q, _, _, ok = solve(seed)
        for _ in range(2 if pitch else 0):  # The arm's plane depends on the pan angle, so refine it once.
            goal = self.lean(q, pitch) @ rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
            q, _, _, ok = solve(q, desired_rot=goal.tolist(), rotation_tolerance=.03)
        return np.asarray(q[:5]) if ok else None

    def lean(self, q, pitch):
        """Rotation by ``pitch`` about the arm's bending axis at joints ``q``; positive leans the fingers inward."""
        return rotation([math.cos(pitch / 2), *(self.bend(q) * math.sin(pitch / 2))])

    def bend(self, q):
        """Horizontal axis the wrist bends about at joints ``q``."""
        bent = np.array(q, float)
        bent[3] += .01
        turn = rotation(self.site(bent)[3:]) @ rotation(self.site(q)[3:]).T
        axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
        return axis / np.linalg.norm(axis)

    def up_from(self, joints, heading, seed, lean=0.):
        """Joints with the grasp site 50 mm, or at least 20 mm, above where it is at ``joints``, or None.

        With ``slanted`` a hand that cannot rise leaning by ``lean``, as far out where it stands upright, leans as it does now or farther outward.
        """
        here, leans = self.site(joints)[:3], [lean]
        if self.slanted:
            upward = rotation(self.site(joints)[3:])[:, 2]
            now = math.atan2(np.cross([0., 0., 1.], upward) @ self.bend(joints), upward[2])
            leans += [now, now - math.radians(15), now - math.radians(30)]
        return next((q for lean in leans for rise in (.05, .04, .03, .02) if (q := self.ik(here + [0, 0, rise], heading, seed, lean)) is not None), None)

    def reaches(self, waypoints, tolerance=.003):
        """Whether the bare arm really arrives: close to its base, some gripper turns jam against the arm itself."""
        from legophys import World  # Optional native simulator dependency.

        doc = self.robot.doc
        world = World.from_compiled(doc['mjcf_source'], json.dumps(dict(doc['description'], dt=.002)))
        request = np.asarray(world.joints(), float)
        for goal in [*waypoints, None, None]:  # Then twice more, leading by the error that friction left.
            first = request
            if goal is None:
                goal = np.r_[request[:5] + np.clip(waypoints[-1][:5] - np.asarray(world.joints())[:5], -.03, .03), request[5]]
            for u in np.linspace(0, 1, 350)[1:]:
                request = first + (goal - first) * u ** 3 * (10 - 15 * u + 6 * u * u)
                gravity, stiffness = world.arm_gravity_torque(request.tolist())
                lead = np.asarray(gravity) / stiffness
                lead[5] = 0.
                world.control((request + lead).tolist())
                world.step(1)
            world.step(50)
        return np.linalg.norm(self.site(world.joints())[:3] - self.site(waypoints[-1])[:3]) < tolerance

    def site(self, q, name='grasp'):
        return np.asarray(self.robot.site_pose(self.world, name, q))

    def hits(self, q, tree, touch=False):
        """Whether any arm shape at joints ``q`` contains one of the points in ``tree``.

        With ``touch`` the two fingers may press ``TOUCH`` into loose pieces, which simply shift.
        """
        return self._hits(self.world.arm_fk(list(map(float, q))), range(6), tree, touch)

    def hand_hits(self, site, turn, jaw, tree, touch=True):
        """The same test for the gripper alone, placed without solving for the arm."""
        if jaw not in self.hands:
            q = np.r_[self.home[:5], jaw]
            pose, links = self.site(q), self.world.arm_fk(q.tolist())
            back = rotation(pose[3:]).T
            self.hands[jaw] = {link: (back @ (np.asarray(links[link][:3]) - pose[:3]), back @ rotation(links[link][3:])) for link in FINGERS}
        links = {link: (site + turn @ position, turn @ base) for link, (position, base) in self.hands[jaw].items()}
        # Remembered for each finger, as only one of them moves with the jaw.
        return any(remembered(self.known, (self.touch, link, touch, contents(tree), links[link][0].tobytes(), links[link][1].tobytes()), lambda: self._hits(links, (link,), tree, touch)) for link in FINGERS)

    def contact(self, site, turn, piece, first=0):
        """Jaw angle at which the closing hand reaches ``piece`` (a KD-tree), or None if the piece is not between the jaws. ``first``: so many of the widest angles are known not to reach it."""
        closing = np.linspace(self.opened, CLOSED, 24)
        for touch, lead in ((True, 0.), (False, FULL_LEAD)):  # A shallow grip slips past the shrunken fingers.
            for jaw in closing[first if touch else 0:]:
                if self.hand_hits(site, turn, float(jaw), piece, touch):
                    return max(float(jaw) - lead, CLOSED)
        return None

    def finger_drop(self, turn, jaw):
        """How far the lowest finger point lies below the grasp site with the gripper turned to ``turn``."""
        return remembered(self.dropped, (float(jaw), turn.tobytes()), lambda: self._finger_drop(turn, jaw))

    def _finger_drop(self, turn, jaw):
        self.hand_hits(np.zeros(3), turn, jaw, cKDTree([[9., 9., 9.]]))  # Fills self.hands for this jaw angle.
        lowest = 0.
        for link, kind, position, shape_turn, shapes, _ in self.shapes:
            if link in FINGERS and kind in ('mesh', 'box'):
                offset, base = self.hands[jaw][link]
                frame = turn @ base
                size = shapes[0]
                corners = size.points if kind == 'mesh' else np.stack(np.meshgrid(*np.c_[-size, size], indexing='ij'), -1).reshape(-1, 3)
                heights = (turn @ offset + frame @ position)[2] + corners @ (frame @ shape_turn)[2]
                lowest = min(lowest, heights.min() + (MARGIN if kind == 'mesh' else 0.))  # Mesh corners carry the margin.
        return -lowest

    def shoving(self, by, **limits):
        """This arm with fingers that may press ``by`` metres into loose neighbours instead of ``TOUCH``: they shove them aside. They may also hold a piece less squarely.

        ``limits``: other ``pitches``, ``twists``, ``width`` or ``raised``.
        """
        other = copy.copy(self)
        other.slope = BOLD_SIDE_SLOPE
        vars(other).update(limits)
        if by not in self.shoved:  # Half a second each, and the same few come again with every command.
            self.shoved[by] = self.collision_shapes(self.robot.doc['description'], by)
        other.touch, other.shapes, other.hands = by, self.shoved[by], {}
        return other

    def _hits(self, links, moving, tree, touch):
        """A thinned tree answers first: a point inside it is one of the whole tree as well. Only if it has none is every point asked."""
        few = thinned(tree)
        return few is not None and self._hits_all(links, moving, few, touch) or self._hits_all(links, moving, tree, touch)

    def surely_hits(self, q, tree, touch, slack):
        """Whether one of the points in ``tree`` lies inside one arm shape at joints ``q`` and stays there wherever that shape is moved by up to ``slack`` metres. False says nothing."""
        links, corners = self.world.arm_fk(list(map(float, q))), slack * math.sqrt(3) * np.vstack([np.eye(3), -np.eye(3)])  # An octahedron round the ball; every shape is convex.
        for shape in self.shapes:
            link, _, position, _, _, radius = shape
            centre = np.asarray(links[link][:3]) + rotation(links[link][3:]) @ position
            for point in tree.data[tree.query_ball_point(centre, radius)]:
                if all(self._hits_all(links, (link,), cKDTree([point + corner]), touch, (shape,)) for corner in corners):
                    return True
        return False

    def _hits_all(self, links, moving, tree, touch, only=None):
        for link, kind, position, turn, shapes, radius in only or self.shapes:
            if link not in moving:
                continue
            frame = links[link]
            origin, base = frame if isinstance(links, dict) else (np.asarray(frame[:3]), rotation(frame[3:]))
            centre = origin + base @ position
            soft = touch and link in FINGERS
            data, margin = shapes[soft], -self.touch if soft else MARGIN
            if kind == 'mesh':
                middle, reach = ball_of(data)  # Much smaller than the ball round the shape's own origin.
                near = tree.query_ball_point(centre + base @ (turn @ middle), reach)
            else:
                near = tree.query_ball_point(centre, radius)
            if not near:
                continue
            local = (tree.data[near] - centre) @ (base @ turn)
            if kind == 'box':
                inside = (np.abs(local) <= data + margin).all(1)
            elif kind == 'mesh':
                low, high = box_of(data)
                local = local[((local >= low) & (local <= high)).all(1)]
                inside = data.find_simplex(local) >= 0 if len(local) else np.zeros(0, bool)
            else:
                local[:, 2] -= np.clip(local[:, 2], -data[1], data[1])
                inside = np.linalg.norm(local, axis=1) <= data[0] + margin
            if inside.any():
                return True
        return False

    def camera_clear(self, waypoints, tree):
        """Whether the camera's lens and board stay out of the points in ``tree`` at each of these joint positions."""
        for q in waypoints:
            hand = np.asarray(self.world.arm_fk(list(map(float, q)))[4], float)
            near = tree.query_ball_point(self.camera.centre(hand), self.camera.reach)
            if near and self.camera.depth(hand, tree.data[near]) > 0:
                return False
        return True

    def jams(self, q):
        """Whether the hand is in the arm's own shoulder or upper arm at joints ``q``.

        Near the base the wrist camera meets the shoulder over a wide range of wrist turns. A joint told to turn through it
        stands still at the edge of that range.
        """
        links = [(np.asarray(link[:3]), rotation(link[3:])) for link in np.asarray(self.world.arm_fk(list(map(float, q))), float)]
        for link, tree in self.body:
            origin, base = links[link]
            hand = {i: (base.T @ (links[i][0] - origin), base.T @ links[i][1]) for i in FINGERS}
            if self._hits(hand, FINGERS, tree, False):
                return True
        return False

    def passes_itself(self, waypoints, step=.08):
        """Whether the arm keeps clear of itself on the joint-linear way through ``waypoints``. A hand that begins against the shoulder may get away from it first."""
        free = False
        for i, b in enumerate(waypoints):
            a = waypoints[max(0, i - 1)]
            count = max(1, int(np.abs(np.subtract(b, a))[:5].max() / step))
            for k in range(1, count + 1):
                jams = self.jams(np.asarray(a) + np.subtract(b, a) * k / count)
                if jams and free:
                    return False
                free = free or not jams
        return free

    def clear(self, waypoints, tree, step=0.04, touch=False):
        """Joint-linear motion between waypoints touches nothing in ``tree``."""
        for a, b in zip(waypoints, waypoints[1:]):
            count = max(1, int(np.abs(np.subtract(b, a)).max() / step))
            if any(self.hits(a + (b - a) * i / count, tree, touch) for i in range(count + 1)):
                return False
        return True


@dataclass
class Scene:
    """A pile placed in the robot frame."""
    parts: tuple          # raw catalog bytes in body order
    poses: np.ndarray     # [N, 7]
    walls: list           # [centre, half size, wxyz]
    clouds: list = field(init=False)

    def __post_init__(self):
        self.clouds = [surface_points(raw) @ rotation(p[3:]).T + p[:3] for raw, p in zip(self.parts, self.poses)]
        self.wall_points = [box_points(*w) for w in self.walls]

    def others(self, target):
        return np.vstack([*(c for i, c in enumerate(self.clouds) if i != target), *self.wall_points])

    def centre(self, target):
        return box_centre(self.clouds[target])


def place_scene(parts, poses, walls, target, azimuth, radius, turn):
    """Put ``target`` at the given azimuth and radius from the arm, with the pile turned by ``turn``."""
    flat = Scene(parts, place_poses(poses, turn, (0., 0.)), [])
    offset = radius * np.array([math.cos(azimuth), math.sin(azimuth)]) - flat.centre(target)[:2]
    c, s, wall_turn = math.cos(turn), math.sin(turn), [math.cos(turn / 2), 0., 0., math.sin(turn / 2)]
    moved = [[[c * p[0] - s * p[1] + offset[0], s * p[0] + c * p[1] + offset[1], p[2]], list(map(float, h)), wall_turn] for p, h in walls]
    return Scene(parts, place_poses(poses, turn, offset), [[list(map(float, p)), h, q] for p, h, q in moved])


def lies_low(cloud):
    """Whether a piece, as it rests, is short and on the table: harder to pick up, fine to push.

    Leaning on other pieces makes a tile taller than this, and lying on top of them lifts it off the table.
    """
    low, high = cloud[:, 2].min(), cloud[:, 2].max()
    return bool(low < TABLE_Z + .001 and high - low < LOW_HEIGHT)


def target_order(clouds, command, rng):
    """All targets in random order, with the kind that suits the command mostly first.

    Pickups favour pieces that stand up from the table and pushes favour low ones; the rest keep a small share.
    """
    weight = np.ones(len(clouds))
    if command != 'view':
        low = np.array([lies_low(cloud) for cloud in clouds], bool)
        weight[low != (command == 'push')] = UNSUITED_SHARE
    return [int(i) for i in np.argsort(rng.exponential(size=len(clouds)) / weight)]


def lies_on(scene, other, target, reach=.003):
    """Whether ``other`` lies on ``target``: its middle is over it, and it is above its surface wherever the two overlap. One that only leans on it or reaches over its edge does not.

    Compared point by point, as the target may be tilted.
    """
    mine, its = (dense_points(scene.parts[i]) @ rotation(scene.poses[i][3:]).T + scene.poses[i][:3] for i in (target, other))
    tree = cKDTree(mine[:, :2])
    if tree.query(box_centre(its)[:2])[0] > reach:
        return False
    near = tree.query_ball_point(its[:, :2], reach)
    above = np.array([z - mine[n, 2].max() for n, z in zip(near, its[:, 2]) if n])
    return len(above) > 0 and bool(above.max() > .001 and (above > -.001).mean() > .8)


def covered(scene, target):
    """How many other pieces have material directly above the target. Recorded, never a reason to refuse."""
    cloud = scene.clouds[target]
    over = cKDTree(cloud[:, :2])
    low, high = cloud[:, :2].min(0), cloud[:, :2].max(0)
    count = 0
    for i, other in enumerate(scene.clouds):
        if i != target:
            here = other[((other[:, :2] >= low - .0021) & (other[:, :2] <= high + .0021)).all(1)]  # No other point has one of the target's within 2 mm.
            above = False
            if len(here):
                gap, nearest = over.query(here[:, :2], distance_upper_bound=.002)
                near = np.isfinite(gap)
                above = bool((here[near, 2] > cloud[nearest[near], 2] + .001).any() and here[near, 2].max() > cloud[:, 2].max() - .001)
            middle = box_centre(other)[:2]
            # The points of a large plate are too sparse to notice a small piece in its middle.
            count += above or bool((middle > low).all() and (middle < high).all() and other[:, 2].max() > cloud[:, 2].min() + .001 and lies_on(scene, i, target))
    return count


def grasp_sites(cloud, heading, floor=None, slope=MAX_SIDE_SLOPE, width=None):
    """Places along a piece where both pads meet steep sides, nearest its middle first.

    ``cloud`` is in the gripper's own upright frame. Only the slice under the
    fingers has to fit the jaws, so the free end of a long or partly buried
    piece is a valid grasp. Each place is offered at the best depth and then
    shallower, where the fingertips clear lower neighbours.
    """
    axis = np.array([math.cos(heading), math.sin(heading)])
    middle = (cloud[:, :2].min(0) + cloud[:, :2].max(0)) / 2
    across, along = (cloud[:, :2] - middle) @ axis, (cloud[:, :2] - middle) @ [-axis[1], axis[0]]
    reach = max(0., np.ptp(along) / 2 - .003)
    for offset in sorted(np.arange(-math.floor(reach / .004), math.floor(reach / .004) + 1) * .004, key=abs):
        near = np.abs(along - offset) <= FINGER_HALF_WIDTH
        if near.sum() < 4:
            continue
        side, height = across[near], cloud[near, 2]
        low, high = side.min(), side.max()
        if high - low > (width or MAX_GRASP_WIDTH):
            continue
        z = np.arange(height.max(), height.min() - 1e-9, -.0005)
        level = np.abs(height - z[:, None]) <= .0011  # Wider than half the sampling spacing, so both sides appear.
        left, right = np.where(level, side, np.inf).min(1), np.where(level, side, -np.inf).max(1)
        good = (level.sum(1) >= 2) & (right - left >= .8 * (high - low))
        if not good.any():
            continue
        z, left, right = z[good], left[good], right[good]
        if np.ptp(z) > .002 and max(abs(np.polyfit(z, edge, 1)[0]) for edge in (left, right)) > slope:
            continue
        grip = max(min((z[0] + z[-1]) / 2, height.mean(), z[0] - .003), z[-1])
        deepest = grip + (PAD_BELOW - PAD_ABOVE) / 2
        if floor is not None:
            deepest = max(deepest, floor + TABLE_CLEARANCE + PAD_BELOW)
        point = middle + axis * (low - JAW_CLEARANCE + .00735) + np.array([-axis[1], axis[0]]) * offset
        for site in np.arange(deepest, max(deepest, z[0] - MIN_PAD_CONTACT + PAD_BELOW) + 1e-9, .002):
            yield np.r_[point, site]


def plan_grasp(arm, scene, target, rng, tries=40):
    """Any piece with a reachable grasp qualifies, including one that leans or lies under others.

    The gripper may lean, and may brush loose neighbours.
    """
    cloud, centre, piece = scene.clouds[target], scene.centre(target), rotation(scene.poses[target][3:])
    others = scene.others(target)
    tree = cKDTree(np.vstack([others[np.linalg.norm(others[:, :2] - centre[:2], axis=1) < .2], table_points(centre)]))
    everything, own = cKDTree(others), cKDTree(cloud)
    start = arm.ik([*centre[:2], max(centre[2], TABLE_Z + .015)], 0., arm.home)
    if start is None:
        start = arm.home[:5]
    why = 'no graspable sides'
    bend, up = arm.bend(np.r_[start, 0.]), int(np.abs(piece[2]).argmax())
    up = piece[:, up] * np.sign(piece[2, up])
    aligned = math.atan2(bend @ np.cross([0., 0., 1.], up), up[2])  # Leans the gripper with the piece.
    if abs(up @ bend) < math.sin(math.radians(10)) and abs(aligned) < math.radians(60):
        pitches = (aligned, *PITCHES)
    else:
        pitches = PITCHES
    for wide, pitch in [(wide, pitch) for wide in (False, True) for pitch in pitches]:
        lean = arm.lean(np.r_[start, 0.], pitch)
        axes = lean.T @ piece
        level = axes[:2, np.linalg.norm(axes[:2], axis=0) > .5]
        headings = [math.atan2(y, x) + turn for x, y in level.T for turn in (0., math.pi)]
        for i in rng.permutation(len(headings)):
            heading = headings[i]
            if wide != (np.ptp(cloud @ lean[:, :2] @ [math.cos(heading), math.sin(heading)]) > EASY_GRASP_WIDTH):
                continue
            turn = lean @ rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
            for local in grasp_sites(cloud @ lean, heading, TABLE_Z if abs(pitch) < .05 else None):
                site = lean @ local
                meets = arm.contact(site, turn, own)
                if meets is None:
                    continue
                # The hinged jaw stops at the piece. Opening only a little fits between close neighbours. Checking
                # TOUCH deeper leaves the allowance on the fingers' sides only: a fingertip must not land on a piece.
                opened = next((float(jaw) for jaw in (*OPENINGS + meets, arm.opened) if jaw <= arm.opened and not any(
                    arm.hand_hits(site - lean[:, 2] * TOUCH, turn, float(j), tree) for j in np.linspace(jaw, meets, 4))), None)
                if opened is None:
                    why = 'no room for the fingers' if why.startswith('no g') else why
                    continue
                if tries == 0:
                    raise NoPlan(why)
                tries -= 1
                # The hinged jaw dips as it swings, so start higher and come down as it reaches the piece.
                raises = [max(0., TABLE_Z + SWEEP_CLEARANCE + arm.finger_drop(turn, float(j)) - site[2]) for j in np.linspace(opened, meets, 6)]
                low, site = site + [0, 0, raises[-1]], site + [0, 0, max(raises)]
                at = arm.ik(site, heading, np.r_[start, 0.], pitch)
                grip = None if at is None else arm.ik(low, heading, np.r_[at, 0.], pitch)
                above = None if at is None else next((q for d in (.05, .04, .03, .02) if (q := arm.ik(site + lean[:, 2] * d, heading, np.r_[at, 0.], pitch)) is not None), None)
                lift = None if at is None else next((q for d in (.05, .04, .03, .02) if (q := arm.ik(site + [0, 0, d], heading, np.r_[at, 0.], pitch)) is not None), None)
                if above is None or lift is None or grip is None:
                    why = 'grasp out of reach'
                    continue
                if not (arm.clear([np.r_[above, opened], np.r_[at, opened]], everything, touch=True)
                        and arm.clear([np.r_[arm.home[:5], arm.opened], np.r_[above, opened]], everything)):
                    why = 'arm would hit the pile'
                elif not arm.passes_itself([np.r_[arm.home[:5], arm.opened], np.r_[above, opened], np.r_[at, opened], np.r_[lift, CLOSED]]) or not arm.reaches([np.r_[above, opened], np.r_[at, opened]]):
                    why = 'hand would jam against the arm'
                elif not arm.camera_clear([np.r_[q, opened] for q in (above, at, grip)], everything):
                    why = 'camera would pass through a piece'
                else:
                    return dict(heading=heading, pitch=pitch, above=above, at=at, grip=grip, meets=meets, lift=lift, opened=opened)
    raise NoPlan(why)


def carry_path(arm, site, heading, pitch, piece, cloud, goal, seed, extra=0., slanted=False):
    """Joints carrying a held piece until its bounding-box centre is over ``goal``, then lowering it onto the table.

    ``site`` and ``piece`` are the measured gripper and piece poses. On the way
    the gripper turns with the arm's azimuth and straightens to vertical, and turns by ``extra`` radians more in the first half of it.
    ``slanted``: it does not straighten. So it gets farther out, and a piece that lay flat is put down flat.
    """
    ends = pitch if slanted else 0.
    grip = rotation(site[3:])
    held, hold = grip.T @ (piece[:3] - site[:3]), grip.T @ rotation(piece[3:])
    first = math.atan2(site[1], site[0])
    angle = math.atan2(goal[1], goal[0])
    for _ in range(4):
        turn = heading + angle - first + extra
        by = turn - heading if slanted else turn
        final = rotation([math.cos(by / 2), 0., 0., math.sin(by / 2)]) @ (grip if slanted else np.eye(3))
        there = cloud @ (final @ hold).T + final @ held  # The piece as it is let go, seen from the gripper.
        end = np.asarray(goal) - box_centre(there)[:2]
        angle = math.atan2(end[1], end[0])
    lowest = there[:, 2].min()
    r0, r1 = np.linalg.norm(site[:2]), np.linalg.norm(end)
    count = max(2, int(max(abs(angle - first) * max(r0, r1), abs(r1 - r0), abs(pitch) * .1, abs(extra) * .1) / .005))
    across, down = [], []
    for u in np.arange(1, count + 1) / count:  # An arc about the base stays inside the reach band.
        a, r = first + (angle - first) * u, r0 + (r1 - r0) * u
        q = arm.ik([r * math.cos(a), r * math.sin(a), site[2]], heading + a - first + extra * min(1., 2 * u), seed, pitch if slanted else pitch * (1 - u))
        if q is None:
            return None
        seed = np.r_[q, CLOSED]
        across.append(seed)
    height, floor = site[2], TABLE_Z - .0005 - lowest
    count = max(1, int((height - floor) / .002))
    for i in range(1, count + 1):
        q = arm.ik([*end, height + (floor - height) * i / count], turn, seed, ends)
        if q is None:
            return None
        seed = np.r_[q, CLOSED]
        down.append(seed)
    return across, down, turn


def plan_place(arm, scene, target, rng):
    """Carry a piece to a free spot, sometimes right beside others. It may come to rest on any side."""
    grasp = plan_grasp(arm, scene, target, rng)
    others, piece, cloud = scene.others(target), scene.poses[target], surface_points(scene.parts[target])
    tree = cKDTree(others)
    before, lift = arm.site(np.r_[grasp['grip'], CLOSED]), arm.site(np.r_[grasp['lift'], CLOSED])
    held = cloud @ (rotation(lift[3:]).T @ rotation(piece[3:])).T  # Upright as the gripper lets go of it, at a turn that depends on the goal.
    turned = [held @ rotation([math.cos(a / 2), 0., 0., math.sin(a / 2)]).T for a in np.arange(6) * math.pi / 12]
    reach = max(np.linalg.norm(points - box_centre(points), axis=1).max() for points in turned)  # In every direction, as it may tip over.
    lifted = np.r_[piece[:3] + lift[:3] - before[:3], piece[3:]]
    grid = [(r * math.cos(a), r * math.sin(a)) for r in np.arange(.15, .261, .01) for a in np.radians(np.arange(-90, 91, 5))]
    gaps = cKDTree(others[others[:, 2] < TABLE_Z + .05][:, :2]).query(grid)[0]
    clear, close = [], []
    for goal, gap in zip(grid, gaps):
        if np.linalg.norm(np.subtract(goal, scene.centre(target)[:2])) > .05:
            if gap > max(.03, reach + CLOSE):
                clear.append((np.asarray(goal), gap - reach))
            elif reach + .005 < gap <= reach + CLOSE:  # Still room for the usual placing error.
                close.append((np.asarray(goal), gap - reach))
    rng.shuffle(clear)
    rng.shuffle(close)
    goals = [*(close[:12] if rng.random() < CLOSE_SHARE else ()), *clear[:12]]
    if not goals:
        raise NoPlan('no clear place on the table')
    for goal, gap in goals:
        path = carry_path(arm, lift, grasp['heading'], grasp['pitch'], lifted, cloud, goal, np.r_[grasp['lift'], CLOSED])
        if (path and arm.passes_itself([np.r_[grasp['lift'], CLOSED], *path[0][::3], path[0][-1], *path[1][::10], path[1][-1]]) and arm.camera_clear([*path[0][::3], path[1][-1]], tree)
                and arm.clear([np.r_[grasp['lift'], CLOSED], *path[0][::3], path[0][-1], path[1][-1], np.r_[path[1][-1][:5], arm.opened]], tree, touch=True)):
            return dict(grasp, goal=goal.tolist(), goal_gap=float(gap))
    raise NoPlan('no reachable place goal')


def table_points(centre, half=.04, spacing=.003):
    """The table surface near a piece, as obstacle points; fingers may not dig into it."""
    axis = np.arange(-half, half, spacing)
    x, y = np.meshgrid(axis, axis)
    return np.c_[centre[0] + x.ravel(), centre[1] + y.ravel(), np.full(x.size, TABLE_Z - 2 * TOUCH)]


def stroke_height(cloud, tip=.007):
    """Height of the grasp site at which a piece with these surface points is pushed."""
    bottom, height = cloud[:, 2].min(), np.ptp(cloud[:, 2])
    return max(bottom + max(.0015, .35 * height), TABLE_Z + .0015) + tip


def push_stroke(arm, cloud, centre, goal, seed, gap=.006, tip=.007, pieces=None, quarters=(1, 0, -1, 2)):
    """Closed-jaw stroke that slides a piece from ``centre`` to ``goal``.

    The stroke is measured from where the fingers first meet the piece on this
    line, which for a bent or hollow piece is not the edge of its outline.
    With ``pieces`` the hand turns so that the wrist camera stays out of them.
    """
    travel = np.asarray(goal) - centre[:2]
    length = np.linalg.norm(travel)
    direction = travel / length
    back = ((cloud[:, :2] - centre[:2]) @ -direction).max()
    z = stroke_height(cloud, tip)
    own = cKDTree(cloud)
    for quarter in quarters:
        heading = math.atan2(direction[1], direction[0]) + quarter * math.pi / 2
        turn = rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
        aside = (turn @ JAW_FACE)[:2]  # The middle of the closed jaws, not the grasp site, belongs behind the piece.
        aside = aside - direction * (aside @ direction)
        behind = next((d for d in np.arange(back + .03, 0., -.001)
                       if arm.hand_hits(np.r_[centre[:2] - direction * d - aside, z], turn, CLOSED, own, touch=False)), None)
        if behind is None:
            continue
        behind -= MARGIN  # The full-size fingers carry it. Shrunken ones would pass over a tile unnoticed.
        start, end = (np.r_[centre[:2] + direction * d - aside, z] for d in (-behind - gap, length - behind))
        q, path = arm.ik(start + [0, 0, .05], heading, seed), []
        above = q
        count = max(1, int(np.linalg.norm(end - start) / .002))
        for i in range(count + 1):
            q = None if q is None else arm.ik(start + (end - start) * i / count, heading, np.r_[q, CLOSED])
            if q is None:
                break
            path.append(np.r_[q, CLOSED])
        leave = None if q is None else arm.ik(end + [0, 0, .05], heading, path[-1])
        if leave is not None and pieces is not None and not arm.camera_clear([np.r_[above, CLOSED], *path[::5], path[-1], np.r_[leave, CLOSED]], pieces):
            continue
        if leave is not None and arm.passes_itself([np.r_[above, CLOSED], *path[::5], path[-1], np.r_[leave, CLOSED]]) and arm.reaches([np.r_[above, CLOSED], path[0]]):
            return dict(above=np.r_[above, CLOSED], path=path, leave=np.r_[leave, CLOSED], length=float(np.linalg.norm(end - start)), heading=heading, aim=np.asarray(goal, float))
    return None


def push_from(arm, cloud, centre, goal, seed):
    """One stroke all the way to ``goal``, or as far as the arm can follow the line from where it stands."""
    travel = np.asarray(goal) - centre[:2]
    distance = np.linalg.norm(travel)
    return next((stroke for share in (1., .75, .5, .35) if share == 1. or share * distance >= PUSH_PART
                 if (stroke := push_stroke(arm, cloud, centre, centre[:2] + share * travel, seed)) is not None), None)


def steer(beside, centre, aim, way):
    """Direction in which the jaws should move to bring the piece at ``centre`` to ``aim``.

    Straight at the aim, while the piece lies square on the jaws. If its middle is ``beside`` theirs, in metres to the
    left, it turns away, so they push past it to the far side, more so the farther it is off. ``way`` is the direction
    so far, kept for the last stretch, where the bearing of the aim loses its meaning.
    """
    to_aim = np.subtract(aim, centre)
    if np.linalg.norm(to_aim) < STEER_UNTIL:
        return way
    return math.atan2(to_aim[1], to_aim[0]) + float(np.clip(beside * STEER_GAIN, -STEER_MOST, STEER_MOST))


def turned_by(angle, start):
    """The angle from ``start`` to ``angle`` the short way round."""
    return (angle - start + math.pi) % (2 * math.pi) - math.pi


class Room:
    """Pieces with the room that a hand keeps from them on its way to the next stroke: ``ROOM_OVER`` above them, ``ROOM_BESIDE`` to every side.

    Next to a piece just pushed, and where the next stroke begins, a hand must be nearer. So this holds from where it has gone ``LETS_GO`` sideways without
    getting farther from what it stood at, until it is within ``COMES_DOWN`` of the end, seen from above.
    """

    def __init__(self, points):
        near = [points + [0., 0., up] for up in np.arange(.002, ROOM_OVER + 1e-9, .002)]
        near += [points + [ROOM_BESIDE * math.cos(a), ROOM_BESIDE * math.sin(a), 0.] for a in np.arange(8) * math.pi / 4]
        self.points, self.tree = cKDTree(points), cKDTree(np.vstack([points, *near]))

    def kept(self, arm, way):
        """Whether the hand keeps the room through the joints ``way``, whose first and last are its ends. Looks every 2 mm or closer, whatever the distance between them."""
        middle = lambda q: (site := arm.site(q))[:3] + rotation(site[3:]) @ JAW_FACE
        way = [np.asarray(q, float) for q in way]
        dense = [way[0]]
        for before, after in zip(way, way[1:]):
            steps = max(1, int(np.ceil(np.linalg.norm(middle(after) - middle(before)) / .002)))
            dense += [before + (after - before) * step / steps for step in range(1, steps + 1)]
        way, hands = dense, np.array([middle(q) for q in dense])
        gaps, gone = self.points.query(hands)[0], np.linalg.norm(hands[:, :2] - hands[0, :2], axis=1)
        left = np.linalg.norm(hands[:, :2] - hands[-1, :2], axis=1)
        leaving = True
        for q, gap, far, near in zip(way, gaps, gone, left):
            leaving = leaving and (far < LETS_GO or gap - gaps[0] > .8 * far and far < ROOM_OVER + ROOM_BESIDE)
            if not leaving and near > COMES_DOWN and arm.hits(q, self.tree):
                return False
        return True


def around(arm, q, stroke, cloud, centre, others):
    """Joints that bring the closed jaws from ``q`` round the piece to the start of ``stroke`` without leaving the table.

    They back off, circle the piece and come up behind it. None if a piece, the camera or the reach is in the way.
    """
    here, there = arm.site(q), arm.site(stroke['path'][0])
    turned = lambda pose: 2 * math.atan2(pose[6], pose[3])  # The hand is upright.
    first, last, z = turned(here), turned(there), there[2]
    if abs(here[2] - z) > SAME_HEIGHT:  # The hand rode up on something, or the piece fell off the pile.
        return None
    start, end = here[:2] - centre[:2], there[:2] - centre[:2]
    own, pieces = cKDTree(cloud), cKDTree(others) if len(others) else None
    outline = np.linalg.norm(cloud[:, :2] - centre[:2], axis=1).max() + JAW_ROOM
    turn = turned_by(math.atan2(end[1], end[0]), math.atan2(start[1], start[0]))
    radius = max(np.linalg.norm(start) + .006, np.linalg.norm(end), outline if abs(turn) > .15 else 0.)
    count = max(1, int(abs(turn) * radius / .006))
    circle = [radius * (rotation([math.cos(a / 2), 0., 0., math.sin(a / 2)])[:2, :2] @ (start / np.linalg.norm(start))) for a in np.linspace(0, turn, count + 1)]
    joints = []
    for i, site in enumerate([*circle, end]):
        found = arm.ik([*(centre[:2] + site), z], first + turned_by(last, first) * min(1., i / count), joints[-1] if joints else q)
        if found is None:
            return None
        joints.append(np.r_[found, CLOSED])
    clear = (arm.passes_itself([q, *joints]) and arm.clear(joints, own, touch=True) and arm.camera_clear(joints, own)
             and (pieces is None or arm.clear([q, *joints], pieces, touch=True) and arm.camera_clear(joints, pieces))
             and (not arm.lessons or Room(np.vstack([others, cloud]) if len(others) else cloud).kept(arm, [q, *joints])))
    return joints if clear else None


def next_stroke(arm, cloud, centre, goal, seeds, pieces=None, quarters=(1, 0, -1, 2)):
    """The next stroke toward ``goal``: straight if possible, else a shorter or slanted one that still comes closer.

    Strokes that keep the wrist camera out of ``pieces`` come first, but any stroke is better than none.
    """
    travel = np.asarray(goal) - centre[:2]
    for avoid in (pieces, None) if pieces is not None else (None,):
        for turn, share in ((0., 1.), (0., .5), (.5, .7), (-.5, .7), (1., .5), (-1., .5)):
            c, s = math.cos(turn), math.sin(turn)
            way = share * np.array([c * travel[0] - s * travel[1], s * travel[0] + c * travel[1]])
            if np.linalg.norm(way) < .004:
                continue
            for seed in seeds:
                if (stroke := push_stroke(arm, cloud, centre, centre[:2] + way, seed, pieces=avoid, quarters=quarters)) is not None:
                    return stroke
    return None


def plan_push(arm, scene, target, rng):
    """Push a free piece to open table, well away from the others.

    Nothing may lie on it, but it may lie on others. The goal keeps ``PUSH_GAP`` to every other piece. Ways that
    lead past the other pieces come first. Among those, most plans take a goal within ``PUSH_NEAR`` that has full room
    if there is one; the rest choose among all goals alike. Other pieces may still be pushed along.
    """
    if covered(scene, target):
        raise NoPlan('something lies on top of the piece')
    cloud, centre = scene.clouds[target], scene.centre(target)
    others = scene.others(target)
    everything, own = cKDTree(others[:, :2]), cKDTree(np.vstack([others, cloud]))
    beside = others[others[:, 2] > cloud[:, 2].min() + .0015]
    level = cKDTree(beside[:, :2]) if len(beside) else None
    footprint = cloud[::3, :2]
    any_length = rng.uniform() < ANY_LENGTH_SHARE
    options = []
    for angle in np.arange(24) * math.pi / 12 + rng.uniform(0, math.pi / 12):
        direction = np.array([math.cos(angle), math.sin(angle)])
        for distance in np.arange(*PUSH, .02) + rng.uniform(0, .02):
            goal = centre[:2] + direction * distance
            if not .15 <= np.linalg.norm(goal) <= .25 or abs(math.atan2(goal[1], goal[0])) > math.radians(75):  # Farther out, a correcting stroke often finds no room.
                continue
            gap = float(everything.query(footprint + direction * distance)[0].min())
            if gap >= PUSH_GAP:
                blocked = level is not None and min(level.query(footprint + direction * d)[0].min() for d in np.arange(.005, distance, .005)) < .002  # Surface points lie 2 mm apart.
                later = not any_length and (distance > PUSH_NEAR or gap < CLEAR_GAP)
                options.append(((blocked, later, distance * rng.uniform(0, 2) - 2 * min(gap, CLEAR_GAP)), goal, gap))  # Room counts more than a short way.
    why = 'no open table in reach'
    for (blocked, *_), goal, gap in sorted(options, key=lambda option: option[0])[:12]:
        stroke = push_from(arm, cloud, centre, goal, arm.home)
        if stroke is None or arm.ik([*goal, TABLE_Z + .02], 0., stroke['leave']) is None:
            why = 'push out of reach'
            continue
        if not arm.camera_clear([*stroke['path'][::5], stroke['path'][-1]], own):
            why = 'camera would pass through a piece'
            continue
        if (arm.clear([np.r_[arm.home[:5], CLOSED], stroke['above']], own)
                and arm.clear([stroke['above'], stroke['path'][0]], own, touch=True)):
            return dict(stroke, goal=goal.tolist(), goal_gap=gap, blocked=bool(blocked))
        why = 'no room behind the piece for the closed jaws'
    raise NoPlan(why)


class WristView:
    """Which piece each wrist-camera ray sees first, from collision shapes; no image is rendered."""

    def __init__(self, arm, scene):
        import mujoco  # Optional simulation dependency.

        self.mj = mujoco
        spec = mujoco.MjSpec.from_string(arm.robot.doc['mjcf_source'])
        spec.meshdir = os.environ.get('SO101_ROBOT_ASSETS', spec.meshdir)  # The robot file names the folder where its meshes once lay.
        flags = dict(contype=0, conaffinity=0, group=1)
        for i, raw in enumerate(scene.parts):
            body = spec.worldbody.add_body(name=f'piece{i}', mocap=True)
            for k, shape in enumerate(json.loads(raw)['shapes']):
                pose = dict(pos=shape['pose']['xyz'], quat=shape['pose']['quat'], **flags)
                if shape['kind'] == 'box':
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=shape['half_extents_m'], **pose)
                elif shape['kind'] == 'convex_hull':
                    spec.add_mesh(name=f'piece{i}_{k}', uservert=np.ravel(shape['vertices_m']))
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'piece{i}_{k}', **pose)
                else:
                    radius = shape.get('radius_m', shape.get('outer_radius_m'))
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, shape['half_length_m'], 0], **pose)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.mocap = [self.model.body(f'piece{i}').mocapid[0] for i in range(len(scene.parts))]
        self.joints = [self.model.joint(j['name']).qposadr[0] for j in arm.robot.joints]
        self.camera = self.model.camera('wrist_cam').id
        focal = 240 / math.tan(math.radians(self.model.cam_fovy[self.camera]) / 2)
        x, y = np.meshgrid(np.arange(2, 640, 4), np.arange(2, 480, 4))
        rays = np.c_[(x.ravel() - 320) / focal, -(y.ravel() - 240) / focal, -np.ones(x.size)]
        self.rays = rays / np.linalg.norm(rays, axis=1)[:, None]

    def pixels(self, q, poses, target):
        """Visible target pixels in a 640x480 frame. The camera's own housing is not an obstacle."""
        return self.seen(q, poses)[target]

    def seen(self, q, poses):
        """``pixels`` of every piece."""
        self.data.qpos[self.joints] = q
        self.data.mocap_pos[self.mocap], self.data.mocap_quat[self.mocap] = poses[:, :3], poses[:, 3:]
        self.mj.mj_fwdPosition(self.model, self.data)
        turn = self.data.cam_xmat[self.camera].reshape(3, 3)
        hit, distance = np.full(len(self.rays), -1, np.int32), np.zeros(len(self.rays))
        self.mj.mj_multiRay(self.model, self.data, self.data.cam_xpos[self.camera], (self.rays @ turn.T).ravel(), np.array([1, 1, 1, 0, 0, 0], np.uint8),
                            True, self.model.body('camera_mount').id, hit, distance, None, len(self.rays), 10.)
        bodies = np.where(hit >= 0, self.model.geom_bodyid[hit], -1)
        return [16 * int((bodies == self.model.body(f'piece{i}').id).sum()) for i in range(len(self.mocap))]

    def fewest_pixels(self, shots, target):
        """The smallest number of visible pixels among ``(joints, piece poses)`` moments."""
        return min(self.pixels(q, poses, target) for q, poses in shots)


class WristViewAside:
    """``fewest_pixels`` worked out in a short-lived copy of this process.

    Building a camera model takes 0.1 s, but leaves about 400 MB behind in the process that does it.
    """

    def __init__(self, arm, scene, kind=None):
        self.arm, self.scene, self.kind = arm, scene, kind or WristView

    def fewest_pixels(self, shots, target):
        return int(self.answer(lambda view: view.fewest_pixels(shots, target)))

    def seen(self, q, poses):
        return json.loads(self.answer(lambda view: json.dumps(view.seen(q, poses))))

    def each_pixels(self, shots, target):
        """``pixels`` of every one of ``(joints, piece poses)``."""
        return json.loads(self.answer(lambda view: json.dumps([view.pixels(q, poses, target) for q, poses in shots])))

    def answer(self, question, tries=4):
        """What ``question`` says about a ``WristView``, as text. The copy needs about 400 MB for a moment. If it gets killed or finds none, it is asked again a little later: the answer is the same."""
        for number in range(tries):
            if number:
                time.sleep(2. ** number)
            if text := self._once(question):
                return text
        raise RuntimeError(f'the camera check failed in its own process {tries} times')

    def _once(self, question):
        read, write = os.pipe()
        child = os.fork()
        if not child:
            status = 1
            try:
                os.close(read)
                os.write(write, str(question(self.kind(self.arm, self.scene))).encode())
                status = 0
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)  # Nothing of the parent's may be cleaned up here.
        os.close(write)
        with os.fdopen(read, 'rb') as answer:
            text = answer.read()
        ended = os.waitpid(child, 0)[1]
        if ended or not text:
            print(f'the camera check ended with status {ended} (9: killed, as when memory runs out)', flush=True)
            return None
        return text.decode()


def camera_fovy(arm):
    """The wrist camera's vertical field of view in degrees."""
    return float(next(camera.get('fovy') for camera in ElementTree.fromstring(arm.robot.doc['mjcf_source']).iter('camera') if camera.get('name') == 'wrist_cam'))


def image_position(camera, point, fovy):
    """Normalized image coordinates (0.5, 0.5 is the centre) and distance, or None behind the camera."""
    local = rotation(camera[3:]).T @ (np.asarray(point) - camera[:3])
    if local[2] > -1e-6:
        return None
    focal = .5 / math.tan(math.radians(fovy) / 2)
    return .5 + focal * local[0] / -local[2] * 480 / 640, .5 - focal * local[1] / -local[2], float(np.linalg.norm(local))


def plan_view(arm, scene, target, rng):
    centre, others = scene.centre(target), scene.others(target)
    tree, wrist = cKDTree(np.vstack([others, scene.clouds[target]])), WristView(arm, scene)
    fovy = float(wrist.model.cam_fovy[wrist.camera])
    out = centre[:2] / np.linalg.norm(centre[:2])
    options = [(dz, back, side, turn) for dz in np.arange(.04, .105, .01) for back in np.arange(-.08, .081, .02)
               for side in np.arange(-.06, .061, .02) for turn in np.radians((-60, -30, 0, 30, 60))]
    why, looks = 'no centred view in reach', 0
    for i in rng.permutation(len(options))[:400]:
        if looks == 8:
            break
        dz, back, side, turn = options[i]
        site = np.r_[centre[:2] - out * back + np.array([-out[1], out[0]]) * side, centre[2] + dz]
        heading = math.atan2(out[1], out[0]) + turn
        q = arm.ik(site, heading, arm.home)
        if q is None:
            continue
        q = np.r_[q, CLOSED]
        seen = image_position(arm.site(q, 'wrist_cam'), centre, fovy)
        if seen is None or max(abs(seen[0] - .5), abs(seen[1] - .5)) > .1 or not .07 <= seen[2] <= .15:
            continue
        up = arm.ik(np.r_[site[:2], max(site[2], others[:, 2].max() + .06)], heading, q)
        path = [np.r_[arm.home[:5], CLOSED], *([] if up is None else [np.r_[up, CLOSED]]), q]
        if not arm.clear(path, tree):
            why = 'arm would hit a piece'
            continue
        looks += 1
        if wrist.pixels(q, scene.poses, target) < 1.1 * VIEW_PIXELS:
            why = 'piece is hidden or too small'
        else:
            return dict(path=path[1:], wrist=wrist, fovy=fovy)
    raise NoPlan(why)


PLANNERS = dict(view=plan_view, grasp=plan_grasp, push=plan_push, place=plan_place)


def base_is_clear(arm, scene):
    """Nothing lies in the robot's base or in the arm at its start position."""
    points = np.vstack([*scene.clouds, *scene.wall_points])
    near = (np.linalg.norm(points[:, :2], axis=1) < .085) | ((points[:, 0] < 0) & (points[:, 0] > -.12) & (np.abs(points[:, 1]) < .07))
    return not near.any() and not arm.hits(np.r_[arm.home[:5], CLOSED], cKDTree(points)) and not arm.hits(np.r_[arm.home[:5], arm.opened], cKDTree(points))


def plan(arm, scene, command, target, rng):
    if not base_is_clear(arm, scene):
        raise NoPlan('pile overlaps the robot base')
    return PLANNERS[command](arm, scene, target, rng)
