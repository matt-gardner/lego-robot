"""Get rid of pieces that ride on the held one: tip it until they slide off, then go on as before.

A piece pulled out from under others takes along what lies on it, and the verdict refuses a place with which another
piece came along farther than ``CARRIED_ALONG``. So as soon as the jaws alone carry the piece, the wrist turns and the
hand leans until nothing lies on it any more. Meanwhile the riders' middle stays as near to its place as the arm can
keep it: they hardly travel, and fall back to where they came from.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101.arm_planner import rotation
from so101.demo_recorder import DT
from so101.grasp_continuation import follow, turn_between

ROSE, ON, OFF = .005, .002, .004  # Metres that a piece has risen, and how near it is to the held one, to ride on it; and how far away to be off it. Surface points lie 2 mm apart: those of pieces that touch may be 1.5 mm from each other.
RIDES = .01, .03  # Metres that riders have come along during the lift at which the hand tries to tip them off. At its end it tries whatever they came.
STEEP, FALLS = math.radians(115), math.radians(95)  # How far the riders' seat is tipped at most, from level; and where they fall at the latest. Hollow pieces that sit on studs stay on a slope of 57 degrees.
SPEED, LEAST_S = 1.2, .5  # Radians a second of the fastest joint on average, and the seconds that a way takes at least.
TURNS, LEANS = np.radians(np.arange(-180, 181, 20)), np.radians(np.arange(-100, 101, 20))
STEP = math.radians(15)  # Of a way that is looked at.
OUT, UP = (-.03, -.015, 0., .015, .03, .045), (0., .015, .03, .045, .06, .08)  # Metres from its place at which the riders' middle may be on the way: away from the robot, and up.
ENDS, WAYS, AGAIN = 16, 4, 20  # Ends looked at, ways given back, and how often one is laid anew round what is in its way.
MARGIN, LEFT = .003, 1.3  # Metres that must be left of what riders may come along; and times that which a way may ask for. They fall earlier than is reckoned, and the engine has the last word.
STAYS_S, LOOK_S = .2, .03  # Seconds that the piece is watched in the hand after all; and between two looks at the riders.
TRAILS, SLIPS = math.radians(17), .003  # Radians that a joint may trail its order; and metres that the piece may slip in the hand during ``STAYS_S``. Before that it may turn in the jaws: it is carried on as it is held in the end.


def riding(clouds, poses, start, target):
    """The pieces that lie on ``target``, or hang on it, and came up with it. Ask when nothing else carries that."""
    poses, start = np.asarray(poses, float), np.asarray(start, float)
    held, found = None, []
    for i in np.flatnonzero(poses[:, 2] - start[:, 2] > ROSE):
        if i != target:
            held = cKDTree(at(clouds[target], poses[target])) if held is None else held
            if held.query(at(clouds[i], poses[i]), distance_upper_bound=ON)[0].min() < ON:
                found.append(int(i))
    return found


def at(cloud, pose):
    """The points of a piece that lies at ``pose``."""
    return cloud @ rotation(pose[3:]).T + pose[:3]


def seat(pose, points, centres):
    """The piece's own axis, as a world direction, that points to those who lie on it."""
    near = cKDTree(points)
    away = np.array([centre - points[near.query(centre)[1]] for centre in centres])
    out = (away / np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]).mean(0)
    axes = rotation(pose[3:]).T
    at = int(np.abs(axes @ out).argmax())
    return axes[at] * np.sign(axes[at] @ out)


def placed(arm, q, local, goal, rounds=10):
    """``q`` with the first four joints changed so that the point ``local`` of the hand is at ``goal``, or None. The hand leans as before: the upper arm, the forearm and the hand bend about the same axis."""
    q, whole = np.array(q, float), sum(q[1:4])

    def at(q):
        site = arm.site(q)
        return site[:3] + rotation(site[3:]) @ local
    for _ in range(rounds):
        here = at(q)
        if np.linalg.norm(goal - here) < 5e-4:
            return q
        slope = np.empty((3, 3))
        for joint in range(3):
            moved = q.copy()
            moved[joint] += 1e-4
            moved[3] -= 1e-4 * (joint > 0)
            slope[:, joint] = (at(moved) - here) / 1e-4
        q[:3] += np.clip(np.linalg.solve(slope.T @ slope + 1e-6 * np.eye(3), slope.T @ (goal - here)), -.3, .3)
        q[3] = whole - q[1] - q[2]
    return None


class Tipping:
    """Ways to tip the piece that the hand holds at joints ``q``, with its riders.

    ``points``: the held piece's surface. ``centres``: the riders' middles. ``others``: a tree of what lies around
    without them. ``left``: metres that they may still come along.
    """

    def __init__(self, arm, q, limits, pose, points, centres, others, left):
        self.arm, self.q, self.limits, self.others, self.left = arm, np.asarray(q, float), limits, others, left
        site = arm.site(self.q)
        hand, self.middle = rotation(site[3:]), centres.mean(0)
        self.local, self.seat = hand.T @ (self.middle - site[:3]), hand.T @ seat(pose, points, centres)
        self.riders, self.piece = (centres - site[:3]) @ hand, ((points - site[:3]) @ hand)[::3]
        out = self.middle * [1., 1., 0.]
        self.places = [out / np.linalg.norm(out) * a + [0., 0., b] for a in OUT for b in UP]
        self.here = next(i for i, place in enumerate(self.places) if not place.any())
        self.free = {}

    def tilt(self, q):
        """Radians between up and the side on which the riders lie."""
        return math.acos(np.clip(rotation(self.arm.site(q)[3:])[2] @ self.seat, -1., 1.))

    def within(self, q):
        return bool((q[:5] > self.limits[:5, 0] + .01).all() and (q[:5] < self.limits[:5, 1] - .01).all())

    def blocked(self, q):
        """Whether the hand or the held piece is in others at ``q``, or the hand in the arm itself."""
        key = q.tobytes()
        if key not in self.free:
            site = self.arm.site(q)
            self.free[key] = not (self.arm.jams(q) or self.arm.hits(q, self.others, touch=True) or planner.any_within(self.others, self.piece @ rotation(site[3:]).T + site[:3], .001))
        return not self.free[key]

    def way(self, lean, turn):
        """The way on which the riders travel least that leans and turns the hand by so much, or None."""
        count = max(2, math.ceil(max(abs(lean), abs(turn)) / STEP))
        layers = [[(self.q, self.here)]]
        for k in range(1, count + 1):
            layer = []
            for i, place in enumerate(self.places):
                near = min(layers[-1], key=lambda node: np.linalg.norm(self.places[node[1]] - place))[0]
                q = placed(self.arm, np.r_[near[:3], sum(self.q[1:4]) + lean * k / count - near[1] - near[2], self.q[4] + turn * k / count, self.q[5]], self.local, self.middle + place)
                if q is not None and self.within(q):
                    layer.append((q, i))
            if not layer:
                return None
            layers.append(layer)
        where = [np.array([self.riders @ rotation(site[3:]).T + site[:3] for site in (self.arm.site(q) for q, _ in layer)]) for layer in layers]
        steep = next((k for k, layer in enumerate(layers) if self.tilt(layer[0][0]) > FALLS), count)
        barred = [np.zeros(len(layer), bool) for layer in layers]
        for _ in range(AGAIN):
            costs, came = [np.zeros(1)], []
            for k in range(1, count + 1):
                step = np.linalg.norm(where[k][:, None] - where[k - 1][None], axis=3).max(2) * (1. if k <= steep else .2)
                swing = np.abs(np.array([q for q, _ in layers[k]])[:, None, :3] - np.array([q for q, _ in layers[k - 1]])[None, :, :3]).max(2)
                whole = costs[-1][None] + step + .01 * swing + np.where(swing > .6, np.inf, 0.)
                whole[barred[k]] = np.inf
                came.append(whole.argmin(1))
                costs.append(whole.min(1))
            at = int(costs[-1].argmin())
            if not np.isfinite(costs[-1][at]):
                return None
            path = [at]
            for back in reversed(came):
                path.append(int(back[path[-1]]))
            path.reverse()
            travel = float(sum(np.linalg.norm(where[k][path[k]] - where[k - 1][path[k - 1]], axis=1).max() for k in range(1, steep + 1)))
            if travel > LEFT * self.left:
                return None
            hit = [k for k in range(2, count + 1) if self.blocked(layers[k][path[k]][0])]
            if not hit:
                rows = [layers[k][i][0] for k, i in enumerate(path)]
                return dict(joints=rows, tilt=self.tilt(rows[-1]), travel=travel, lean=lean, turn=turn)
            for k in hit:  # What is lower there is in the way all the more.
                at = self.places[layers[k][path[k]][1]]
                barred[k] |= [abs((self.places[i] - at)[:2]).max() < 1e-9 and self.places[i][2] <= at[2] for _, i in layers[k]]
        return None

    def ways(self):
        """The best of them: those that tip far enough, or else farthest, and of these the ones on which the riders travel least."""
        wanted = []
        for turn in TURNS:
            for lean in LEANS:
                end = self.q + [0., 0., 0., lean, turn, 0.]
                if (lean or turn) and self.limits[4, 0] < end[4] < self.limits[4, 1]:
                    reach = self.tilt(end)
                    if reach > self.tilt(self.q) + math.radians(20):
                        wanted.append((round(max(0., FALLS - reach) / math.radians(10)), turn_between(self.arm.site(self.q)[3:], self.arm.site(end)[3:]), lean, turn))
        found = []
        for _, _, lean, turn in sorted(wanted)[:ENDS]:
            way = self.way(lean, turn)
            if way:
                found.append(way)
        return sorted(found, key=lambda way: (round(max(0., FALLS + math.radians(5) - way['tilt']) / math.radians(10)), way['travel']))[:WAYS]


def orders(joints, speed):
    """Joint targets, one a control tick, through the rows ``joints``, from ``speed`` to rest."""
    turned = np.abs(np.diff(joints, axis=0)).max(1).sum()
    return follow(joints, speed, max(LEAST_S, turned / SPEED))


def tried(world, clouds, target, riders, along, way, speed, onward):
    """Carry out ``way`` in the engine until the riders are off, then turn back and go to ``onward``. The orders if that goes well, else None; and what came of it.

    ``along``: metres that every piece came along until now. The caller puts the world back.
    """
    given, seen, off = [], [(world.arm_poses(), world.poses())], set()

    def tick(order):
        gravity, stiffness = world.arm_gravity_torque(order.tolist())  # As the recorder does it.
        applied = order.copy()
        applied[:5] += np.asarray(gravity[:5]) / stiffness
        world.control(applied.tolist())
        world.step(1)
        given.append(order)
        return np.abs(applied - world.joints())[:5].max() < TRAILS

    def in_hand():
        hand, piece = np.asarray(world.arm_poses()[4], float), np.asarray(world.poses()[target], float)
        return rotation(hand[3:]).T @ (piece[:3] - hand[:3])

    def look():
        seen.append((world.arm_poses(), world.poses()))
        poses = np.asarray(world.poses(), float)
        held = cKDTree(at(clouds[target], poses[target]))
        near = {i for i in riders if held.query(at(clouds[i], poses[i]), distance_upper_bound=OFF)[0].min() < OFF}
        off.update(set(riders) - near)
        return near
    every = round(LOOK_S / DT)
    for number, order in enumerate(orders(way['joints'], speed), 1):
        if not tick(order):
            return None, 'a joint did not follow'
        if number % every == 0 and not look():
            break
    else:
        if look() - off:
            return None, 'they stay on it'
    now = given[-1]
    passed = int(np.argmin([np.abs(row - now).max() for row in way['joints']]))
    speed = (given[-1] - given[-2]) / DT
    for number, order in enumerate(orders(np.array([now, *way['joints'][1:passed][::-1], onward]), speed), 1):
        if not tick(order):
            return None, 'a joint did not follow on the way back'
        if number % every == 0:
            seen.append((world.arm_poses(), world.poses()))
    before = in_hand()
    for _ in range(round(STAYS_S / DT)):
        tick(given[-1])
    near = look()
    came = along + planner.carried_along([arm[4] for arm, _ in seen], [bodies for _, bodies in seen], target)
    far = float(came[riders].max())
    jaws = {int(link) for link, body, *_ in world.current_arm_contacts() if body == target + 1}
    if near:
        return None, 'one lies on it again'
    if far > planner.CARRIED_ALONG - MARGIN:
        return None, f'they came along {1e3 * far:.0f} mm'
    if not set(planner.FINGERS) <= jaws or np.linalg.norm(in_hand() - before) > SLIPS:
        return None, 'the piece got out of the jaws'
    return np.array(given), f'off after {1e3 * far:.0f} mm'
