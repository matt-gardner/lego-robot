"""Finish a grasp from wherever a hand is right now, as close as possible to what it was about to do.

``arm_planner.plan_grasp`` starts from the arm's home and takes the first grasp that fits. Here the hand is already
near the piece and moving. ``corrections`` offers ways to go on, nearest first:

``carry on``    the jaws press on the piece, or close around it right now, or the hand already rests at a grasp with the piece
                between its open jaws: close and lift.
``as recorded`` nothing is touched and the hand is still well above or away from the piece: to rest above the piece, already
                turned, then straight down, with the grasps, jaw openings and times of ordinary recordings.
``straight``    nothing is touched and the hand is already down beside the piece: one smooth motion from the present joints
                and speed to a grasp.
``small move``  a piece is touched, or no straight way works: open just enough and slide or turn across at this height;
                where that is blocked or fails, rise as little as needed on the way across. Of the ways that work the
                shortest is taken, and pushing the piece along counts as extra way.
``back up``     the last resort: open, rise 1, 2, 3 or 5 cm, the least that works, look again, then a smooth motion.

Of the possible grasps the one nearest to where the other hand was heading comes first (for a small move: nearest to
where the hand is), because a different grasp is not a wrong one. Whether a way works is decided by carrying it out in
the engine, with the recorder's own check.

Everything starts from where the hand is. Where something holds it up and its order has run ahead, the order comes back
first (``let_up``); otherwise the hand would jump to that order as soon as it is free.
"""
import itertools
import math

import numpy as np
from scipy.spatial import cKDTree

from so101 import arm_planner as planner
from so101 import demo_recorder
from so101.arm_planner import CLOSED, FINGERS, TABLE_Z, rotation
from so101.demo_recorder import DT
from so101.episodes import _own
from so101.correction_selection import spreads
from so101.finger_room import Roomy, numbered
from so101.demo_recorder import DT, FPS

LEVER = .05  # Metres. Turning the hand by an angle counts like moving it by the arc at this distance, 0.9 mm a degree.
WIDE_COSTS = .005  # Metres. Wider pieces slip more easily, so an easy grasp may be this much farther away.
HEIGHTS = (0., .01, .02, .03, .05)  # Above the grasp, where the way may bend down to it.
RISES = (0., .005, .01, .015, .02, .03, .05)  # Of a small move, above the higher of its two ends.
LOOSEN, NEARBY = .1, 12  # Radians to open before anything held is planned for, and grasps looked at.
ENOUGH, MOST_TRIES = 2, 14  # Failures at one rise after which only higher ones are tried, and ways simulated.
PUSH_FREE = .002  # Metres the piece may be pushed along before that counts as extra way.
# Seconds a leg takes for its radians and metres. As in recordings, which take 2.5 s from the arm's home to above the piece
# and 1.5 s for the last 5 cm.
APPROACH, DESCENT = (2.5, 1.9, .30), (1.5, .5, .05)
LEAST_S, OPEN_S = .2, 1.  # For one leg of the way, and for each radian that the jaws open or narrow on a small move.
PEAK = 1.875 * 1.9 / 2.5, 1.875 * .05 / 1.5  # Radians and metres a second: the most that recordings reach on their way from home and on their way down.
QUICK, QUICK_SETTLE_S = (.15, .2), (.1, .2)  # Seconds to speed up and to brake on a quick way; and to wait and to take out the remaining error after it.
EARLY = .3, .35  # The same two for hands that are still moving: gentler, as they also have to leave their old course.
GENTLE, MOST_LONGER = 4.5, 2.  # Of the spreads in ``correction_selection``, whose limit is 6: the rest is for an order that is ahead of the hand.
TURNS = .1  # Radians a second of an arm joint's order, from which a hand is under way even if it stays in place.
SOFT = .03  # Within this of either end of the way the fingers may brush loose pieces, as they may in recordings.
BEGINS = .0005  # Metres that no part of the arm moves in the first tick of a way, apart from the speed the hand had: six joints at up to .5 m, 1e-4 radians each, and some more.
SHUT = -.1  # Radians. Only jaws that mean to close go below this; the least opening for any grasp lies above.
LET_GO, LIFTS, BACK_UP = .2, (.05, .04, .03, .02), (.01, .02, .03, .05)  # Radians to open; metres to lift a piece, highest first; metres to back up, lowest first.
LOW, BESIDE = .025, .04  # Metres above the piece's highest point and sideways from its middle. A hand within both is already down beside it.
INWARD, IN_STEP, OVERHEAD = (.05, .035, .02), .005, (0., .04, .08)  # Metres from the grasp along the fingers where the straight way in may begin; its steps; and how far above that the hand may come from.
STOPS = .05, .04, .03, .02  # Metres above the grasp at which recordings come to rest before going down: the highest within reach.
OVER = .006, math.radians(6)  # A hand this near to the line above the grasp, and this well turned, only has to go down.
NEAR = .08  # Metres. A hand that stands this near to its grasp gets going at once. Farther away recordings rest too, before they start.
IN_PLACE = .0045, .0025, math.radians(6), .02  # Metres sideways and up or down from a grasp, turn, and metres a second, within which only closing is missing.
THERE = .003, math.radians(3), .05  # Metres, turn and jaw angle left of a way that is not worth going any more. The arm may stay 2 mm beside where it is told to be, however long it settles.
HELD_OFF = .006, math.radians(6)  # The same for a hand that another piece keeps from its place although it is told to be there.
MEETS_STEP = .085  # Radians. ``Arm.contact`` looks at jaw angles this far apart, so jaws that touch may seem to be past the piece by so much.
CLOSING = .05  # Radians a second. Jaws ordered to close faster than this, in a hand that stands, are closing on the piece.
GONE_S = .25  # Seconds without touch in a lift after which the piece is lost. Of 24 lifts that worked none was without touch for more than .04 s.
CLOSE_S, LIFT_S = 1., 1.5  # As in recordings.
FREE_STEP, FREE_STEPS, FREE_STEP_S, RESTS = .02, 5, .6, .1  # Metres a step and steps that a lift goes on while the pile still carries more than this share of the piece's weight, which the verdict would not count as held; seconds a step.
HOLD_S = .3  # Seconds that recordings hold the piece with the order to close all the way, before they lift.
STUCK, TRAILS_S, LET_UP_S, LET_UP_QUICK_S = .008, .2, .3, .2  # Metres and seconds that a free hand may be behind its order; and seconds to take an order back, before the way begins and during it.
FINE_LEANS, FINE_TURNS = np.radians([0., -5., 5., -10., 10., -20., 20., -25., 25., -35., 35.]), np.radians([0., -6., 6., -12., 12.])  # Leans, and turns of the jaws against the piece's sides, that are tried once all usual ones fail.
NO_WAY_IN = 'no graspable sides', 'no room for the hand'  # Why a piece cannot be grasped from anywhere.
LOOKS_AWAY = math.radians(15)  # Of the base, from the direction to the piece: beyond it leans are taken for a base that faces the piece.
RISE_TURN = math.radians(8)  # How far the hand may turn while it lifts straight up. Five joints cannot keep every attitude.
TWISTS = 0.,  # Radians between the jaws' closing way and a piece's sides, in the order in which they are tried. Recordings always close square on.
APART = (.004, math.radians(10))  # A grasp nearer than this to one that failed is no new try; twice this after two failures, and so on.
TWIN_FROM, TWIN_LIKE, NEARLY_TWIN, TWINS_ASKED = 80., (.03, math.radians(8)), (.02, math.radians(29)), (24, 400)  # Degrees of the wrist from which the same grasp half a turn round is asked for; metres and turn within which one is that; the same for one with other leans or jaws askew, asked for where the very twin is blocked; and how many of each are tried.


def turn_between(a, b):
    """Radians between two attitudes given as wxyz."""
    return 2 * math.acos(min(1., abs(float(np.dot(a, b)))))


def quaternion(turn):
    """wxyz of a rotation matrix."""
    w = math.sqrt(max(0., 1 + turn[0, 0] + turn[1, 1] + turn[2, 2])) / 2
    x, y, z = (math.copysign(math.sqrt(max(0., 1 + 2 * turn[i, i] - np.trace(turn))) / 2, v)
               for i, v in enumerate((turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1])))
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def shut(targets):
    """The first row at which the jaws were told to close all the way, or None. Narrowing them on the way to a piece does not count."""
    found = np.flatnonzero(np.asarray(targets)[:, 5] < SHUT)
    return int(found[0]) if len(found) else None


def aim(arm, targets):
    """Where a plan is heading: the grasp site's pose when the jaws begin to close all the way, or else at the end.

    A plan that starts with closed jaws may open them and close again; without that it heads for its end.
    """
    targets = np.asarray(targets, float)
    jaw = targets[:, 5]
    opened = int(np.argmax(jaw > SHUT)) if (jaw > SHUT).any() else len(jaw)
    row = shut(targets[opened:])
    if row is None:
        return arm.site(targets[-1])
    before = jaw[max(opened, opened + row - 30):opened + row]  # Closing takes less than a second.
    return arm.site(targets[opened + row - len(before) + int(np.flatnonzero(before >= before.max() - .02)[-1])])


def smooth_way(points, speed, seconds):
    """Joint targets, one a control tick, through ``points`` from ``speed`` to rest without stopping between.

    Quintic pieces with no acceleration at the points. A joint that turns round at a point is momentarily still there.
    """
    points = np.asarray(points, float)
    slopes = np.diff(points, axis=0) / np.asarray(seconds, float)[:, None]
    speeds = [np.asarray(speed, float)]
    for a, b in zip(slopes, slopes[1:]):
        same = a * b > 0
        speeds.append(np.where(same, 2 * a * b / np.where(same, a + b, 1.), 0.))
    speeds.append(np.zeros(points.shape[1]))
    way = []
    for p, q, v, w, s in zip(points, points[1:], speeds, speeds[1:], seconds):
        count = max(1, round(s / DT))
        s, u = count * DT, (np.arange(1, count + 1) / count)[:, None]
        rest = u ** 3 * (10 - 15 * u + 6 * u * u)
        way.append(p + (q - p) * rest + v * s * (u - u ** 3 * (6 - 8 * u + 3 * u * u)) + w * s * u ** 3 * (-4 + 7 * u - 3 * u * u))
    return np.vstack(way)


def follow(points, speed, seconds):
    """Joint targets, one a control tick, along the line through ``points`` from ``speed`` to rest.

    The part of ``speed`` that leads along the line carries the motion on; the rest dies out within the first moments.
    """
    points, speed = np.asarray(points, float), np.asarray(speed, float)
    points = points[np.r_[True, np.abs(np.diff(points, axis=0)).max(1) > 1e-9]]
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    along, tangent = 0., np.zeros(6)
    if length[-1] > 1e-6:
        near = min(length[-1], .02)
        tangent = np.array([np.interp(near, length, column) for column in points.T]) - points[0]
        tangent /= np.linalg.norm(tangent)
        along = max(0., float(speed @ tangent))
        if along:
            seconds = min(seconds, 2.2 * length[-1] / along)  # Longer, it would overshoot and come back.
    seconds = max(seconds, .1)
    s = np.clip(smooth_way([[0.], [length[-1]]], [along], [seconds])[:, 0], 0., length[-1])
    way = np.stack([np.interp(s, length, column) for column in points.T], 1)
    fade = min(.4, seconds)
    u = np.minimum(1., np.arange(1, len(way) + 1) * DT / fade)
    return way + np.outer(fade * (u - u ** 3 * (6 - 8 * u + 3 * u * u)), speed - along * tangent)


def facing(arm, centre, seed):
    """``seed`` with the base turned toward a piece, also one too far out for an upright hand. The leans of a grasp are in the plane of the arm, so the base must be right."""
    seed = np.r_[np.asarray(seed, float)[:5], 0.]
    for share in (1., .9, .8, .7, .6, .5):
        if (q := arm.ik([*(share * np.asarray(centre[:2])), max(centre[2], TABLE_Z + .015)], 0., arm.home)) is not None:
            return np.r_[q[0], seed[1:]]
    return seed


def nearest_grasps(arm, scene, target, toward, seed, finer=True):
    """Every place and attitude for a grasp as ``(cost, site, turn, lean, heading, pitch)``, nearest to ``toward`` first, then, for lessons, the ``finer_grasps`` unless told not to. Not yet tested."""
    cloud, piece, seed = scene.clouds[target], rotation(scene.poses[target][3:]), np.asarray(seed, float)
    if arm.lessons and arm.faces and abs((there := facing(arm, scene.centre(target), seed))[0] - seed[0]) > LOOKS_AWAY:
        seed = there
    seed = seed - [0., 0., 0., .1, 0., 0.]  # Only the pan angle matters, and at its limit the wrist would not bend.
    bend, up = arm.bend(seed), int(np.abs(piece[2]).argmax())
    up = piece[:, up] * np.sign(piece[2, up])
    aligned = math.atan2(bend @ np.cross([0., 0., 1.], up), up[2])
    fits = abs(up @ bend) < math.sin(math.radians(10)) and abs(aligned) < math.radians(60)
    found, limits = [], arm.shover or arm
    pitches, twists = limits.pitches or planner.PITCHES, limits.twists or TWISTS
    for pitch in dict.fromkeys((aligned, *pitches) if fits else pitches):
        lean = arm.lean(seed, pitch)
        axes = lean.T @ piece
        level = axes[:2, np.linalg.norm(axes[:2], axis=0) > .5]
        for heading in (math.atan2(y, x) + half + twist for twist in twists for x, y in level.T for half in (0., math.pi)):
            width = np.ptp(cloud @ lean[:, :2] @ [math.cos(heading), math.sin(heading)])
            turn = lean @ rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
            turned = LEVER * turn_between(quaternion(turn), toward[3:])
            for local in planner.grasp_sites(cloud @ lean, heading, TABLE_Z if abs(pitch) < .05 else None, limits.slope, limits.width):
                site = lean @ local
                cost = np.linalg.norm(site - toward[:3]) + turned + WIDE_COSTS * (width > planner.EASY_GRASP_WIDTH)
                found.append((float(cost), site, turn, lean, heading, pitch))
    found = sorted(found, key=lambda row: row[0])
    return numbered(found + (finer_grasps(arm, scene, target, toward, seed) if finer else [])) if arm.lessons else found


def finer_grasps(arm, scene, target, toward, seed):
    """Further options as from ``nearest_grasps``, for pieces that others hem in: leans between the usual ones, and jaws up to 12 degrees askew to the piece's sides. Least askew first."""
    cloud, piece, found = scene.clouds[target], rotation(scene.poses[target][3:]), []
    for pitch in FINE_LEANS:
        lean = arm.lean(seed, pitch)
        axes = lean.T @ piece
        for x, y in axes[:2, np.linalg.norm(axes[:2], axis=0) > .5].T:
            for half, askew in itertools.product((0., math.pi), FINE_TURNS):
                heading = math.atan2(y, x) + half + askew
                turn = lean @ rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
                turned = LEVER * turn_between(quaternion(turn), toward[3:])
                for local in planner.grasp_sites(cloud @ lean, heading, TABLE_Z if abs(pitch) < .05 else None):
                    site = lean @ local
                    found.append(((abs(askew), abs(pitch)), (float(np.linalg.norm(site - toward[:3]) + turned), site, turn, lean, heading, pitch)))
    return [option for _, option in sorted(found, key=lambda row: (row[0], row[1][0]))]


def grasps_near(arm, scene, target, toward, seed):
    """``nearest_grasps``, or the ones that the arm is told to choose from instead."""
    return arm.other_grasps(arm, scene, target, toward)[1] if arm.other_grasps else nearest_grasps(arm, scene, target, toward, seed)


def recorded_grasps(arm, scene, target, toward, finer=True):
    """As ``nearest_grasps``, but in the order in which ``arm_planner.plan_grasp`` tries them, so that recordings and corrections grip alike.

    Narrow before wide, upright or leaning with the piece before other leans, the middle of the piece before its ends.
    Recordings choose at random between the sides of a piece; here the one that needs the least turn from ``toward`` is first.
    For lessons the ``finer_grasps`` follow unless told not to.
    """
    cloud, centre, piece = scene.clouds[target], scene.centre(target), rotation(scene.poses[target][3:])
    start = arm.ik([*centre[:2], max(centre[2], TABLE_Z + .015)], 0., arm.home)
    seed = np.r_[start, 0.] if start is not None else facing(arm, centre, arm.home) if arm.lessons and arm.faces else np.r_[arm.home[:5], 0.]
    bend, up = arm.bend(seed), int(np.abs(piece[2]).argmax())
    up = piece[:, up] * np.sign(piece[2, up])
    aligned = math.atan2(bend @ np.cross([0., 0., 1.], up), up[2])
    fits = abs(up @ bend) < math.sin(math.radians(10)) and abs(aligned) < math.radians(60)
    found, limits = [], arm.shover or arm
    pitches, twists = limits.pitches or planner.PITCHES, limits.twists or TWISTS
    for rank, pitch in enumerate((aligned, *pitches) if fits else pitches):
        lean = arm.lean(seed, pitch)
        axes = lean.T @ piece
        level = axes[:2, np.linalg.norm(axes[:2], axis=0) > .5]
        for twisted, heading in ((order, math.atan2(y, x) + half + twist) for order, twist in enumerate(twists) for x, y in level.T for half in (0., math.pi)):
            wide = np.ptp(cloud @ lean[:, :2] @ [math.cos(heading), math.sin(heading)]) > planner.EASY_GRASP_WIDTH
            turn = lean @ rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
            turned = turn_between(quaternion(turn), toward[3:])
            for number, local in enumerate(planner.grasp_sites(cloud @ lean, heading, TABLE_Z if abs(pitch) < .05 else None, limits.slope, limits.width)):
                site = lean @ local
                found.append(((wide, twisted, rank, turned, number), (float(np.linalg.norm(site - toward[:3]) + LEVER * turned), site, turn, lean, heading, pitch)))
    found = [option for _, option in sorted(found, key=lambda row: row[0])]
    return seed, numbered(found + (finer_grasps(arm, scene, target, toward, seed) if finer else [])) if arm.lessons else found


def low_beside(hand, points, low=LOW):
    """Whether a hand at ``hand`` is already down beside the piece with these ``points``. Then it goes straight on.

    Any other hand comes down as in recordings (``recorded_way``). The border depends on nothing but the hand and the piece,
    so that like states always get the same way, for whatever command.
    """
    points = np.asarray(points)
    middle = (points.min(0) + points.max(0)) / 2
    return bool(hand[2] - points[:, 2].max() < low and np.linalg.norm(np.subtract(hand[:2], middle[:2])) < BESIDE)


def time_left(whole, change, speed):
    """Seconds that remain of a minimum-jerk motion of ``whole`` seconds with ``change`` still to go at this ``speed``."""
    far = np.linalg.norm(change)
    if far < 1e-9:
        return 0.
    u = np.linspace(0., .999, 1000)
    pace = 30 * u ** 2 * (1 - u) ** 2 / (1 - u ** 3 * (10 - 15 * u + 6 * u * u))  # Speed over what is left; it only grows.
    return float(whole * (1 - np.interp(max(0., speed @ change / far) * whole / far, pace, u)))


def recorded_way(arm, obstacles, grasp, joints, speed, limits, stands=False, near=NEAR, ramps=QUICK, room=None):
    """The way of recordings from ``joints``: to rest above the piece, already turned, then straight down.

    Returns ``(way, ticks of the first part, height of the stop)`` or None. ``grasp`` needs ``site`` and ``up`` in metres,
    ``at`` (arm joints there), ``opened`` (jaw angle), ``heading`` and ``pitch``; the beginning of a stroke will do as well.
    A hand below the usual height of that stop rises no more than it must; one that is already above the grasp and turned
    only goes down. One that ``stands`` within ``near`` of the grasp, but not above it, gets going at once on the same way.
    With ``room`` (a ``planner.Room``) the hand keeps that from the pieces.
    """
    joints, up, end = np.asarray(joints, float), np.asarray(grasp['up'], float), np.r_[grasp['at'], grasp['opened']]
    here = arm.site(joints)
    height = float((here[:3] - grasp['site']) @ up)
    aside = np.linalg.norm(here[:3] - grasp['site'] - height * up)
    turned = turn_between(here[3:], arm.site(end)[3:])
    pace = lambda usual, q, least: max(least, min(usual[0] * math.sqrt(min(1., max(np.abs(q - joints)[:5].max() / usual[1], np.linalg.norm(arm.site(q)[:3] - here[:3]) / usual[2]))),
                                                time_left(usual[0], (q - joints)[:5], np.asarray(speed, float)[:5])))
    def free(way, touch):
        for q in way[::max(1, min(25, len(way) // 12))]:
            soft = bool(touch or np.linalg.norm(arm.site(q)[:3] - here[:3]) < SOFT)
            if ((arm.shover or arm) if soft else arm).hits(q, obstacles.others, touch=soft) or arm.hits(q, obstacles.own, touch=True):
                return False
        return arm.camera_clear(way[::50], obstacles.others) and arm.passes_itself(way[::25])
    if aside < OVER[0] and turned < OVER[1] and 0 < height <= STOPS[0] + OVER[0]:
        way = np.clip(smooth_way([joints, end], speed, [pace(DESCENT, end, LEAST_S)]), limits[:, 0], limits[:, 1])
        return (way, 0, height) if free(way, True) else None
    stops = STOPS if height >= STOPS[0] else sorted({max(height, STOPS[-1]), *(stop for stop in STOPS if stop > height)})
    for stop in stops:
        above = arm.ik(grasp['site'] + up * stop, grasp['heading'], end, grasp['pitch'])
        if above is None:
            continue
        above = np.r_[above, grasp['opened']]
        seconds = pace(APPROACH, above, LEAST_S)
        if stands and np.linalg.norm(here[:3] - grasp['site']) < near:  # At the greatest speed that this way has anyhow.
            peak = [1.875 * max(way, 1e-6) / seconds for way in (np.abs(above - joints)[:5].max(), np.linalg.norm(arm.site(above)[:3] - here[:3]))]
            first = quick_way(arm, [joints, above], speed, [seconds], peak=peak, ramps=ramps)
        else:
            first = smooth_way([joints, above], speed, [seconds])
        first = np.clip(first, limits[:, 0], limits[:, 1])
        last = np.clip(smooth_way([above, end], np.zeros(6), [DESCENT[0] * math.sqrt(min(1., stop / DESCENT[2]))]), limits[:, 0], limits[:, 1])
        if free(first, False) and free(last, True) and arm.reaches([above, end]) and (room is None or room.kept(arm, [joints, *np.vstack([first, last])[::25], end])):
            return np.vstack([first, last]), len(first), stop
        if height >= STOPS[0]:
            return None  # As in recordings: the highest stop within reach, or another grasp.
    return None


def way_in(arm, obstacles, grasp, joints, speed, limits):
    """As ``recorded_way``, for a hand at any angle: straight in along its fingers from as far out as there is room, and there from above if the direct way is blocked.

    Recordings turn on their way to one place above the piece and swing down from it, which a hand that leans far over mostly cannot do between other pieces.
    """
    joints, end = np.asarray(joints, float), np.r_[grasp['at'], grasp['opened']]
    here, up = arm.site(joints)[:3], rotation(arm.site(end)[3:])[:, 2]
    loose = arm.shover or arm

    def free(way, middle):
        """``middle``: where the hand is near enough to the grasp, or its start, to brush loose pieces."""
        for q in way[::max(1, min(25, len(way) // 12))]:
            at = arm.site(q)[:3]
            soft = bool(np.linalg.norm(at - middle) < SOFT or np.linalg.norm(at - here) < SOFT)
            if (loose if soft else arm).hits(q, obstacles.others, touch=soft) or arm.hits(q, obstacles.own, touch=True):
                return False
        return arm.camera_clear(way[::50], obstacles.others) and arm.passes_itself(way[::25])
    inward = [end]
    for back in np.arange(IN_STEP, STOPS[0] + 1e-9, IN_STEP):  # From the piece outward: most fail near it.
        q = move_hand(arm, inward[-1], up * IN_STEP)
        if q is None or loose.hits(q := np.r_[q[:5], end[5]], obstacles.others, touch=True) or arm.hits(q, obstacles.own, touch=True):
            break
        inward.append(q)
    for stop in INWARD:
        steps = round(stop / IN_STEP)
        if steps >= len(inward):
            continue
        points = inward[steps::-1]
        above, seconds = points[0], DESCENT[0] * math.sqrt(min(1., stop / DESCENT[2]))
        last = np.clip(smooth_way(points, np.zeros(6), [seconds / steps] * steps), limits[:, 0], limits[:, 1])
        if not arm.reaches([above, end]) or not arm.camera_clear(last[::50], obstacles.others) or not arm.passes_itself(last[::25]):
            continue
        for over in OVERHEAD:
            over = move_hand(arm, above, (0., 0., over)) if over else ()
            if over is None:
                break
            legs = [joints, *([np.r_[over[:5], end[5]]] if len(over) else []), above]
            first = np.clip(smooth_way(legs, speed, [max(LEAST_S, leg_seconds(np.abs(b - a)[:5].max(), np.linalg.norm(arm.site(b)[:3] - arm.site(a)[:3]), last=False)) for a, b in zip(legs, legs[1:])]), limits[:, 0], limits[:, 1])
            if free(first, arm.site(above)[:3]):
                return np.vstack([first, last]), len(first), stop
    return None


def failed_before(pose, skip, avoid):
    """Whether a grasp is like one of ``skip`` or ``avoid``. The more of ``skip`` there are, the more different the next one has to be."""
    like = lambda old, much: np.linalg.norm(pose[:3] - old[:3]) < APART[0] * much and turn_between(pose[3:], np.asarray(old)[3:]) < APART[1] * much
    return any(like(old, len(skip)) for old in skip) or any(like(old, 1) for old in avoid)


class Obstacles:
    """The pile as the hand sees it on its way: other pieces and walls, and the piece itself."""

    def __init__(self, scene, target):
        others, centre = scene.others(target), scene.centre(target)
        self.others, self.own = cKDTree(others), cKDTree(scene.clouds[target])
        near = others[np.linalg.norm(others[:, :2] - centre[:2], axis=1) < .2]
        self.beside = cKDTree(np.vstack([near, planner.table_points(centre)]))
        self.asked = {}

    def may_hold(self, arm, option):
        """``(free, first)``: False only if ``fit`` would refuse this grasp because a finger has no room, and the number of the jaw angle from which on ``contact`` has to ask. Asked for its neighbours in the list at the same time."""
        options = getattr(option, 'options', None)
        if options is None:  # Not from a list of ``nearest_grasps`` or ``recorded_grasps``.
            return True, 0
        if (id(arm), id(options)) not in self.asked:
            self.asked[id(arm), id(options)] = Roomy(arm, options, np.asarray(self.own.data), np.asarray(self.beside.data))  # Which holds both, so that no other gets their ids.
        return self.asked[id(arm), id(options)](option.number)


def clear_of_table(arm, site, turn, opened, meets):
    """How far a hand at ``site`` must be raised so that its fingers clear the table, while the jaws close from ``opened`` to ``meets``."""
    return [max(0., TABLE_Z + planner.SWEEP_CLEARANCE + arm.finger_drop(turn, float(j)) - site[2]) for j in np.linspace(opened, meets, 6)]


def fit(arm, obstacles, option, joints, as_recorded=False):
    """Turn one of ``nearest_grasps`` into joints and jaw angles, or None if the fingers or the arm do not fit."""
    free, first = obstacles.may_hold(arm, option)
    if not free:
        return None
    _, site, turn, lean, heading, pitch = option
    meets = arm.contact(site, turn, obstacles.own, first)
    if meets is None:
        return None
    jaws = [*(planner.OPENINGS + meets), arm.opened]
    if not as_recorded:
        jaws.insert(0, float(joints[5]))  # As open as now, if that will do.
    fingers = arm.shover or arm
    opened = next((float(jaw) for jaw in jaws if meets + planner.OPENINGS[1] - 1e-9 <= jaw <= arm.opened + .1 and not any(
        fingers.hand_hits(site - lean[:, 2] * fingers.touch, turn, float(j), obstacles.beside) for j in np.linspace(jaw, meets, 4))), None)
    if opened is None:
        return None
    raises = clear_of_table(arm, site, turn, opened, meets)
    low, site = site + [0, 0, raises[-1]], site + [0, 0, max(raises)]
    at = arm.ik(site, heading, joints, pitch)
    grip = None if at is None else arm.ik(low, heading, np.r_[at, 0.], pitch)
    lift = None if grip is None else next((q for d in LIFTS if (q := arm.ik(site + [0, 0, d], heading, np.r_[at, 0.], pitch)) is not None), None)
    if lift is None or not arm.camera_clear([np.r_[q, opened] for q in (at, grip)], obstacles.others):
        return None
    return dict(site=site, up=lean[:, 2], heading=heading, pitch=pitch, at=at, grip=grip, lift=lift, meets=meets, opened=opened)


def gentle(make, start, lessons=True):
    """``make(longer)``, a short way ``longer`` times as long as usual: by just as much as its targets need to stay within ``GENTLE`` usual changes of ``start``, up to ``MOST_LONGER``. As long as usual where it is not for ``lessons``."""
    if not lessons:
        return make(1.)
    shown = (np.arange(1, 51) / FPS / DT).round().astype(int) - 1
    for longer in np.arange(1., MOST_LONGER + .01, .1):
        way = make(longer)
        if spreads(way[np.minimum(shown, len(way) - 1)], start) <= GENTLE:
            break
    return way


def quick_way(arm, points, speed, seconds, least=0., peak=PEAK, ramps=QUICK, longer=1.):
    """``smooth_way``'s path through ``points``, travelled so that a hand that stands gets going at once: it speeds up within
    ``ramps[0]`` s, goes on at the greatest speed that recordings have on their way down (or turn at), and brakes over ``ramps[1]`` s.

    A policy carries out the first half second of a plan and then sees where it is. With a soft start it is where it was, and
    puts off the grasp again. ``seconds`` only share out the path between the points; the whole takes ``least`` at least.
    """
    path = np.vstack([points[0], smooth_way(points, np.zeros(len(points[0])), seconds)])
    marks = np.unique(np.r_[np.arange(0, len(path), 5), len(path) - 1])
    sites = np.array([arm.site(q)[:3] for q in path[marks]])
    cost = np.maximum(np.abs(np.diff(path[marks], axis=0))[:, :5].max(1) / peak[0], np.linalg.norm(np.diff(sites, axis=0), axis=1) / peak[1])
    gone = np.interp(np.arange(len(path)), marks, np.r_[0., np.cumsum(cost)])  # Seconds at full speed.
    ramps_s = sum(ramps) / 2
    top = min(1., math.sqrt(gone[-1] / ramps_s)) if gone[-1] > 0 else 1.
    up, brake = ramps[0] * top, ramps[1] * top
    whole = max(gone[-1] / top + (up + brake) / 2, 1e-6)
    count = max(1, round(longer * max(whole, least, LEAST_S) / DT))
    t = np.arange(0, count + 1) / count * whole
    ease = lambda u: np.clip(u, 0., 1.) ** 2 * (3 - 2 * np.clip(u, 0., 1.))
    pace = top * np.minimum(ease(t / up) if top else 1., ease((whole - t) / brake))
    done = np.r_[0., np.cumsum((pace[1:] + pace[:-1]) / 2)]
    done *= gone[-1] / max(done[-1], 1e-12)
    keep = np.r_[True, np.diff(gone) > 0]
    way = np.stack([np.interp(done, gone[keep], joint[keep]) for joint in path.T], 1)
    way[-1] = points[-1]
    now, fade = np.arange(0, count + 1) * DT, min(ramps[1], count * DT)  # The speed the hand had dies away without moving where the way ends.
    way += np.asarray(speed, float) * (now * np.clip(1 - now / fade, 0., 1.) ** 3)[:, None]
    return way[1:]


def leg_seconds(turn, move, last=True):
    """How long a leg of ``turn`` radians and ``move`` metres takes at the greatest speed of recordings: that of their way down for the last leg, else that of their way from home."""
    return max(LEAST_S, APPROACH[0] * max(turn / APPROACH[1], move / APPROACH[2]), DESCENT[0] * min(1., move / DESCENT[2]) if last else 0.)


def begins_blocked(arm, obstacles, joints, speed, limits):
    """Whether every way of ``way_to`` from ``joints`` is surely blocked at its first point, whatever the grasp. False says nothing.

    That point is one tick away. Apart from the speed the hand had, a way moves a joint by less than 1e-4 radians in it, and so no part of the arm by more than ``BEGINS`` metres."""
    if np.abs(speed).max() > 2.:
        return False
    q, fingers = np.clip(np.asarray(joints, float) + np.asarray(speed, float) * DT, limits[:, 0], limits[:, 1]), arm.shover or arm
    return bool(fingers.hits(q, obstacles.others, touch=True) and fingers.surely_hits(q, obstacles.others, True, BEGINS) or arm.hits(q, obstacles.own, touch=True) and arm.surely_hits(q, obstacles.own, True, BEGINS))


def way_to(arm, obstacles, grasp, joints, speed, limits, quick=False, heights=HEIGHTS):
    """The smoothest free way from ``joints`` at ``speed`` to the grasp: straight, or else bending down to it from ever higher. None if all are blocked. ``quick`` for a hand that stands."""
    end, start = np.r_[grasp['at'], grasp['opened']], arm.site(joints)[:3]
    if arm.jams(end):  # ``passes_itself`` would refuse every way that ends there.
        return None
    for height in heights:
        points = [joints, end]
        if height:
            above = arm.ik(grasp['site'] + grasp['up'] * height, grasp['heading'], end, grasp['pitch'])
            if above is None:
                continue
            points.insert(1, np.r_[above, grasp['opened']])
        sites = [arm.site(q)[:3] for q in points]
        turns, moves = [np.abs(b - a)[:5].max() for a, b in zip(points, points[1:])], [np.linalg.norm(b - a) for a, b in zip(sites, sites[1:])]
        seconds = [leg_seconds(turn, move, last=i == len(turns) - 1) for i, (turn, move) in enumerate(zip(turns, moves))]
        way = gentle(lambda longer: quick_way(arm, points, speed, seconds, OPEN_S * abs(end[5] - joints[5]), longer=longer) if quick else smooth_way(points, speed, longer * np.asarray(seconds)), joints, arm.lessons)
        way = np.clip(way, limits[:, 0], limits[:, 1])
        shown = way[::max(1, min(25, len(way) // 12))]
        if not any(blocked(arm, obstacles, q, start, sites[-1]) for q in shown) and arm.camera_clear(shown, obstacles.others) and arm.passes_itself([joints, *shown, end]):
            return way, height
    return None


def small_way(arm, obstacles, grasp, joints, speed, limits, rise, quick=False):
    """As ``way_to``, across with at most light touches, ``rise`` metres above the higher end. None if that is blocked.

    The rise is part of the way across. The jaws open within the first moments. What is touched at the start is left
    out of account for the first third: the hand has to get away from it somehow, and carrying it out decides.
    """
    end, here = np.r_[grasp['at'], grasp['opened']], arm.site(joints)[:3]
    points = [joints, end]
    if rise:
        top = max(here[2], grasp['site'][2]) + rise
        first = move_hand(arm, joints, (0., 0., top - here[2]))
        last = arm.ik([*grasp['site'][:2], top], grasp['heading'], end, grasp['pitch'])
        if first is None or last is None:
            return None
        points[1:1] = [np.r_[.8 * first + .2 * last, end[5]], np.r_[.15 * first + .85 * last, end[5]]]
    sites = [arm.site(q) for q in points]
    lengths = np.array([np.linalg.norm(b[:3] - a[:3]) + LEVER * turn_between(a[3:], b[3:]) for a, b in zip(sites, sites[1:])])
    turns = [np.abs(b - a)[:5].max() for a, b in zip(points, points[1:])]
    share = np.maximum(np.maximum(turns, .02) / sum(turns) if sum(turns) > .02 else np.ones(len(turns)), .15)
    opening = OPEN_S * abs(end[5] - joints[5])
    seconds = max(0. if quick else opening, leg_seconds(sum(turns), sum(np.linalg.norm(b[:3] - a[:3]) for a, b in zip(sites, sites[1:]))))
    legs = seconds * share / share.sum()
    way = gentle(lambda longer: quick_way(arm, points, speed, legs, opening, longer=longer) if quick else smooth_way(points, speed, longer * legs), joints, arm.lessons)
    u = np.minimum(1., np.arange(1, len(way) + 1) * DT / min(.3, len(way) * DT / 2))
    way[:, 5] = joints[5] + (end[5] - joints[5]) * u ** 3 * (10 - 15 * u + 6 * u * u)
    way = np.clip(way, limits[:, 0], limits[:, 1])
    shown = way[len(way) // 3::max(1, len(way) // 15)]
    if any(arm.hits(q, tree, touch=True) for q in shown for tree in (obstacles.others, obstacles.own)) or not arm.camera_clear(shown, obstacles.others) or not arm.passes_itself([joints, *way[::25], end]):
        return None
    return way, float(lengths.sum())


def blocked(arm, obstacles, q, start, end):
    here = arm.site(q)[:3]
    soft = bool(min(np.linalg.norm(here - start), np.linalg.norm(here - end)) < SOFT)
    return ((arm.shover or arm) if soft else arm).hits(q, obstacles.others, touch=soft) or arm.hits(q, obstacles.own, touch=True)


def move_hand(arm, joints, shift):
    """Arm joints with the hand moved by ``shift`` metres, keeping its attitude as well as five joints allow, or None."""
    joints = np.asarray(joints, float)
    goal, q = arm.site(joints)[:3] + np.asarray(shift, float), joints.copy()
    for _ in range(60):
        here = arm.site(q)[:3]
        if np.linalg.norm(goal - here) < 5e-4:
            return q[:5] if np.abs(q[:5] - joints[:5]).max() < 1. else None
        slope = np.empty((3, 4))
        for joint in range(4):
            moved = q.copy()
            moved[joint] += 1e-4
            slope[:, joint] = (arm.site(moved)[:3] - here) / 1e-4
        q[:4] += np.clip(np.linalg.pinv(slope, rcond=1e-2) @ (goal - here), -.1, .1)
    return None


def straight_rise(arm, joints, height, step=.0025, lever=.03):
    """Arm joints, one row every ``step`` metres, that raise the hand straight up by ``height`` and keep how it is turned. None if the arm does not get there.

    Joints that go straight to the end of a lift lean the hand over on the way, and what lies loose on a piece then stays on it.
    """
    q, rows = np.array(joints, float), []
    start = arm.site(q)
    turn = rotation(start[3:])

    def missing(q, goal):
        site = arm.site(q)
        off = turn @ rotation(site[3:]).T
        return np.r_[goal - site[:3], .5 * lever * np.array([off[2, 1] - off[1, 2], off[0, 2] - off[2, 0], off[1, 0] - off[0, 1]])]
    for up in np.linspace(0., height, max(2, math.ceil(height / step) + 1))[1:]:
        goal = start[:3] + [0., 0., up]
        for _ in range(40):
            left = missing(q, goal)
            if np.linalg.norm(left[:3]) < 3e-4:
                break
            slope = np.stack([(left - missing(q + 1e-4 * np.eye(len(q))[joint], goal)) / 1e-4 for joint in range(5)], 1)
            q[:5] += np.clip(np.linalg.solve(slope.T @ slope + 1e-5 * np.eye(5), slope.T @ left), -.1, .1)
        else:
            return None
        if np.abs(q[:5] - np.asarray(joints, float)[:5]).max() > 1. or turn_between(start[3:], arm.site(q)[3:]) > RISE_TURN:
            return None
        rows.append(q[:5].copy())
    return rows


class Continuation:
    """One way to go on, carried out in ``trial``, an episode that stands where the other hand was."""

    near, ramps = NEAR, QUICK
    straight_from, heights = LOW, HEIGHTS  # From how high above the piece it goes straight, and where that way may bend.

    def __init__(self, trial, toward, pressed=False):
        """``pressed``: both jaws press on the piece. The trial cannot tell, as a kept state does not include the last contact forces."""
        self.trial, self.toward = trial, np.asarray(toward, float)
        self.demo, self.recorder, self.arm = trial.demo, trial.demo.recorder, trial.demo.arm
        self.from_tick, self.seen = len(self.recorder.requested), len(self.recorder.observations)
        frame = max(1, round(1 / 30 / DT))
        told = np.asarray(self.recorder.requested[-frame - 1:], float)
        self.speed = (told[-1] - told[0]) / ((len(told) - 1) * DT) if len(told) > 1 else np.zeros(6)
        self.touches = arm_touches(self.recorder.world)
        self.stuck = is_stuck(self.recorder, self.arm)
        now, before = (self.arm.site(q)[:3] for q in (self.recorder.q[-1], self.recorder.q[-min(len(self.recorder.q), round(.05 / DT))]))
        self.stands, self.ahead = bool(np.linalg.norm(now - before) / .05 < IN_PLACE[3]), np.zeros(6)
        self.pressed, self.told = pressed, np.array(self.recorder.request, float)  # The last order of whoever moved the hand until now.

    def let_up(self, meanwhile=False):
        """Stop pushing: bring the order back to where the hand really is, and plan from there. ``meanwhile``: not before the way begins, but during its first moments."""
        if self.stuck:
            recorder, here = self.recorder, np.asarray(demo_joints(self.demo), float)[:5]
            if meanwhile and self.stands and not self.held():
                self.ahead = np.r_[recorder.request[:5] - here, 0.]
            else:
                recorder.move([np.r_[here, recorder.request[5]]], LET_UP_S)
                here = np.asarray(demo_joints(self.demo), float)[:5]
            recorder.request = np.r_[here, recorder.request[5]]
            self.speed, self.stuck = np.zeros(6), False

    def held(self):
        """Whether the piece is held or was lifted, so that the jaws must open first."""
        return self.pressed or self.demo.pose[2] - self.demo.start[2] > .002

    def surrounds(self, slack=0.):
        """Whether the jaws would meet the piece if they closed right here. ``slack``: radians that they may be past that already."""
        demo, joints = self.demo, np.asarray(demo_joints(self.demo), float)
        site = self.arm.site(joints)
        meets = self.arm.contact(site[:3], rotation(site[3:]), cKDTree(demo.points()))
        return meets is not None and joints[5] >= meets - slack

    def closes(self):
        """Whether the jaws of a standing hand are closing on the piece. To break that off and start again for a slightly better place leads nowhere.

        Around a thin plate they are shut before ``surrounds`` can tell.
        """
        shut_order = self.recorder.request[5] < CLOSED + .02
        return self.stands and ((shut_order or self.speed[5] < -CLOSING) and self.surrounds(MEETS_STEP) or bool(shut_order) and self.at_grasp())

    def at_grasp(self):
        """Whether the hand is where a grasp of the piece would have it, whatever its jaws do. Near the table that is higher than the piece alone would ask for."""
        arm, demo = self.arm, self.demo
        joints = np.asarray(demo_joints(demo), float)
        hand, scene = arm.site(joints), planner.Scene(demo.scene.parts, np.asarray(demo.world.poses(), float), demo.scene.walls)
        for _, site, turn, *_ in nearest_grasps(arm, scene, demo.target, hand, joints)[:20]:
            if np.linalg.norm(site[:2] - hand[:2]) < IN_PLACE[0] and turn_between(quaternion(turn), hand[3:]) < IN_PLACE[2]:
                over = hand[2] - site[2]
                if abs(over) < IN_PLACE[1] or 0 < over < max(clear_of_table(arm, site, turn, joints[5], CLOSED)) + IN_PLACE[1]:
                    return True
        return False

    def fit(self, obstacles, option, joints, as_recorded=False):
        """``fit``, which other commands narrow to grasps they can go on from."""
        return fit(self.arm, obstacles, option, joints, as_recorded)

    def finish(self):
        """What follows once a way is chosen, and the recorder's verdict. It is known as soon as anything but the jaws carries the piece while they hold it."""
        recorder, tick = self.recorder, self.recorder.tick

        def watched():
            tick()
            if recorder.phase == 'hold' and recorder.supported:
                raise demo_recorder.Failed('not held')
        recorder.tick = watched
        return self.demo.grasp()

    def in_place(self):
        """Whether the hand rests at a grasp with the piece between its open jaws, so that all that is missing is to close them.

        One jaw may touch the piece already: while they close one is always first, and opening again there would never end.
        """
        arm, demo = self.arm, self.demo
        joints = np.asarray(demo_joints(demo), float)
        hand, before = arm.site(joints), arm.site(self.recorder.q[-min(len(self.recorder.q), round(.05 / DT))])
        if self.stuck or np.linalg.norm(hand[:3] - before[:3]) / .05 > IN_PLACE[3] or not self.surrounds(MEETS_STEP if demo.target in self.touches else 0.):
            return False
        return self.at_grasp()

    def nowhere_to_go(self, plan):
        """Whether a standing hand is already where ``plan`` leads, or was told to be there and gets no nearer, open enough. Then it closes at once.

        The shortest way still takes half a second with its settling. Whoever asks again after half a second would never see the jaws close.
        """
        if not self.stands or self.held() or 'first_part' in plan and plan['first_part']:
            return False
        hand, told, end = (self.arm.site(q) for q in (np.asarray(demo_joints(self.demo), float), self.told, np.r_[plan['at'], plan['opened']]))
        left, turn = np.linalg.norm(end[:3] - hand[:3]), turn_between(hand[3:], end[3:])
        there = left < THERE[0] and turn < THERE[1]
        held_off = left < HELD_OFF[0] and turn < HELD_OFF[1] and (told[:3] - hand[:3]) @ (end[:3] - hand[:3]) > left * (left - THERE[0])  # The order goes that far already.
        return bool(plan['opened'] - demo_joints(self.demo)[5] < THERE[2] and (there or held_off))

    def look(self):
        """Take the pieces as they lie now for the start of a new grasp."""
        demo, recorder = self.demo, self.recorder
        now = np.asarray(demo.world.poses(), float)
        demo.scene = planner.Scene(demo.scene.parts, now, demo.scene.walls)
        demo.start, recorder.start = now[demo.target].copy(), now

    def let_go(self, height):
        """Open the jaws and rise straight up by ``height`` metres."""
        recorder, arm = self.recorder, self.arm
        recorder.phase = 'back up'
        joints = np.asarray(demo_joints(self.demo), float)
        recorder.request = np.r_[joints[:5], recorder.request[5]]
        recorder.move([np.r_[joints[:5], min(joints[5] + LET_GO, arm.opened)]], .4)
        raised = move_hand(arm, joints, (0., 0., height))
        if raised is None:
            raise planner.NoPlan('cannot rise that far')
        recorder.move([np.r_[raised, recorder.request[5]]], .8 * math.sqrt(height / .05))
        recorder.hold(.2)
        self.speed = np.zeros(6)

    def back_up(self, height):
        """``let_up`` and ``let_go``. Every try from one moment begins with the very same motion, so with ``trial.freed`` it is stepped once for each height."""
        freed, recorder = getattr(self.trial, 'freed', None), self.recorder
        if freed is None or height not in freed:
            self.let_up()
            self.let_go(height)
            if freed is not None:
                freed[height] = recorder.world.save(), {name: _own(value) for name, value in vars(recorder).items() if name not in ('world', 'tick', '_measure')}
            return
        state, measured = freed[height]
        recorder.world.reset(state)
        recorder.world.configure_impulse_ledger()
        vars(recorder).update({name: _own(value) for name, value in measured.items()})
        self.speed, self.stuck = np.zeros(6), False
    def shorter_twin(self, plan, options, skip, make):
        """Of two grasps that differ by half a turn of the hand, the one that turns the wrist joint less from where it is. The jaws grip alike either way.

        ``plan`` is the grasp found, ``make(option)`` gives a plan like it or says in a word why there is none. The plan returned
        has ``twin``: the wrist's turn in degrees, that of the other one if it was asked for, and why the short side was not taken.
        """
        if not self.arm.lessons:
            return plan
        joints = self.recorder.request
        turns = lambda plan: math.degrees(plan['at'][4] - joints[4])
        mine, other, why = turns(plan), None, None
        if abs(mine) > TWIN_FROM:
            half = quaternion(rotation(plan['pose'][3:]) @ np.diag([-1., -1., 1.]))
            low, high = np.degrees(self.trial.limits[4])
            wrists = [angle for angle in (math.degrees(plan['at'][4]) - 180, math.degrees(plan['at'][4]) + 180) if low <= angle <= high]
            if not wrists:
                why = 'the wrist does not turn that far'
            elif min(abs(angle - math.degrees(joints[4])) for angle in wrists) > abs(mine) + 5:
                why = 'the other side is longer still'
            else:
                why = 'no place for the pads on that side'
                off = lambda option: (np.linalg.norm(option[1] - plan['pose'][:3]), turn_between(quaternion(option[2]), half))
                very = [option for option in options if (away := off(option))[0] <= TWIN_LIKE[0] and away[1] <= TWIN_LIKE[1]]
                nearly = [option for option in options if (away := off(option))[0] <= NEARLY_TWIN[0] and TWIN_LIKE[1] < away[1] <= NEARLY_TWIN[1]] if self.arm.near_twins else []
                for option in [*very[:TWINS_ASKED[0]], *nearly[:TWINS_ASKED[1]]]:
                    pose = np.r_[option[1], quaternion(option[2])]
                    if failed_before(pose, skip, self.arm.avoid):
                        why = 'it failed when carried out'
                        continue
                    found = make(option)
                    if isinstance(found, str):
                        why = found
                    elif abs(turns(found)) < abs(mine):
                        plan, other, mine, why = found, mine, turns(found), None
                        break
                    else:
                        why = 'the other side is longer still'
        plan['twin'] = dict(wrist_deg=round(mine, 1), other_deg=None if other is None else round(other, 1), short_side_blocked=why, near_90=80 <= abs(mine) <= 100)
        return plan

    def choose(self, skip=()):
        """The nearest grasp that fits and has a free way, leaving out those like ``skip``. Raises ``NoPlan``."""
        arm, demo, joints = self.arm, self.demo, self.recorder.request.copy()
        obstacles = Obstacles(demo.scene, demo.target)
        why, options = 'no room for the hand' if arm.other_grasps else 'no graspable sides', grasps_near(arm, demo.scene, demo.target, self.toward, joints)

        def make(option):
            grasp = self.fit(obstacles, option, joints)
            if grasp is None:
                return 'no room for the hand'
            found = way_to(arm, obstacles, grasp, joints, self.speed, self.trial.limits, self.stands, self.heights)
            if not found and arm.other_grasps and not arm.lessons and (found := way_in(arm, obstacles, grasp, joints, self.speed, self.trial.limits)):
                found = found[0], found[2]
            return dict(grasp, cost=option[0], pose=np.r_[option[1], quaternion(option[2])], way=found[0], bend=found[1]) if found else 'no free way to a grasp'
        for option in options:
            pose = np.r_[option[1], quaternion(option[2])]
            if failed_before(pose, skip, arm.avoid):
                continue
            plan = make(option)
            if not isinstance(plan, str):
                return self.shorter_twin(plan, options, skip, make)
            if plan.startswith('no free') and not why.startswith('no free') and begins_blocked(arm, obstacles, joints, self.speed, self.trial.limits):
                raise planner.NoPlan(plan)  # No other grasp has a way either.
            why = plan if why.startswith('no g') or plan.startswith('no free') else why
        raise planner.NoPlan(why)

    def choose_recorded(self, skip=()):
        """The first grasp in the order of recordings that fits and can be reached their way, leaving out those like ``skip``. Raises ``NoPlan``."""
        arm, demo, joints = self.arm, self.demo, self.recorder.request.copy()
        obstacles, why = Obstacles(demo.scene, demo.target), 'no room for the hand' if arm.other_grasps else 'no graspable sides'  # The others are listed only where there may be room.
        seed, options = (arm.other_grasps or recorded_grasps)(arm, demo.scene, demo.target, self.toward)
        fitting = 0

        def make(option):
            grasp = self.fit(obstacles, option, seed, as_recorded=True)
            if grasp is None:
                return 'no room for the hand'
            found = recorded_way(arm, obstacles, grasp, joints, self.speed, self.trial.limits, self.stands, self.near, self.ramps)
            if not found and arm.other_grasps and not arm.lessons:
                found = way_in(arm, obstacles, grasp, joints, self.speed, self.trial.limits)
            return dict(grasp, cost=option[0], pose=np.r_[option[1], quaternion(option[2])], way=found[0], first_part=found[1], bend=found[2]) if found else 'no free way to a grasp'
        for option in options:
            pose = np.r_[option[1], quaternion(option[2])]
            if failed_before(pose, skip, arm.avoid):
                continue
            plan = make(option)
            if not isinstance(plan, str):
                return self.shorter_twin(plan, options, skip, make)
            if plan == 'no free way to a grasp':
                why, fitting = plan, fitting + 1
                if fitting == 40:  # As many as recordings try.
                    break
            elif why.startswith('no g'):
                why = plan
        raise planner.NoPlan(why)

    def loosen(self):
        """Open a little where the hand is and let a held piece settle, so that what follows is planned for where it then lies."""
        recorder = self.recorder
        if self.held():
            recorder.phase = 'open'
            recorder.move([np.r_[recorder.request[:5], min(recorder.request[5] + LOOSEN, self.arm.opened)]], .3)
            recorder.hold(.2)
            self.speed = np.zeros(6)

    def small_moves(self):
        """Ways to nearby grasps, shortest first: for each grasp every rise that is free, as each may fail in its own way."""
        arm, demo, joints = self.arm, self.demo, self.recorder.request.copy()
        obstacles, found, looked = Obstacles(demo.scene, demo.target), [], 0
        for option in grasps_near(arm, demo.scene, demo.target, arm.site(joints), joints):
            grasp = self.fit(obstacles, option, joints)
            if grasp is None:
                continue
            ways = [(rise, *way) for rise in RISES if (way := small_way(arm, obstacles, grasp, joints, self.speed, self.trial.limits, rise, self.stands)) is not None]
            found += [dict(grasp, cost=option[0], pose=np.r_[option[1], quaternion(option[2])], way=way, bend=rise, length=length) for rise, way, length in ways]
            looked += 1
            if looked == NEARBY:
                break
        if not arm.lessons:
            return sorted(found, key=lambda plan: plan['length'])
        wrist = lambda plan: math.degrees(plan['at'][4] - joints[4])

        def shorter(plan):
            """Whether another of these plans is the same grasp from the side that turns the wrist less."""
            half = quaternion(rotation(plan['pose'][3:]) @ np.diag([-1., -1., 1.]))
            return abs(wrist(plan)) > TWIN_FROM and any(abs(wrist(other)) < abs(wrist(plan)) and np.linalg.norm(other['pose'][:3] - plan['pose'][:3]) < TWIN_LIKE[0] and turn_between(other['pose'][3:], half) < TWIN_LIKE[1] for other in found)
        for plan in found:
            plan['twin'] = dict(wrist_deg=round(wrist(plan), 1), other_deg=None, short_side_blocked='not among the nearest that fit' if abs(wrist(plan)) > TWIN_FROM else None, near_90=80 <= abs(wrist(plan)) <= 100)
        return sorted((plan for plan in found if not shorter(plan)), key=lambda plan: plan['length'])

    def pick(self):
        """In place of ``Demonstration.pick``: the smooth way, then closing and lifting as in recordings."""
        demo, plan, recorder = self.demo, self.demo.plan, self.recorder
        recorder.phase, before = 'approach', np.array(demo.pose[:3])
        for tick, order in enumerate(plan['way']):
            if tick == plan.get('first_part'):
                recorder.phase = 'descend'
            left = max(0., 1 - (tick + 1) * DT / LET_UP_QUICK_S)
            recorder.request = order + self.ahead * left * left * (3 - 2 * left)
            recorder.tick()
        if 'first_part' in plan or not self.stands:
            recorder.settle_at(plan['at'])
        else:
            recorder.hold(QUICK_SETTLE_S[0])
            recorder.settle_at(plan['at'], QUICK_SETTLE_S[1], rounds=1)
        self.pushed = float(np.linalg.norm(demo.pose[:3] - before))
        lead = recorder.request[:5] - plan['at']
        near = min(plan['opened'], plan['meets'] + .05)
        demo.phase('close').move([np.r_[plan['at'] + lead, near], np.r_[plan['grip'] + lead, plan['meets']], np.r_[plan['grip'] + lead, CLOSED]], 1.)
        recorder.hold(.3)
        height = self.arm.site(np.r_[plan['lift'], CLOSED])[2] - self.arm.site(np.r_[plan['grip'], CLOSED])[2]
        rows = None if self.arm.lessons else straight_rise(self.arm, recorder.request, height)
        self.lift(rows[-1] if rows else plan['lift'], rows=rows)

    def lift(self, joints, speed=None, rows=()):
        """Raise the piece; with ``speed`` as the rest of a lift that has begun, with ``rows`` through these joints."""
        demo, end = self.demo, np.r_[joints, CLOSED]
        demo.phase('lift')
        if rows:
            if self.recorder.move([np.r_[row, CLOSED] for row in rows], LIFT_S, stop=self.laden):
                self.free_it()
        elif speed is None:
            self.recorder.move([end], LIFT_S)
        elif np.abs(end - self.recorder.request).max() > .01:
            self.go_on(end, np.r_[speed[:5], 0.], LIFT_S)
        self.recorder.hold(.3)
        if not self.arm.lessons:
            self.rise_free()
        if demo.pose[2] - demo.start[2] < .01:
            raise demo_recorder.Failed('piece was not picked up')

    def laden(self):
        """Whether the lift is to stop here for ``free_it``, as others ride on the piece. Only a place minds them."""
        return False

    def free_it(self):
        """Tip off what rides on the piece and go to where the lift would have ended."""

    def rise_free(self):
        """Go on straight up until the jaws alone carry the piece. Of a long one that is held at one end the other end still lies on the pile when the hand is as high as a small piece needs."""
        recorder = self.recorder
        for _ in range(FREE_STEPS):
            links, rests = recorder.carriers()
            if rests <= RESTS or not set(FINGERS) <= links:  # Free; or no longer held.
                return
            rows = straight_rise(self.arm, recorder.request, FREE_STEP)
            if not rows:
                return
            self.onward = np.r_[rows[-1], CLOSED]
            if recorder.move([np.r_[row, CLOSED] for row in rows], FREE_STEP_S, stop=self.laden):
                self.free_it()
            recorder.hold(.1)

    def carry_on(self):
        """In place of ``Demonstration.pick`` when the piece is already between the jaws."""
        recorder, demo = self.recorder, self.demo
        joints = recorder.request.copy()
        orders = np.asarray(recorder.requested[-round(HOLD_S / DT):], float)[:, 5] < CLOSED + .02
        shut_s = (len(orders) if orders.all() else int(np.argmin(orders[::-1]))) * DT
        demo.phase('close')
        if not shut_s:  # Once the order is to close all the way, nothing is left but to hold as long as recordings do, and lift.
            if self.speed[5] < -CLOSING:  # Jaws that are closing go on at their speed.
                self.go_on(np.r_[joints[:5], CLOSED], np.r_[np.zeros(5), self.speed[5]], CLOSE_S)
            else:
                recorder.move([np.r_[joints[:5], CLOSED]], .5 if self.pressed else CLOSE_S)
        recorder.hold(0. if self.pressed and not shut_s else HOLD_S - shut_s)
        done = max(0., float(demo.pose[2] - demo.start[2])) if self.pressed and shut_s else 0.  # Of the lift.
        rows = [] if self.arm.lessons or done > .001 else next((rows for d in LIFTS if (rows := straight_rise(self.arm, joints, d))), [])
        raised = rows[-1] if rows else next((q for d in LIFTS if (q := move_hand(self.arm, joints, (0., 0., max(0., d - done)))) is not None), None)
        if raised is None:
            raise demo_recorder.Failed('cannot rise any further')
        turn = rotation(self.arm.site(joints)[3:])
        demo.plan = dict(heading=math.atan2(turn[1, 0], turn[0, 0]), pitch=0.)
        self.lift(raised, self.speed if done > .001 else None, rows)

    def go_on(self, end, speed, whole):
        """Finish a motion of ``whole`` seconds that has reached this ``speed``, in the time that is left of it."""
        recorder = self.recorder
        change = end - recorder.request
        seconds = max(LEAST_S, time_left(whole, change, speed)) if speed @ change > 0 else whole
        for order in smooth_way([recorder.request, end], speed, [seconds]):
            recorder.request = order
            recorder.tick()

    def watch_joints(self):
        """End the try as soon as a joint has fallen so far behind its order that the check at the end, which asks for the largest lag, would refuse it."""
        recorder, tick = self.recorder, self.recorder.tick

        def watched():
            tick()
            if np.degrees(np.abs(np.subtract(recorder.applied[-1], recorder.q[-1]))[:5].max()) > demo_recorder.BEHIND_DEG:
                raise demo_recorder.Failed('a joint did not follow its order')
        recorder.tick = watched

    def watch_piece(self):
        """End the try as soon as the piece is out of the fingers of a hand that lifts. It does not come back, and the rest of the lift would take as long as all before."""
        recorder, tick, gone = self.recorder, self.recorder.tick, 0

        def watched():
            nonlocal gone
            tick()
            gone = gone + 1 if recorder.phase == 'lift' and not recorder.touching else 0
            if gone * DT > GONE_S:
                raise demo_recorder.Failed('piece was not picked up')
        recorder.tick = watched

    def run(self, kind, skip=(), plan=None, height=None):
        """Carry out one ``kind`` of continuation and judge it. Returns the report; the motion stays in the recorder.

        ``plan`` is one of ``small_moves``, ``height`` how far to back up."""
        demo, recorder, report = self.demo, self.recorder, dict(kind=kind)
        self.watch_joints()
        if not self.arm.lessons:
            self.watch_piece()
        self.pushed = 0.
        recorder.phase = 'approach'
        recorder.new_hold()
        try:
            if kind == 'carry on':
                demo.pick = self.carry_on  # The piece's rise is still measured from where the attempt found it.
            else:
                near = np.linalg.norm(self.arm.site(demo_joints(demo))[:3] - planner.box_centre(demo.points())) < NEAR
                if kind == 'back up':
                    report['back_up_mm'] = height * 1e3
                    self.back_up(height)
                else:
                    self.let_up(meanwhile=kind in ('straight', 'small move') or kind == 'as recorded' and near)
                if kind == 'small move':
                    self.loosen()
                self.look()
                demo.plan = plan = plan or (self.choose_recorded if kind == 'as recorded' else self.choose)(skip)
                demo.pick = self.carry_on if self.nowhere_to_go(plan) else self.pick
                report.update(grasp=plan['pose'].tolist(), cost_mm=plan['cost'] * 1e3, bend_mm=plan['bend'] * 1e3, opened=plan['opened'], way_s=len(plan['way']) * DT,
                              grasp_joints=[*map(float, plan['at']), plan['opened']], twin=plan.get('twin'))
            success, measured = self.finish()
            report.update({key: float(value) for key, value in measured.items()}, success=bool(success), why=None if success else 'not held')
        except planner.NoPlan as error:
            return dict(report, success=False, no_plan=True, why=f'no plan: {error}')
        except demo_recorder.Failed as error:
            report.update(success=False, why=str(error))
        _, _, _, links, bodies = zip(*recorder.observations[self.seen:])
        report['pushed_mm'] = self.pushed * 1e3
        if plan and 'length' in plan:
            report.update(length_mm=plan['length'] * 1e3, whole_cost_mm=(plan['length'] + max(0., self.pushed - PUSH_FREE)) * 1e3)
        report['camera_overlap_mm'] = float(self.arm.camera.overlap([row[4] for row in links], bodies, demo.scene.parts) * 1e3)
        if report['success'] and report['camera_overlap_mm'] > demo_recorder.CAMERA_OVERLAP_MM:
            report.update(success=False, why='camera passed through a piece')
        report['behind_deg'] = recorder.behind(self.from_tick)
        if report['success'] and report['behind_deg'] > demo_recorder.BEHIND_DEG:
            report.update(success=False, why='a joint did not follow its order')
        return report


class Early(Continuation):
    """Gets going at once although the hand is still moving, as ``Continuation`` does only for hands that stand.

    A soft start keeps the hand on its old course for the half second that a policy carries out; what it still has to turn is then hardly begun.
    """

    def __init__(self, *args):
        super().__init__(*args)
        if not self.touches and not (self.stands and np.abs(self.speed[:5]).max() < TURNS):
            self.stands, self.near, self.ramps = True, math.inf, EARLY  # One that rests far away still starts softly, as recordings do.


class Sinking(Early):
    """Turns while it goes down, from up to 60 mm above the piece, and is turned 10 mm above the grasp.

    ``recorded_way`` turns such a hand at its height first. In the half second that a policy carries out it then comes no lower, and one that is not sure of the turn stays up for good:
    each new plan turns again and puts off the way down.
    """

    straight_from, heights = .06, (.01, .02, .03, .05)


def is_stuck(recorder, arm):
    """Whether something holds the hand up: it is told to be clearly elsewhere, farther than a hand trails that moves this fast.

    A policy may go on ordering the hand farther and farther away while it cannot move.
    """
    told, before, now = (arm.site(q)[:3] for q in (recorder.request, recorder.q[-min(len(recorder.q), round(.05 / DT))], recorder.q[-1]))
    return bool(np.linalg.norm(told - now) > STUCK + TRAILS_S * np.linalg.norm(now - before) / .05)


def arm_touches(world):
    """The pieces that the arm touches right now."""
    return sorted({int(body) - 1 for _, body, *_ in world.current_arm_contacts() if body > 0})


def both_jaws_press(recorder):
    """Whether both jaws pressed on the piece in the last tick. Ask before keeping the state."""
    return set(FINGERS) <= recorder.carriers()[0]


def demo_joints(demo):
    return demo.world.joints()


def jammed(report):
    """Whether the physics became too slow, as when the hand wedges the pile. Other ways from the same moment would mostly do the same."""
    return 'simulation too slow' in (report['why'] or '')


def small_move(begin, toward, pressed, most=MOST_TRIES, make=Continuation):
    """The shortest way that works. Yields everything tried, the chosen one last.

    A way's length is known before it is tried and pushing only adds to it. So once one has worked, only shorter ones
    than its length with pushing are still worth trying.
    """
    first = make(begin(), toward, pressed)
    try:
        first.let_up(meanwhile=True)
        first.loosen()
    except demo_recorder.Failed as error:
        yield dict(kind='small move', success=False, why=str(error)), first
        return
    first.look()
    best, failed, tried = None, [], 0
    for plan in first.small_moves():
        if tried >= most or best and plan['length'] * 1e3 >= best[0]['whole_cost_mm']:
            break
        heights = [rise for rise, _ in failed]
        if any(plan['bend'] <= rise and heights.count(rise) >= ENOUGH for rise in heights):
            continue
        if any(plan['bend'] <= rise and np.linalg.norm(plan['pose'][:3] - pose[:3]) < APART[0] and turn_between(plan['pose'][3:], pose[3:]) < APART[1] for rise, pose in failed):
            continue  # Hardly different from one that failed. The same grasp from higher up is.
        tried += 1
        going = make(begin(), toward, pressed)
        report = going.run('small move', plan=plan)
        if not report['success']:
            failed.append((plan['bend'], plan['pose']))
            yield report, going
            if jammed(report):
                break
        elif best is None or report['whole_cost_mm'] < best[0]['whole_cost_mm']:
            if best:
                yield best
            best = report, going
        else:
            yield report, going
    if best:
        yield best
    elif not tried:
        yield dict(kind='small move', success=False, no_plan=True, why='no plan: no free small move'), first


def corrections(begin, toward, tries=4, pressed=False, closing=False, most=math.inf, make=Continuation):
    """Try to finish the grasp from one moment. Yields ``(report, continuation)`` for everything tried, ending with the one to take if any worked.

    ``begin()`` gives a fresh episode standing at that moment. Each kind that applies gets up to ``tries`` different grasps,
    and all together about ``most``: where many have failed, what works in the end is nothing a picture could tell.
    ``pressed``: both jaws press on the piece. ``closing``: the other hand means to close its jaws right now.
    ``make`` may be a ``Continuation`` that goes on after the grasp.
    """
    first, done = make(begin(), toward, pressed), 0
    touches = bool(first.touches)
    kinds = ['carry on'] if pressed or closing and first.surrounds() or first.closes() or first.in_place() else []
    if first.touches:
        kinds += ['small move', 'back up']
    elif low_beside(first.arm.site(demo_joints(first.demo)), first.demo.points(), first.straight_from):
        kinds += ['straight', 'small move', 'back up']
    else:
        kinds.append('as recorded')  # Nothing else: like states must get like answers.
    for kind in kinds:
        if done >= most:
            return
        if kind == 'small move':
            first, worked, stop = None, False, False
            for report, going in small_move(begin, toward, pressed, min(MOST_TRIES, most - done), make):
                yield report, going
                done, worked, stop = done + 1, report['success'], jammed(report)
            if worked or stop:
                return
            continue
        for height in BACK_UP if kind == 'back up' else (None,):
            skip = []
            for _ in range(1 if kind == 'carry on' else tries if height in (None, BACK_UP[-1]) else min(tries, ENOUGH)):
                if done >= most:
                    return
                going, first = first or make(begin(), toward, pressed), None
                report = going.run(kind, skip, height=height)
                done += 1
                yield report, going
                if report['success'] or jammed(report):
                    return
                if report.get('no_plan'):
                    if not touches and report['why'].endswith(NO_WAY_IN):
                        return  # Nothing has moved, so the other kinds would find the same.
                    break
                skip.append(report.get('grasp', np.zeros(7)))


def gaps(arm, ours, theirs):
    """How far apart two hands are, target by target: millimetres between the grasp sites, degrees between the hands, and degrees between jaw angles."""
    a, b = (np.array([arm.site(q) for q in np.asarray(rows, float)]) for rows in (ours, theirs))
    turned = [math.degrees(turn_between(p, q)) for p, q in zip(a[:, 3:], b[:, 3:])]
    return dict(mm=np.linalg.norm(a[:, :3] - b[:, :3], axis=1) * 1e3, deg=np.array(turned), jaw_deg=np.degrees(np.abs(np.asarray(ours)[:, 5] - np.asarray(theirs)[:, 5])))
