"""Hands from anywhere: a search over every way to close the jaws on a piece, for pieces that no listed grasp gets hold of.

The lists in ``grasp_continuation`` and ``all_grasps`` close square on a piece's sides at some leans. In a crowded pile the only
free hold may be across a corner, over an edge or along the thickness of a tilted plate. Here hands are drawn at every lean and
turn with any point of the piece between their pads; those whose fingers have no room go; and what is left is put in the order
in which hands like them held pieces in the engine. Whether a hand gets there is still for ``fit`` and its way to say.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from so101 import all_grasps, arm_planner as planner, finger_room
from so101 import grasp_continuation as grasping

DRAWN, BLOCK = 12000, 1000  # Hands drawn for a piece; and asked at once for room, as all at once take gigabytes with the many points of a large plate.
LEANS = math.radians(-88), math.radians(60)  # From nearly flat, reaching away from the robot, to leaning back toward it.
SPREAD = np.array([.012, .004, .007])  # Metres either way from a point of the piece to the middle of the pads: along the closing way, across it, along the fingers.
CLOSES = 4  # Steps of a 40th of a radian that the widest jaws must be able to close before they may meet the piece: else a finger stands in it.
MOST = 300  # Hands handed on.
PAD = planner.PAD_BELOW + planner.PAD_ABOVE
ENDS, NEIGHBOURS = .0015, 12  # Metres from the outermost point between the pads that a jaw touches; and points that tell how the surface lies.
SHOULDER = .0388353  # Metres in front of the robot's origin about which the arm turns.
DRAWN_NEAR, NEAR_TURN, AT_PIECE = 2000, math.radians(12), .02  # Hands drawn round one that stands at the piece; how far they are turned either way; and metres from the piece within which it does.
FARTHER, FAR = .2, .3  # What a hand loses in worth that is this many metres away or more: of two that are as good the shorter way is first.
LIKE_FAILED, ALIKE = .6, (.015, math.radians(25))  # What a hand loses that is just like one that failed; and metres and turn at which that has mostly worn off.
KEPT, MOST_KEPT = {}, 8  # Lists by pile, piece and shove.


def surface(cloud, tree):
    """The direction across the surface at every point of a piece."""
    near = cloud[tree.query(cloud, min(NEIGHBOURS, len(cloud)))[1]]
    near = near - near.mean(1, keepdims=True)
    return np.linalg.eigh(np.einsum('nki,nkj->nij', near, near))[1][:, :, 0]


def drawn(arm, cloud, rng, count=DRAWN):
    """Random hands as options like those of ``nearest_grasps``, without costs."""
    bends, options = {}, []
    points = cloud[rng.integers(len(cloud), size=count)]
    pitches, headings, offsets = rng.uniform(*LEANS, count), rng.uniform(-math.pi, math.pi, count), rng.uniform(-SPREAD, SPREAD, (count, 3))
    for point, pitch, heading, offset in zip(points, pitches, headings, offsets):
        pan = pan_to(point)  # A hand leans in the arm's own plane, which for the ends of a long piece is not that of its middle.
        if pan not in bends:
            bends[pan] = arm.bend(np.r_[pan, np.asarray(arm.home, float)[1:5], 0.])
        lean = planner.rotation([math.cos(pitch / 2), *(bends[pan] * math.sin(pitch / 2))])
        turn = lean @ planner.rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)])
        options.append((0., point + turn @ offset, turn, lean, float(heading), float(pitch)))
    return options


def hold(cloud, across, near, site, turn):
    """How well the pads at ``site`` would hold, from 0 to 2: the share of their height that is on the piece, and how squarely its surface faces the jaw that meets it less squarely."""
    local = (cloud[near] - site) @ turn
    between = (np.abs(local[:, 1]) < planner.FINGER_HALF_WIDTH) & (local[:, 2] > -planner.PAD_BELOW) & (local[:, 2] < planner.PAD_ABOVE)
    if between.sum() < 3:
        return 0.
    local, facing = local[between], np.abs(across[near][between] @ turn[:, 0])
    return min(1., float(np.ptp(local[:, 2])) / PAD) + min(float(facing[local[:, 0] < local[:, 0].min() + ENDS].mean()), float(facing[local[:, 0] > local[:, 0].max() - ENDS].mean()))


def any_hand(arm, scene, target, toward):
    """``(seed, options)`` like ``recorded_grasps``: hands from anywhere whose fingers may have room, the likeliest to hold first, and no two alike.

    Of hands as likely the one nearer to ``toward`` is first. Hands like those of ``arm.avoid``, which failed, come later: what holds may be at another end or angle.
    """
    seed, options, worth = kept(arm, scene, target, 'anywhere', lambda rng, cloud: drawn(arm, cloud, rng))
    if not options:
        return seed, []
    sites, turns = np.array([option[1] for option in options]), np.array([grasping.quaternion(option[2]) for option in options])
    if toward is not None:
        worth = worth - FARTHER * np.minimum(1., away(sites, turns, toward) / FAR)
    for failed in arm.avoid:
        failed = np.asarray(failed, float)
        worth = worth - LIKE_FAILED * np.exp(-(np.linalg.norm(sites - failed[:3], axis=1) / ALIKE[0]) ** 2 - (angles(turns, failed[3:]) / ALIKE[1]) ** 2)
    return seed, [options[i] for i in np.argsort(-worth, kind='stable')]


def near_hand(arm, scene, target, toward):
    """As ``any_hand``, but only hands close to ``toward``, where somebody has put the hand at the piece already."""
    toward = np.asarray(toward, float)
    if np.linalg.norm(scene.clouds[target] - toward[:3], axis=1).min() > AT_PIECE:
        return np.r_[np.asarray(arm.home, float)[:5], 0.], []
    seed, options, worth = kept(arm, scene, target, toward.tobytes(), lambda rng, cloud: drawn_near(arm, toward, rng))
    if not options:
        return seed, []
    sites, turns = np.array([option[1] for option in options]), np.array([grasping.quaternion(option[2]) for option in options])
    return seed, [options[i] for i in np.argsort(away(sites, turns, toward) / FAR - worth, kind='stable')]


def angles(turns, turn):
    return 2 * np.arccos(np.minimum(1., np.abs(turns @ turn)))


def away(sites, turns, toward):
    """Metres from ``toward``, turns counted as the way at the end of a lever."""
    return np.linalg.norm(sites - toward[:3], axis=1) + grasping.LEVER * angles(turns, toward[3:])


def drawn_near(arm, toward, rng, count=DRAWN_NEAR):
    """Random hands a little beside ``toward``, farther in and turned, as options without costs."""
    base, options = planner.rotation(toward[3:]), []
    shifts, twists = rng.uniform([-.008, -.008, -.03], [.008, .008, .004], (count, 3)), rng.uniform(-NEAR_TURN, NEAR_TURN, (count, 2))
    for shift, (more, turned) in zip(shifts, twists):
        site = toward[:3] + base @ shift
        bend = arm.bend(np.r_[pan_to(site), np.asarray(arm.home, float)[1:5], 0.]) if not options else bend
        upright = np.cross(base[:, 2], [0., 0., 1.])
        pitch = float(-math.asin(np.clip(upright @ bend, -1., 1.)) + more)
        lean = planner.rotation([math.cos(pitch / 2), *(bend * math.sin(pitch / 2))])
        flat = lean.T @ base
        heading = float(math.atan2(flat[1, 0], flat[0, 0]) + turned)
        options.append((0., site, lean @ planner.rotation([math.cos(heading / 2), 0., 0., math.sin(heading / 2)]), lean, heading, pitch))
    return options


def pan_to(site):
    return round(-math.atan2(site[1], site[0] - SHOULDER), 2)


def kept(arm, scene, target, which, draw):
    """``_ranked``, once for all the tries from one moment."""
    key = (scene.poses.tobytes(), target, which, (arm.shover or arm).touch)
    if key not in KEPT:
        while len(KEPT) >= MOST_KEPT:
            KEPT.pop(next(iter(KEPT)))
        KEPT[key] = _ranked(arm, scene, target, draw)
    return KEPT[key]


def _ranked(arm, scene, target, draw):
    cloud, seed = scene.clouds[target], all_grasps.facing(arm, scene.centre(target), np.r_[np.asarray(arm.home, float)[:5], 0.])
    options = draw(np.random.default_rng(0), cloud)  # The same hands for the same piece every time.
    beside = all_grasps.Pile(scene).beside(target)
    asked = [finger_room.room(arm, options[i:i + BLOCK], cloud, beside) for i in range(0, len(options), BLOCK)]
    free, first = (np.concatenate(answers) for answers in zip(*asked))
    options = [options[i] for i in np.flatnonzero(free & (first >= CLOSES) & (first < finger_room.CLOSING))]
    if not options:
        return seed, [], np.zeros(0)
    tree = cKDTree(cloud)
    across, reach = surface(cloud, tree), float(np.linalg.norm([2 * SPREAD[0] + .01, planner.FINGER_HALF_WIDTH, planner.PAD_BELOW]))
    worth = np.array([hold(cloud, across, near, option[1], option[2]) for option, near in zip(options, tree.query_ball_point([option[1] for option in options], reach))])
    order = apart([(*options[i], worth[i]) for i in np.argsort(-worth, kind='stable') if worth[i] > 0])
    return seed, [option[:6] for option in order], np.array([option[6] for option in order])


def apart(options):
    """The first ``MOST`` that are not like an earlier one. Half a turn of the hand is another way to get there, so it counts as different."""
    left, sites, turns = [], np.zeros((0, 3)), np.zeros((0, 4))
    for option in options:
        turn = grasping.quaternion(option[2])
        like = (np.linalg.norm(sites - option[1], axis=1) < grasping.APART[0]) & (np.abs(turns @ turn) > math.cos(grasping.APART[1] / 2))
        if like.any():
            continue
        left.append(option)
        sites, turns = np.vstack([sites, option[1]]), np.vstack([turns, turn])
        if len(left) == MOST:
            break
    return left
