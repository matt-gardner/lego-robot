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
        pan = round(-math.atan2(point[1], point[0] - SHOULDER), 2)  # A hand leans in the arm's own plane, which for the ends of a long piece is not that of its middle.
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
    """``(seed, options)`` like ``recorded_grasps``: hands from anywhere whose fingers may have room, the likeliest to hold first, and no two alike."""
    key = (scene.poses.tobytes(), target, (arm.shover or arm).touch)
    kept = vars(arm).setdefault('any_hands', {})
    if key not in kept:
        kept.clear()  # Only the tries from one moment ask for the same again.
        kept[key] = _any_hand(arm, scene, target)
    return kept[key]


def _any_hand(arm, scene, target):
    cloud, seed = scene.clouds[target], all_grasps.facing(arm, scene.centre(target), np.r_[np.asarray(arm.home, float)[:5], 0.])
    options = drawn(arm, cloud, np.random.default_rng(0))  # The same hands for the same piece every time.
    beside = all_grasps.Pile(scene).beside(target)
    asked = [finger_room.room(arm, options[i:i + BLOCK], cloud, beside) for i in range(0, len(options), BLOCK)]
    free, first = (np.concatenate(answers) for answers in zip(*asked))
    options = [options[i] for i in np.flatnonzero(free & (first >= CLOSES) & (first < finger_room.CLOSING))]
    if not options:
        return seed, []
    tree = cKDTree(cloud)
    across, reach = surface(cloud, tree), float(np.linalg.norm([2 * SPREAD[0] + .01, planner.FINGER_HALF_WIDTH, planner.PAD_BELOW]))
    worth = np.array([hold(cloud, across, near, option[1], option[2]) for option, near in zip(options, tree.query_ball_point([option[1] for option in options], reach))])
    return seed, apart([options[i] for i in np.argsort(-worth, kind='stable') if worth[i] > 0])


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
