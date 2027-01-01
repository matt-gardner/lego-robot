"""The quick test of the fingers against neighbours: it may let a bad candidate pass, but never refuses a good one."""
from types import SimpleNamespace

import numpy as np

from so101 import all_grasps
from so101.arm_planner import CLOSED, rotation

HALF = np.array([.004, .012, .02])
AT = np.array([.012, 0., .01])


def about_y(angle):
    return np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.], [-np.sin(angle), 0., np.cos(angle)]])


class Hand:
    """Two boxes: one stands still, the other swings about an axis above it as the jaws close."""

    touch, opened, shover = .002, .4, None

    def __init__(self):
        self.shapes = [(link, 'box', np.zeros(3), np.eye(3), [HALF, HALF], .03) for link in (4, 5)]
        self.hands = {}

    def hand_hits(self, site, turn, jaw, tree, touch=True):
        hinge, swing = np.array([-.005, 0., .05]), about_y(jaw)
        self.hands[jaw] = {4: (AT, rotation([np.cos(.1), 0., 0., np.sin(.1)])), 5: (hinge + swing @ [0., 0., -.045], swing)}
        local = (tree.data - site) @ turn
        return any((np.abs((local - at) @ base) <= HALF - self.touch).all(1).any() for at, base in self.hands[jaw].values())


def test_only_hands_without_room_are_refused():
    from scipy.spatial import cKDTree
    arm, rng = Hand(), np.random.default_rng(0)
    points, own, options = rng.uniform(-.05, .05, (250, 3)), rng.uniform(-.012, .012, (60, 3)), []
    for _ in range(600):
        q = rng.normal(size=4)
        options.append((0., rng.uniform(-.02, .02, 3), rotation(q / np.linalg.norm(q)), np.eye(3), 0., 0.))
    truly = []
    for _, site, turn, *_ in options:  # As ``fit`` tells it.
        meets = next((jaw for jaw in np.linspace(arm.opened, CLOSED, 24) if arm.hand_hits(site, turn, float(jaw), cKDTree(own))), None)
        truly.append(meets is not None and not arm.hand_hits(site - [0., 0., arm.touch], turn, float(meets), cKDTree(points)))
    free, truly = all_grasps.room(arm, options, own, points, steps=(40, 8, 1)), np.array(truly)
    assert 20 < truly.sum() < 580
    assert not (truly & ~free).any()  # No good one is lost,
    assert (~free).sum() > .7 * (~truly).sum()  # and most bad ones are found.


def test_the_base_turns_toward_a_piece_too_far_for_an_upright_hand():
    def ik(position, heading, seed):
        return np.r_[np.arctan2(position[1], position[0]), .1, .2, .3, .4] if np.hypot(*position[:2]) < .3 else None
    arm, seed = SimpleNamespace(ik=ik, home=np.zeros(6)), np.r_[0., 1., 2., 3., 4., 0.]
    assert np.allclose(all_grasps.facing(arm, np.array([.25, .25, .02]), seed), [np.pi / 4, 1., 2., 3., 4., 0.])
    assert np.array_equal(all_grasps.facing(arm, np.array([2., 2., .02]), seed), seed)


def test_like_grasps_count_once():
    one = (0., np.zeros(3), np.eye(3), np.eye(3), 0., 0.)
    half_turn = (0., np.zeros(3), np.diag([-1., -1., 1.]), np.eye(3), 0., 0.)
    assert all_grasps.like(one, (0., np.array([.003, 0., 0.]), np.eye(3), np.eye(3), 0., 0.))
    assert not all_grasps.like(one, (0., np.array([.005, 0., 0.]), np.eye(3), np.eye(3), 0., 0.)) and not all_grasps.like(one, half_turn)


def test_neighbours_leave_out_the_piece_itself():
    clouds = [np.zeros((5, 3)), np.full((7, 3), .01), np.full((9, 3), 1.)]
    pile = all_grasps.Pile(SimpleNamespace(clouds=clouds, wall_points=[], centre=lambda i: clouds[i].mean(0)))
    table = len(all_grasps.planner.table_points(np.zeros(3)))
    assert len(pile.beside(0)) == 7 + table and len(pile.beside(1)) == 5 + table
