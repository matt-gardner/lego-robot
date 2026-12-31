"""The quick test of the fixed jaw against neighbours: it may let a bad candidate pass, but never refuses a good one."""
from types import SimpleNamespace

import numpy as np

from so101 import all_grasps
from so101.arm_planner import rotation

HALF = np.array([.004, .012, .02])


class Hand:
    """A hand that is one box, 10 mm beside the grasp site and turned a little."""

    touch, opened, home = .002, 1., np.zeros(6)
    turn, at = rotation([.98, .1, .05, .16] / np.linalg.norm([.98, .1, .05, .16])), np.array([.01, 0., .02])

    def __init__(self):
        self.shapes = [(4, 'box', np.zeros(3), np.eye(3), [HALF, HALF], .03)]
        self.hands = {1.: {4: (self.at, self.turn)}}

    def hand_hits(self, *_):
        pass


def really_in(site, turn, points):
    local = (points - site) @ turn
    return bool((np.abs((local - Hand.at) @ Hand.turn) <= HALF - Hand.touch).all(1).any())


def test_only_hands_that_stand_in_a_point_are_refused():
    arm, rng = Hand(), np.random.default_rng(0)
    points, options = rng.uniform(-.05, .05, (400, 3)), []
    for _ in range(600):
        q = rng.normal(size=4)
        turn = rotation(q / np.linalg.norm(q))
        options.append((0., rng.uniform(-.05, .05, 3), turn, np.eye(3), 0., 0.))
    free = all_grasps.jaw_free(arm, options, points, steps=(40, 8, 1))
    truly = np.array([not really_in(option[1] - [0., 0., arm.touch], option[2], points) for option in options])
    assert not (truly & ~free).any()  # No good one is lost,
    assert (~free).sum() > .8 * (~truly).sum() > 50  # and most bad ones are found.


def test_like_grasps_count_once():
    one = (0., np.zeros(3), np.eye(3), np.eye(3), 0., 0.)
    half_turn = (0., np.zeros(3), np.diag([-1., -1., 1.]), np.eye(3), 0., 0.)
    assert all_grasps.like(one, (0., np.array([.003, 0., 0.]), np.eye(3), np.eye(3), 0., 0.))
    assert not all_grasps.like(one, (0., np.array([.005, 0., 0.]), np.eye(3), np.eye(3), 0., 0.)) and not all_grasps.like(one, half_turn)


def test_neighbours_leave_out_the_piece_itself():
    clouds = [np.zeros((5, 3)), np.full((7, 3), .01), np.full((9, 3), 1.)]
    pile = all_grasps.Pile(SimpleNamespace(clouds=clouds, wall_points=[], centre=lambda i: clouds[i].mean(0)))
    assert len(pile.beside(0)) == 7 and len(pile.beside(1)) == 5
