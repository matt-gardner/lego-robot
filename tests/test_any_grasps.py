"""Hands from anywhere: which are kept, how they are ranked, and a lift that goes on until the piece is free."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from so101 import any_grasps
from so101 import grasp_continuation as grasping
from so101.arm_planner import rotation


def plate(size):
    """Points a millimetre apart on the surface of a box round the origin."""
    half = np.asarray(size) / 2
    axes = [np.linspace(-h, h, max(3, int(2e3 * h) + 1)) for h in half]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    return points[(np.abs(np.abs(points) - half) < 1e-9).any(1)]


def worth(cloud, site, turn):
    tree = cKDTree(cloud)
    return any_grasps.hold(cloud, any_grasps.surface(cloud, tree), tree.query_ball_point(site, .04), np.asarray(site, float), turn)


def about_z(degrees):
    return rotation([np.cos(np.radians(degrees) / 2), 0., 0., np.sin(np.radians(degrees) / 2)])


def test_square_and_deep_is_worth_most():
    cloud = plate([.008, .03, .02])
    square = worth(cloud, [0., 0., 0.], np.eye(3))
    assert square > 1.8
    assert worth(cloud, [0., 0., 0.], about_z(25)) < square - .05  # At a slant.
    assert worth(cloud, [0., 0., .015], np.eye(3)) < square - .3  # With only the tips of the pads on it.
    assert worth(cloud, [.1, 0., 0.], np.eye(3)) == 0.  # Beside it.


def test_like_hands_come_once_and_the_better_one_stays():
    option = lambda x, degrees: (0., np.array([x, 0., 0.]), about_z(degrees), np.eye(3), np.radians(degrees), 0.)
    options = [option(0., 0.), option(.002, 5.), option(.006, 0.), option(0., 20.), option(0., 180.)]
    assert [(o[1][0], round(np.degrees(o[4]))) for o in any_grasps.apart(options)] == [(0., 0), (.006, 0), (0., 20), (0., 180)]


def test_hands_are_drawn_round_the_piece_and_the_same_every_time():
    arm, cloud = SimpleNamespace(home=np.zeros(6), bend=lambda q: np.array([-np.sin(q[0]), np.cos(q[0]), 0.])), plate([.03, .03, .01]) + [.2, .1, .02]
    one, two = (any_grasps.drawn(arm, cloud, np.random.default_rng(0), 300) for _ in range(2))
    assert all(np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]) for a, b in zip(one, two))
    assert cKDTree(cloud).query([o[1] for o in one])[0].max() < np.linalg.norm(any_grasps.SPREAD)
    pitches = np.array([o[5] for o in one])
    assert pitches.min() < np.radians(-75) and pitches.max() > np.radians(50)
    for _, _, turn, lean, heading, pitch in one[:20]:
        assert np.allclose(turn, lean @ about_z(np.degrees(heading))) and np.isclose(lean[2, 2], np.cos(pitch))


def listed(monkeypatch, hands, worth):
    """What ``any_hand`` chooses from, without a pile."""
    options = [(0., np.array([x, 0., 0.]), about_z(degrees), np.eye(3), np.radians(degrees), 0.) for x, degrees in hands]
    monkeypatch.setattr(any_grasps, 'kept', lambda *_: (np.zeros(6), options, np.array(worth)))
    def first(avoid=()):
        rows = any_grasps.any_hand(SimpleNamespace(avoid=avoid), None, 0, np.r_[0., 0., 0., 1., 0., 0., 0.])[1]
        return [(float(row[1][0]), round(float(np.degrees(row[4])), 6)) for row in rows]
    return first


def test_after_a_failure_a_different_hand_is_next_not_its_neighbour(monkeypatch):
    first = listed(monkeypatch, [(0., 0.), (.005, 0.), (.08, 0.)], [1.8, 1.79, 1.5])
    assert first()[0] == (0., 0.)
    assert first(avoid=[np.r_[0., 0., 0., 1., 0., 0., 0.]])[0] == (.08, 0.)


def test_of_hands_as_good_the_nearer_one_is_first(monkeypatch):
    assert listed(monkeypatch, [(.2, 0.), (.02, 0.), (.02, 90.)], [1.5, 1.5, 1.5])() == [(.02, 0.), (.02, 90.), (.2, 0.)]


def test_hands_round_the_present_one_stay_near_it_and_are_none_if_it_stands_elsewhere():
    arm = SimpleNamespace(home=np.zeros(6), bend=lambda q: np.array([-np.sin(q[0]), np.cos(q[0]), 0.]))
    lean = rotation([np.cos(.2), 0., -np.sin(.2), 0.])  # In the plane of an arm that points straight ahead.
    here = np.r_[.2, 0., .03, grasping.quaternion(lean @ about_z(40))]
    for _, site, turn, *_ in any_grasps.drawn_near(arm, here, np.random.default_rng(0), 50):
        assert np.linalg.norm(site - here[:3]) < .033 and grasping.turn_between(grasping.quaternion(turn), here[3:]) < np.radians(18)
    assert any_grasps.near_hand(arm, SimpleNamespace(clouds=[np.zeros((4, 3))]), 0, here)[1] == []


@pytest.mark.parametrize('rests, links, steps', [([0.], {4, 5}, 0), ([.9, .5, 0.], {4, 5}, 2), ([.9] * 9, {4, 5}, grasping.FREE_STEPS), ([.9] * 9, {4}, 0)])
def test_a_lift_goes_on_until_the_jaws_alone_carry_the_piece(monkeypatch, rests, links, steps):
    """A long plate held at one end: its other end leaves the pile late. A piece that one finger has lost is not pulled any higher."""
    moved, left = [], iter(rests)
    recorder = SimpleNamespace(carriers=lambda: (links, next(left)), request=np.zeros(6), move=lambda rows, seconds, stop: moved.append(rows), hold=lambda seconds: None)
    monkeypatch.setattr(grasping, 'straight_rise', lambda arm, joints, height: [np.zeros(5)])
    grasping.Continuation.rise_free(SimpleNamespace(recorder=recorder, arm=None, laden=lambda: False))
    assert len(moved) == steps
