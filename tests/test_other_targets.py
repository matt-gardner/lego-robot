import numpy as np
import pytest

pytest.importorskip('mujoco')
from so101 import other_targets  # noqa: E402

CENTRES = np.array([[.2, 0., .01], [.2, .01, .01], [.2, .05, .01], [.2, -.05, .01], [.22, .12, .01], [.4, 0., .01]])


def asked(pixels, works=lambda i: True, centres=CENTRES):
    rays, taken = other_targets.directions([.15, 0., .15], centres), []
    for i in other_targets.others_to_ask(centres, rays, pixels, 0, taken, np.random.default_rng(3)):
        if works(i):
            taken.append(i)
    return taken


def test_pieces_too_near_or_out_of_reach_are_not_asked_about():
    assert sorted(asked([9] * 6)) == [2, 3, 4]


def test_pieces_in_the_image_come_first_and_few_others_follow():
    assert asked([9, 9, 0, 0, 9, 9])[0] == 4 and len(asked([9, 9, 0, 0, 9, 9])) == 2
    assert len(asked([9, 9, 0, 0, 0, 9])) == 1
    assert asked([9, 9, 0, 0, 0, 9], works=lambda i: i == 3) == [3]  # Those that failed do not count.


def test_a_piece_right_behind_another_is_not_asked_about():
    rays = other_targets.directions([.0, 0., .01], np.array([[.16, 0., .01], [.25, .001, .01]]))
    assert list(other_targets.others_to_ask(np.array([[.16, 0., .01], [.25, .001, .01]]), rays, [9, 9], 0, [], np.random.default_rng(1))) == []
