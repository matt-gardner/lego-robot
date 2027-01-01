"""States of piles with pieces laid aside: they are laid singly, and never into a plate whose points are only on its rim."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / folder) for folder in ('scripts', 'experiments/planner_takeover')]
unpile = pytest.importorskip('unpile')


def rim(centre, half, height=0.):
    t = np.linspace(-half, half, 41)
    side = np.full_like(t, half)
    return np.array([*zip(t, side), *zip(t, -side), *zip(side, t), *zip(-side, t)]) @ np.eye(2, 3) + [*centre, height]


def test_the_middle_of_a_plate_is_covered():
    cover = unpile.footprint(rim((.3, 0.), .1))
    assert np.linalg.norm(cover - [.3, 0.], axis=1).min() < .006


def test_spots_are_behind_free_and_apart():
    middle, plate = np.array([.22, .05]), unpile.footprint(rim((.35, .05), .08))
    radii = [.05, .03, .02, .02, .01]
    spots = np.array(unpile.spots_for(plate, radii, middle, [(.5, .05, .02)], np.random.default_rng(0)))
    away = middle / np.linalg.norm(middle)
    for k, (spot, radius) in enumerate(zip(spots, radii)):
        assert np.linalg.norm(plate - spot, axis=1).min() > radius + unpile.FROM_PILE
        assert (spot - middle) @ away > np.cos(unpile.BEHIND) * np.linalg.norm(spot - middle) - 1e-9
        assert np.linalg.norm(spot - [.5, .05]) > radius + .02 + unpile.APART
        assert all(np.linalg.norm(spot - spots[j]) > radius + radii[j] + unpile.APART for j in range(k))


def test_a_piece_without_room_gets_no_spot():
    assert unpile.spots_for(np.zeros((1, 2)), [2., .01], np.array([.2, 0.]), [], np.random.default_rng(0))[0] is None
