import pytest

from check_weights import fisher, from_rest, sign


def test_from_rest():
    assert all(map(from_rest, ('whole', 'push whole', 'push from rest')))
    assert not any(map(from_rest, ('late', 'push near', 'grasp 1.5 s before')))


def test_fisher():
    assert fisher(3, 4, 1, 4) == pytest.approx(34 / 70)  # The lady tasting tea, both sides.
    assert fisher(16, 26, 16, 26) == pytest.approx(1)
    assert fisher(0, 0, 1, 4) is None
    assert fisher(26, 26, 16, 26) == pytest.approx(fisher(0, 26, 10, 26))


def test_sign():
    assert sign(0, 0) == 1
    assert sign(6, 0) == sign(0, 6) == pytest.approx(2 / 64)
    assert sign(3, 3) == 1
