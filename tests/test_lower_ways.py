"""lower_ways: how high and long a way is, and the line that the hand follows."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / part) for part in ('experiments/planner_takeover', 'scripts', 'src')]
import lower_ways


def test_shape_of_up_across_and_down():
    found = lower_ways.shape([[0, 0, .01], [0, 0, .02], [.02, 0, .02], [.02, 0, .005]])
    assert found == pytest.approx(dict(rise=10., way=45., over=1.))


def test_a_straight_way_does_not_rise():
    found = lower_ways.shape([[0, 0, .01], [.01, 0, .0075], [.02, 0, .005]])
    assert found['rise'] == 0 and found['over'] < 1


@pytest.mark.parametrize('rise', [0., .005])
def test_the_line_ends_at_the_grasp_and_never_goes_back(rise):
    across, high = np.array(lower_ways.line(rise)).T
    assert across[-1] == 1 and (np.diff(across) >= 0).all() and high.max() == (1 if rise else -1) and high[-1] == (0 if rise else -1)
