import numpy as np
import pytest
from scipy.spatial import ConvexHull

from so101.compact_solid_collision import merge_columns


def box(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])])


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_adjacent_identical_columns_merge_in_the_original_frame(axis):
    low, middle, high = np.zeros(3), np.ones(3), np.ones(3)
    high[axis] = 2
    low_second = low.copy()
    low_second[axis] = 1
    merged = merge_columns([box(low, middle), box(low_second, high)], axis)
    assert len(merged) == 1
    assert ConvexHull(merged[0]).volume == pytest.approx(2)
    np.testing.assert_array_equal(merged[0].min(axis=0), low)
    np.testing.assert_array_equal(merged[0].max(axis=0), high)


def test_columns_do_not_bridge_an_air_gap_or_fill_a_staircase():
    assert len(merge_columns([box([0, 0, 0], [1, 1, 1]),
                              box([0, 0, 1.1], [1, 1, 2])])) == 2
    assert len(merge_columns([box([0, 0, 0], [1, 1, 1]),
                              box([0, 0, 1], [2, 1, 2])])) == 2
