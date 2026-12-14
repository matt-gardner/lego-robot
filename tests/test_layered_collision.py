import numpy as np
import pytest
from scipy.spatial import ConvexHull

from so101.layered_collision import solid_layers
from so101.solid_collision import repair_t_junctions


def box_triangles(low, high):
    points = np.array([[x, y, z] for x in (low[0], high[0])
                       for y in (low[1], high[1]) for z in (low[2], high[2])])
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
             [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
             [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return points[faces]


@pytest.mark.parametrize("scale", [1., .001])
def test_solid_partition_preserves_ring_void_and_volume_at_any_scale(scale):
    triangles = np.concatenate([
        box_triangles([0, 0, 0], [1, 3, 1]), box_triangles([2, 0, 0], [3, 3, 1]),
        box_triangles([1, 0, 0], [2, 1, 1]), box_triangles([1, 2, 0], [2, 3, 1]),
    ]) * scale
    hulls, receipt = solid_layers(triangles)
    assert receipt["exact_prismatic_layers"]
    assert sum(ConvexHull(hull).volume for hull in hulls) == pytest.approx(8 * scale**3)
    cavity = np.array([1.5, 1.5, .5]) * scale
    for hull in hulls:
        planes = ConvexHull(hull).equations
        assert np.any(planes[:, :3] @ cavity + planes[:, 3] > 0)


def test_nonprismatic_shapes_are_explicitly_approximate_and_slice_bounded():
    points = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    triangles = points[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    hulls, receipt = solid_layers(triangles, maximum_slice_height_m=.1)
    assert not receipt["exact_prismatic_layers"]
    assert receipt["layers"] == 10
    assert sum(ConvexHull(hull).volume for hull in hulls) == pytest.approx(1 / 6, abs=.001)


def test_t_junction_split_keeps_original_surface_plane():
    triangles = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]],
                          [[.5, 0, 0], [0, 0, 0], [0, -1, 0]]])
    vertices, faces, report = repair_t_junctions(triangles)
    assert report["split_triangles"] == 1
    assert len(faces) > len(triangles)
    np.testing.assert_array_equal(vertices[:, 2], 0.)
