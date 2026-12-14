import numpy as np
import pytest

pytest.importorskip("manifold3d")
pytest.importorskip("shapely")

from so101.closed_solid_collision import closed_union, compare_sections, convex_surface


def box(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def test_boolean_union_removes_internal_faces_without_losing_solid_volume():
    union = closed_union([box([0, 0, 0], [1, 1, 1]), box([0, 0, 1], [1, 1, 2])])
    assert union.volume() == pytest.approx(2)
    assert len(union.decompose()) == 1
    assert union.num_tri() < 24


def test_independent_section_check_detects_cavity_filling():
    cells = [box([0, 0, 0], [1, 3, 1]), box([2, 0, 0], [3, 3, 1]),
             box([1, 0, 0], [2, 1, 1]), box([1, 2, 0], [2, 3, 1])]
    triangles = []
    for cell in cells:
        vertices, faces = convex_surface(cell)
        triangles.extend(vertices[faces])
    correct = compare_sections(np.asarray(triangles), cells)
    assert correct["maximum_sampled_boundary_error_m"] < 1e-12
    assert correct["hole_count_mismatch_samples"] == 0
    filled = compare_sections(np.asarray(triangles), [box([0, 0, 0], [3, 3, 1])])
    assert filled["hole_count_mismatch_samples"] > 0
    assert filled["maximum_sampled_added_material_m2"] == pytest.approx(1)
