import numpy as np
import pytest

pytest.importorskip("manifold3d")
pytest.importorskip("shapely")

from so101.closed_solid_collision import (
    closed_union, compare_sections, convex_surface, fused_union, indexed_closed_mesh,
)


def box(low, high):
    return np.array([[x, y, z] for x in (low[0], high[0])
                     for y in (low[1], high[1]) for z in (low[2], high[2])], dtype=float)


def test_boolean_union_removes_internal_faces_without_losing_solid_volume():
    union = closed_union([box([0, 0, 0], [1, 1, 1]), box([0, 0, 1], [1, 1, 2])])
    assert union.volume() == pytest.approx(2)
    assert len(union.decompose()) == 1
    assert union.num_tri() < 24


def test_bounded_fusion_joins_numeric_cracks_but_not_real_gaps():
    cells = [box([0, 0, 0], [.001, .001, .001]),
             box([0, 0, .001 + 1e-7], [.001, .001, .002])]
    union, repair = fused_union(cells)
    assert len(union.decompose()) == 1
    assert repair["maximum_euclidean_displacement_m"] < 1e-7
    vertices, faces = indexed_closed_mesh(union)
    assert len(vertices) > 0 and len(faces) > 0
    cells[1][:, 2] += 4e-7
    separate, _ = fused_union(cells)
    assert len(separate.decompose()) == 2


def test_index_export_does_not_weld_distinct_sheets_touching_at_an_edge():
    union = closed_union([box([0, 0, 0], [1, 1, 1]), box([1, 1, 0], [2, 2, 1])])
    vertices, faces = indexed_closed_mesh(union)
    assert len(vertices) > len(np.unique(vertices, axis=0))
    assert len(faces) > 0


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
