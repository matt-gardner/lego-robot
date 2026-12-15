"""Independent exact CAD/mutation controls for the bounded hollow-prism core."""
from fractions import Fraction as F

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101.rust_catalog_prism import (ExactCell, bounded_halfspace_cell, convex_prism, disjoint_hollow_prism,
    disjoint_hollow_prism_voids, disjoint_hollow_polyhedra,
    exact_surface_closure, polygon_area, polygon_difference, prove_source_faces,
    rational, validate_exact_sections)


def box(low=(0, 0, 0), high=(2, 3, 4)):
    x, y, z = low
    X, Y, Z = high
    return convex_prism([(y,z), (Y,z), (Y,Z), (y,Z)], x, X)


def triangles(cells):
    return [tuple((face[0], face[i], face[i+1])) for cell in cells for face in cell.faces
            for i in range(1,len(face)-1)]


def test_exact_clip_and_disjoint_difference_analytic_volume():
    whole = box()
    assert whole.volume == 24
    slope = whole.clip((0,1,1,4))
    assert slope.volume == 15
    cutout = box((F(1,2),1,0),(F(3,2),2,3))
    parts = slope.subtract(cutout)
    removed = slope.intersect(cutout)
    assert sum(c.volume for c in parts)+removed.volume == slope.volume
    for i, a in enumerate(parts):
        a.validate()
        for b in parts[:i]:
            assert a.intersect(b) is None


def test_no_decimal_snap_and_no_float_reinterpretation():
    whole = box()
    tiny = F('0.0000000000000000000000000000000001')
    clipped = whole.clip((1,0,0,F(2)-tiny))
    assert whole.volume-clipped.volume == 12*tiny
    with pytest.raises(rc.UnsupportedPart,match='raw decimal'):
        rational(0.1)
    with pytest.raises(rc.UnsupportedPart,match='raw decimal'):
        convex_prism([(0,0),(1.0,0),(1,1),(0,1)],0,1)


def test_closed_manifold_convexity_and_axis_rejection():
    whole = box()
    with pytest.raises(rc.UnsupportedPart,match='closed'):
        ExactCell(whole.faces[:-1]).validate()
    with pytest.raises(rc.UnsupportedPart,match='closed'):
        ExactCell((tuple(reversed(whole.faces[0])),*whole.faces[1:])).validate()
    with pytest.raises(rc.UnsupportedPart,match='strictly convex'):
        convex_prism([(0,0),(2,0),(1,1),(2,2),(0,2)],0,1)
    for axis in (0,1,2):
        assert convex_prism([(0,0),(3,0),(3,4),(0,4)],0,2,axis=axis).volume == 24


def test_exact_planar_coverage_rejects_missing_shifted_extra_and_decimal_gap():
    whole = box()
    faces = triangles([whole])
    assert prove_source_faces([whole], faces)['status'] == 'passed'
    with pytest.raises(rc.UnsupportedPart,match='missing'):
        prove_source_faces([whole], faces[:-1])
    for delta in (F(1), F('1e-40')):
        moved = list(faces)
        moved[-1] = tuple(tuple(p[i]+(delta if i == 0 else 0) for i in range(3)) for p in moved[-1])
        with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
            prove_source_faces([whole], moved)
    extra = ((F(0),F(1),F(1)),(F(2),F(1),F(1)),(F(0),F(2),F(1)))
    with pytest.raises(rc.UnsupportedPart,match='unexplained'):
        prove_source_faces([whole],[*faces,extra])


def test_polygon_partition_exact_no_area_waiver():
    a = tuple((F(x),F(y)) for x,y in [(0,0),(2,0),(2,2),(0,2)])
    b = tuple((F(x),F(y)) for x,y in [(1,1),(3,1),(3,3),(1,3)])
    pieces = polygon_difference(a,b)
    assert sum(abs(polygon_area(p)) for p in pieces) == 3


def test_hollow_slope_air_material_bounds_mass_COM_full_tensor():
    # Independent CAD: triangular-roof outer prism minus the smaller open
    # cavity. Signed tetrahedral boundary integration is checked independently
    # against the candidate's disjoint-cell hull integration below.
    outer = convex_prism([(0,-10),(20,-30),(24,-30),(24,10),(0,10)],-10,10)
    cavity = convex_prism([(4,-10),(20,-26),(24,-26),(24,6),(4,6)],-6,6)
    cells = disjoint_hollow_prism(outer,cavity)
    assert outer.volume == 15200
    assert cavity.volume == 6144
    assert sum(c.volume for c in cells) == 9056
    for i,a in enumerate(cells):
        for b in cells[:i]:
            assert a.intersect(b) is None
    shapes = [c.si_shape() for c in cells]
    result = rc.nominal_solid_inertial(shapes,density_kg_m3=1050)
    assert result['solid_volume_m3'] == pytest.approx(9056/2500**3,rel=1e-12)
    # Independent signed tetrahedron integrals over unpartitioned CAD shells.
    volume, first, second = 0.,np.zeros(3),np.zeros((3,3))
    frame = np.array([[1,0,0],[0,0,1],[0,-1,0]])/2500
    for sign, body in [(1,outer),(-1,cavity)]:
        for tri in triangles([body]):
            p = np.array(tri,dtype=float) @ frame.T
            v = sign*np.linalg.det(p)/6
            total = p.sum(0)
            volume += v
            first += v*total/4
            second += v*(p.T @ p+np.outer(total,total))/20
    center = first/volume
    covariance = second/volume-np.outer(center,center)
    tensor = 1050*volume*(np.trace(covariance)*np.eye(3)-covariance)
    np.testing.assert_allclose(result['center_of_mass_m'],center,atol=1e-15)
    axes = rc.rotation(result['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(result['diagonal_kg_m2']) @ axes.T,tensor,rtol=1e-12,atol=1e-20)
    probes = [((0,10,0),False),((8,10,0),True),((0,2,0),True),((0,12,-20),True),((0,20,-20),False)]
    for point, expected in probes:
        assert any(all(sum(p[i]*point[i] for i in range(3)) <= p[3] for p in cell.planes) for cell in cells) == expected


def test_exact_sections_detect_real_decimal_gap_and_missing_material_without_float_union():
    whole = box()
    source = triangles([whole])
    left = box((0,0,0),(1,3,4))
    right = box((1,0,0),(2,3,4))
    assert validate_exact_sections([left,right],source)['status'] == 'passed_sampled'
    delta = F('1e-40')
    gapped = box((1+delta,0,0),(2,3,4))
    result = validate_exact_sections([left,gapped],source)
    assert result['status'] == 'failed'
    assert result['axes']['Y']['status'] == 'failed'
    assert result['axes']['Z']['status'] == 'failed'
    assert validate_exact_sections([left],source)['status'] == 'failed'


def test_exact_reference_closure_rejects_missing_and_reversed_triangle():
    surface = triangles([box()])
    assert exact_surface_closure(surface)['status'] == 'passed'
    for variant in (surface[:-1],[*surface[:-1],tuple(reversed(surface[-1]))]):
        with pytest.raises(rc.UnsupportedPart,match='closed'):
            exact_surface_closure(variant)


def test_exact_AABB_precheck_keeps_subdecimal_overlap_and_real_gap():
    tiny = F('1e-40')
    square = tuple((F(x),F(y)) for x,y in [(0,0),(1,0),(1,1),(0,1)])
    for start,expected_area in ((1-tiny,1-tiny),(1+tiny,F(1))):
        clip = ((start,F(0)),(F(2),F(0)),(F(2),F(1)),(start,F(1)))
        assert sum(abs(polygon_area(p)) for p in polygon_difference(square,clip)) == expected_area


def test_named_plane_does_not_authorize_unrelated_interior_source_sheet():
    whole = box()
    cells = [box((0,0,0),(1,3,4)),box((1,0,0),(2,3,4))]
    extra = ((F(1),F(3,2),F(3,2)),(F(1),F(2),F(3,2)),(F(1),F(3,2),F(2)))
    source = [*triangles([whole]),extra]
    plane = (1,0,0,1)
    wrong = tuple((F(y),F(z)) for y,z in [(0,0),(1,0),(1,1),(0,1)])
    with pytest.raises(rc.UnsupportedPart,match='unexplained'):
        prove_source_faces(cells,source,attachment_planes=[plane],attachment_regions={plane:[wrong]})
    actual = tuple((F(y),F(z)) for y,z in [(1,1),(2,1),(2,2),(1,2)])
    report = prove_source_faces(cells,source,attachment_planes=[plane],attachment_regions={plane:[actual]})
    assert report['exact_material_attachment_footprints_checked'] is True


def test_disjoint_void_partition_preserves_real_reentrant_material():
    outer = box((0,0,0),(2,6,6))
    a = box((F(1,2),1,1),(F(3,2),5,4))
    b = box((F(1,2),3,4),(F(3,2),5,5))
    cells = disjoint_hollow_prism_voids(outer,[a,b])
    assert sum(c.volume for c in cells) == 58
    for point,expected in [((1,2,F(9,2)),True),((1,4,F(9,2)),False),((1,2,2),False)]:
        assert any(all(sum(p[i]*point[i] for i in range(3)) <= p[3] for p in c.planes) for c in cells) == expected
    for i,c in enumerate(cells):
        c.validate()
        assert all(c.intersect(prior) is None for prior in cells[:i])
    overlap = box((F(1,2),3,3),(F(3,2),5,5))
    with pytest.raises(rc.UnsupportedPart,match='overlap'):
        disjoint_hollow_prism_voids(outer,[a,overlap])
    with pytest.raises(rc.UnsupportedPart,match='escapes'):
        disjoint_hollow_prism_voids(outer,[a,box((0,0,0),(3,1,1))])
    with pytest.raises(rc.UnsupportedPart,match='support escapes'):
        disjoint_hollow_prism_voids(outer,[a,b],[box((0,0,0),(1,1,1))])


def test_exact3D_corner_roof_halfspaces_are_not_a_filled_box_or_1D_profile():
    # Analytic integral: box[0,2]x[0,3]x[0,2], with source Y>=max(X,Z).
    # V=12-integral(max(X,Z))=20/3; centroid=(.9,2.1,.9) in source units.
    cell = bounded_halfspace_cell(((0,0,0),(2,3,2)),((1,-1,0,0),(0,-1,1,0)))
    assert cell.volume == F(20,3)
    cell.validate()
    inertial = rc.nominal_solid_inertial([cell.si_shape()])
    np.testing.assert_allclose(inertial['center_of_mass_m'],np.array([.9,.9,-2.1])/2500,atol=1e-15)
    assert inertial['solid_volume_m3'] == pytest.approx(float(F(20,3)/2500**3),rel=1e-12)
    assert any(p[0] and p[1] for p in cell.planes) and any(p[1] and p[2] for p in cell.planes)
    with pytest.raises(rc.UnsupportedPart,match='empty'):
        bounded_halfspace_cell(((0,0,0),(2,3,2)),((0,1,0,-1),))
    with pytest.raises(rc.UnsupportedPart,match='raw decimal'):
        bounded_halfspace_cell(((0.,0,0),(2,3,2)))


def test_disjoint_nonconvex_outer_union_retains_air_not_its_hull():
    a = box((0,0,0),(2,2,4))
    b = box((0,2,0),(2,4,2))
    va = box((F(1,2),F(1,2),0),(F(3,2),F(3,2),F(7,2)))
    vb = box((F(1,2),F(3,2),0),(F(3,2),F(7,2),F(3,2)))
    cells = disjoint_hollow_polyhedra([a,b],[va,vb])
    assert sum(c.volume for c in cells) == F(35,2)
    for point,expected in [((1,3,3),False),((1,3,1),False),((F(9,5),3,1),True)]:
        assert any(all(sum(p[i]*point[i] for i in range(3)) <= p[3] for p in c.planes) for c in cells) == expected
    with pytest.raises(rc.UnsupportedPart,match='outer partition overlaps'):
        disjoint_hollow_polyhedra([a,a],[va])
    with pytest.raises(rc.UnsupportedPart,match='escapes'):
        disjoint_hollow_polyhedra([a,b],[box((F(1,2),3,3),(F(3,2),4,4))])


def test_clipped_supports_and_no_filled_bore():
    outer = box((0,0,0),(10,10,10))
    cavity = box((1,1,0),(9,9,8))
    support = box((4,4,0),(6,6,9))
    cells = disjoint_hollow_prism(outer,cavity,[support])
    assert sum(c.volume for c in cells) == 1000-512+32
    with pytest.raises(rc.UnsupportedPart,match='overlap'):
        disjoint_hollow_prism(outer,cavity,[support,support])
    with pytest.raises(rc.UnsupportedPart,match='escapes'):
        disjoint_hollow_prism(outer,cavity,[box((4,4,0),(6,6,11))])
    bore = box((F('4.5'),F('4.5'),0),(F('5.5'),F('5.5'),9))
    annulus = support.subtract(bore)
    cells = disjoint_hollow_prism(outer,cavity,annulus)
    assert sum(c.volume for c in cells) == 1000-512+24
