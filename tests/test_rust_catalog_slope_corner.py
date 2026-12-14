"""Actual3045: genuine3D corner roofs and non-diagonal inertia, not a1D sweep."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import PROFILE, copy_source, repin, signed_moments


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3045 corner-roof controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3045')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def independent_CAD():
    """Explicit8-face outer/inner CAD boundaries plus three source-facet sectors.

    This contains no candidate clipping, max-domain generator, hull or decoder
    call. All source corner positions/face loops and radial vertices are
    independently enumerated; cell and reference tessellations differ.
    """
    triangles = []

    def face(points,interior,sign):
        p = np.asarray(points,dtype=float)
        n = sum((np.cross(a,b) for a,b in zip(p,np.roll(p,-1,axis=0))),np.zeros(3))
        if n @ (p.mean(0)-interior) < 0:
            p = p[::-1]
        for i in range(1,len(p)-1):
            tri = p[[0,i,i+1]]
            triangles.append(tri if sign == 1 else tri[::-1])

    def corner_boundary(inset,sign):
        x,X,z,Z,y = -10+inset,30-inset,-30+inset,10-inset,inset
        interior = np.array([10,18,-10])
        polygons = [
            [(x,y,Z),(10,y,Z),(10,y,-10),(x,y,-10)],
            [(10,y,-10),(10,y,Z),(X,20,Z),(X,20,z)],
            [(x,y,-10),(10,y,-10),(X,20,z),(x,20,z)],
            [(x,y,Z),(x,y,-10),(x,20,z),(x,24,z),(x,24,Z)],
            [(x,y,Z),(10,y,Z),(X,20,Z),(X,24,Z),(x,24,Z)],
            [(X,20,z),(X,20,Z),(X,24,Z),(X,24,z)],
            [(x,20,z),(X,20,z),(X,24,z),(x,24,z)],
            [(x,24,z),(X,24,z),(X,24,Z),(x,24,Z)]]
        for polygon in polygons:
            face(polygon,interior,sign)

    corner_boundary(0,1)
    corner_boundary(4,-1)
    q = [(float(F(x)),float(F(z))) for x,z in PROFILE]

    def loft(bottom,top,sign):
        p = np.array([*bottom,*top])
        n,center = len(bottom),p.mean(0)
        faces = [list(range(n)),list(range(n,2*n))]
        faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        for indices in faces:
            face(p[indices],center,sign)

    # Independent angular sectors: flat90deg quadrant, right135deg and
    # front135deg. These are actual source polygon vertices, never arcs.
    for indices in (list(range(4,9)),[14,15,0,1,2,3,4],list(range(8,15))):
        polygon = [(0.,0.)]+[q[i] for i in indices]
        for radius,sign in ((8,1),(6,-1)):
            bottom = [(10+radius*x,4+max(0,radius*x,-radius*z),-10+radius*z) for x,z in polygon]
            top = [(10+radius*x,24,-10+radius*z) for x,z in polygon]
            loft(bottom,top,sign)
    loft([(6*x,-4,6*z) for x,z in q],[(6*x,0,6*z) for x,z in q],1)
    return np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU


def test_original3D_roofs_bore_domains_bounds_and_independent_full_tensor(proof):
    assert len(proof['cells']) == 24
    assert proof['coverage']['source_triangles'] == 288
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD())
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    tensor = axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T
    np.testing.assert_allclose(tensor,expected[2],rtol=1e-11,atol=1e-20)
    assert all(abs(tensor[i,j]) > 1e-10 for i,j in ((0,1),(0,2),(1,2)))
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.004,-.012,-.0096],[.012,.004,.0016]],rtol=0,atol=1e-18)
    witnesses = slope.labelled_material_probes(proof)
    assert witnesses['status'] == 'passed' and len(witnesses['probes']) == 26
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


def test_contact_regions_are_derived_from3D_source_void_planes_not_Z_intervals():
    recipe = slope.CORNER_ROOF_45_2X2
    assert slope._ceiling_segments(recipe) == ()
    patches = slope._ceiling_patches(recipe)
    assert {plane for plane,_ in patches} == {(0,1,0,4),(-1,1,0,-6),(0,1,1,-6)}
    # A probe must be covered by exactly its maximum affine roof patch,
    # including a correct X-dependent region and a diagonal X+Z boundary.
    for point,expected in [((5,-5),(0,1,0,4)),((17,-10),(-1,1,0,-6)),((10,-17),(0,1,1,-6))]:
        matches = [plane for plane,domain in patches if all(a*point[0]+b*point[1] <= d for a,b,d in domain)]
        assert matches == [expected]


@pytest.mark.parametrize('change',[
    {'outer_polyhedron':{'bounds':((-10,0,-30),(30,24,10)),'planes':((1,-1,0,10),)}},
    {'outer_polyhedron':{'bounds':((-10,0,-30),(30,24,10)),'planes':((0,-1,-1,10),)}},
    {'support_radii':(8,0)},
    {'support_radii':(8,5)},
    {'support_origins':((10,-10+F('1e-30')),)},
    {'stud_centres':()},
])
def test_no_omitted_orthogonal_roof_filled_bore_shifted_support_or_missing_stud(actual_source,change):
    recipe = dict(slope.CORNER_ROOF_45_2X2,**change)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing|volume|tensor|reference'):
        slope.prove_slope_source(*actual_source,recipe=recipe)


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3045.dat','source/ldraw/p/1-8cyls.dat',
    'source/ldraw/p/1-4cyli.dat','source/ldraw/p/3-4cyli.dat',
    'source/ldraw/p/1-4edge.dat','source/ldraw/p/3-8edge.dat'])
def test_every_corner_descendant_including_lineonly_edges_is_hash_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_actualcorner_manifest_records3D_contact_domains_and_no_false1D_ceiling(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    json.dumps(part,allow_nan=False)
    rc.validate_manifest(part)
    contract = part['validation']['source_geometric_contract']
    assert contract['ceiling_segments_ldu'] == []
    assert len(contract['ceiling_patches_ldu']) == 3
    assert contract['support_origins_xz_ldu'] == [[10,-10]]
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['provenance']['canonical_xml_used'] is False
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
