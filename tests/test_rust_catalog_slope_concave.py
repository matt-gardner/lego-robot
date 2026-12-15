"""Actual3046: nonconvex outer/void, concave valley and all THREE real studs."""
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
        pytest.skip('set RUST_CATALOG_SOURCE for original3046 concave-roof controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3046')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def independent_CAD():
    """Independent NONconvex external boundaries, not two candidate half-cells.

    Explicit L-shaped flat roofs plus the two valley triangles describe the
    actual boundary. Tube lofts use three flat90deg sectors and two sloped45deg
    sectors of the source polygon; no outer/cavity hull, clipping or decoder.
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

    def boundary(inset,sign):
        x,X,z,Z,y = -10+inset,30-inset,-30+inset,10-inset,inset
        interior = np.array([10,18,-10])
        polygons = [
            [(x,y,z),(10,y,z),(10,y,Z),(x,y,Z)],
            [(10,y,-10),(X,y,-10),(X,y,Z),(10,y,Z)],
            [(10,y,-10),(10,y,z),(X,20,z)],
            [(10,y,-10),(X,20,z),(X,y,-10)],
            [(x,y,z),(x,y,Z),(x,24,Z),(x,24,z)],
            [(x,y,Z),(X,y,Z),(X,24,Z),(x,24,Z)],
            [(X,y,Z),(X,y,-10),(X,20,z),(X,24,z),(X,24,Z)],
            [(x,y,z),(10,y,z),(X,20,z),(X,24,z),(x,24,z)],
            [(x,24,z),(X,24,z),(X,24,Z),(x,24,Z)]]
        for polygon in polygons:
            face(polygon,interior,sign)

    boundary(0,1)
    boundary(4,-1)
    q = [(float(F(x)),float(F(z))) for x,z in PROFILE]

    def loft(bottom,top,sign):
        p = np.array([*bottom,*top])
        n,center = len(bottom),p.mean(0)
        faces = [list(range(n)),list(range(n,2*n))]
        faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        for indices in faces:
            face(p[indices],center,sign)

    sectors = [list(range(0,5)),list(range(4,9)),list(range(8,13)),[12,13,14],[14,15,0]]
    for indices in sectors:
        polygon = [(0.,0.)]+[q[i] for i in indices]
        for radius,sign in ((8,1),(6,-1)):
            bottom = [(10+radius*x,4+max(0,min(radius*x,-radius*z)),-10+radius*z) for x,z in polygon]
            top = [(10+radius*x,24,-10+radius*z) for x,z in polygon]
            loft(bottom,top,sign)
    for center,z0 in ((20,0),(0,0),(0,-20)):
        loft([(6*x+center,-4,6*z+z0) for x,z in q],[(6*x+center,0,6*z+z0) for x,z in q],1)
    return np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU


def test_original_nonconvex_boundary_valley_air_three_studs_and_independent_CAD(proof):
    assert len(proof['cells']) == 43
    assert proof['coverage']['source_triangles'] == 344
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD())
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.004,-.012,-.0096],[.012,.004,.0016]],rtol=0,atol=1e-18)
    witnesses = slope.labelled_material_probes(proof)
    assert witnesses['status'] == 'passed' and len(witnesses['probes']) == 28
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


@pytest.mark.parametrize('change',[
    {'outer_polyhedra':({'bounds':((-10,0,-30),(30,24,10)),'planes':()},)}, # filled box/hull material
    {'outer_polyhedra':({'bounds':((-10,0,-30),(30,24,10)),
                           'planes':((1,-1,0,10),(0,-1,-1,10))},)}, # false convex max-roof
    {'cavity_polyhedra':slope.CORNER_ROOF_45_2X2['cavity_polyhedra']},
    {'stud_origins':((20,0),(0,0))}, # third source stud omitted
    {'support_radii':(8,0)},
    {'support_radii':(8,5)},
    {'support_origins':((10,-10+F('1e-30')),)},
])
def test_nonconvex_outer_or_void_cannot_be_hulled_and_no_borrowed_or_missing_features(actual_source,change):
    recipe = dict(slope.CONCAVE_ROOF_45_2X2,**change)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing|volume|tensor|reference|escapes'):
        slope.prove_slope_source(*actual_source,recipe=recipe)


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3046.dat','source/ldraw/p/3-4edge.dat','source/ldraw/p/1-8edge.dat'])
def test_direct_root_and_every_new_line_only_edge_descendant_remain_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_manifest_declares_real_positive_void_partitions_and_all_stud_origins(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    json.dumps(part,allow_nan=False)
    rc.validate_manifest(part)
    contract = part['validation']['source_geometric_contract']
    assert contract['outer_partition_components'] == contract['void_partition_components'] == 2
    assert contract['stud_origins_xz_ldu'] == [[20,0],[0,0],[0,-20]]
    assert contract['ceiling_segments_ldu'] == []
    assert len(contract['ceiling_patches_ldu']) == 4
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['provenance']['canonical_xml_used'] is False
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
