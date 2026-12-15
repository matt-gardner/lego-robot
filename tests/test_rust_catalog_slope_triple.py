"""Actual3048a: three roofs, inactive bound removed, no invented bar or stud."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import copy_source, repin, signed_moments


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3048a triple-roof controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3048a'],entries


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(actual_source[0],actual_source[1])


def independent_CAD():
    triangles = []
    interior = np.array([0,22,0])

    def face(points,sign):
        p = np.asarray(points,dtype=float)
        n = sum((np.cross(a,b) for a,b in zip(p,np.roll(p,-1,axis=0))),np.zeros(3))
        if n @ (p.mean(0)-interior) < 0:
            p = p[::-1]
        for i in range(1,len(p)-1):
            tri = p[[0,i,i+1]]
            triangles.append(tri if sign == 1 else tri[::-1])

    # Independent literal faces, no candidate clipping/hull/decoder or planes.
    outer = [
        [(-20,20,-10),(20,20,-10),(0,0,10)],
        [(0,0,10),(20,20,-10),(20,20,10)],
        [(-20,20,-10),(0,0,10),(-20,20,10)],
        [(-20,20,10),(0,0,10),(20,20,10),(20,24,10),(-20,24,10)],
        [(-20,20,-10),(20,20,-10),(20,24,-10),(-20,24,-10)],
        [(-20,20,-10),(-20,20,10),(-20,24,10),(-20,24,-10)],
        [(20,20,-10),(20,20,10),(20,24,10),(20,24,-10)],
        [(-20,24,-10),(20,24,-10),(20,24,10),(-20,24,10)]]
    cavity = [
        [(-16,20,-6),(16,20,-6),(4,8,6),(-4,8,6)],
        [(4,8,6),(16,20,-6),(16,20,6)],
        [(-16,20,-6),(-4,8,6),(-16,20,6)],
        [(-16,20,6),(-4,8,6),(4,8,6),(16,20,6),(16,24,6),(-16,24,6)],
        [(-16,20,-6),(16,20,-6),(16,24,-6),(-16,24,-6)],
        [(-16,20,-6),(-16,20,6),(-16,24,6),(-16,24,-6)],
        [(16,20,-6),(16,20,6),(16,24,6),(16,24,-6)],
        [(-16,24,-6),(16,24,-6),(16,24,6),(-16,24,6)]]
    for polygon in outer:
        face(polygon,1)
    for polygon in cavity:
        face(polygon,-1)
    return np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU


def test_original_three_roofs_hollow_bounds_and_independent_CAD_full_tensor(proof):
    assert len(proof['cells']) == 7
    assert proof['coverage']['source_triangles'] == 34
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
                              [[-.008,-.004,-.0096],[.008,.004,0]],rtol=0,atol=1e-18)
    witnesses = slope.labelled_material_probes(proof)
    assert witnesses['status'] == 'passed' and len(witnesses['probes']) == 18
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


def test_only_three_actual_ceiling_domains_remain_not_inactive_Y4_bound():
    patches = slope._ceiling_patches(slope.TRIPLE_ROOF_45_1X2_NO_BAR)
    assert len(patches) == 3
    assert {plane for plane,_ in patches} == {(-1,1,0,4),(1,1,0,4),(0,1,1,14)}


@pytest.mark.parametrize('change',[
    {'outer_polyhedron':{'bounds':((-20,0,-10),(20,24,10)),
        'planes':((-1,-1,0,0),(0,-1,-1,-10))}}, # one actual roof omitted
    {'outer_polyhedron':{'bounds':((-20,0,-10),(20,24,10)),
        'planes':((1,-1,0,0),(-1,-1,0,0))}}, # actual front roof omitted
    {'outer_polyhedron':{'bounds':((-20,0,-10),(20,24,10)),'planes':()}}, # filled box
    {'support_origins':((0,0),),'support_radii':(4,0)}, # absent bottom stud fabricated
    {'stud_origins':((0,0),)}, # absent top stud fabricated
    {'cavity_polyhedra':({'bounds':((-16,4,-6),(16,24,6)),
        'planes':((1,-1,0,-4),(-1,-1,0,-4),(0,-1,-1,-12))},)},
])
def test_no_invented_stud_bar_or_missing_roof_or_thinned_source_shell(actual_source,change):
    recipe = dict(slope.TRIPLE_ROOF_45_1X2_NO_BAR,**change)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing|volume|tensor|reference|escapes'):
        slope.prove_slope_source(actual_source[0],actual_source[1],recipe=recipe)


@pytest.mark.parametrize('path',['source/ldraw/parts/3048a.dat','source/ldraw/p/triangle.dat'])
def test_root_BFC_lines_and_triangle_descendant_remain_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source[:2])
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_actual_barred3048b_never_inherits_bar_free3048a_geometry(actual_source):
    root,_,entries = actual_source
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed|unexplained|missing|volume|tensor|reference'):
        slope.prove_slope_source(root,entries['3048b'],recipe=slope.TRIPLE_ROOF_45_1X2_NO_BAR)


def test_manifest_declares_no_features_and_true_active_three_roof_contract(actual_source):
    part = slope.convert_hollow_prism_source(actual_source[0],actual_source[1])
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    contract = part['validation']['source_geometric_contract']
    assert contract['support_origins_xz_ldu'] == contract['stud_origins_xz_ldu'] == []
    assert len(contract['ceiling_patches_ldu']) == 3
    assert part['provenance']['canonical_xml_used'] is False
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
