"""Actual3298: a reentrant front ledge and two differently clipped real bores."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import prove_source_faces, validate_exact_sections
from test_rust_catalog_slope import PROFILE, copy_source, repin, signed_moments

ATTACHMENTS = [(0,1,0,0),(0,1,0,4),(0,2,1,-2),(0,1,0,20)]


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3298 source controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3298')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def independent_CAD(width=20,columns=(0,),stud_centres=(-10,10)):
    """Signed analytic boundary of explicit NONconvex cavity, not void cells.

    Source coordinates are hand enumerated separately from both the source
    decoder and candidate partition. Oriented fans integrate a concave planar
    polygon as a signed chain; no convex hull fills/erases the reentrant ledge.
    """
    triangles = []

    def face(points,sign):
        p = np.asarray(points,dtype=float)
        for i in range(1,len(p)-1):
            tri = p[[0,i,i+1]]
            triangles.append(tri if sign == 1 else tri[::-1])

    def prism_x(profile,extent,sign):
        low = [(-extent,y,z) for y,z in profile]
        high = [(extent,y,z) for y,z in profile]
        face(low[::-1],sign)
        face(high,sign)
        for i in range(len(profile)):
            j = (i+1)%len(profile)
            face([low[i],low[j],high[j],high[i]],sign)

    prism_x([(0,-10),(20,-50),(24,-50),(24,10),(0,10)],width,1)
    # The y20 front shelf is REAL. Its concave corner must remain distinct
    # from both a hulled cavity and an unbounded extension of the roof slope.
    prism_x([(4,-10),(20,-42),(20,-46),(24,-46),(24,6),(4,6)],width-4,-1)
    profile = [(float(F(x)),float(F(z))) for x,z in PROFILE]

    def loft(bottom,top,sign):
        p = np.array([*bottom,*top])
        n,center = len(bottom),p.mean(0)
        faces = [list(range(n)),list(range(n,2*n))]
        faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        for indices in faces:
            polygon = p[indices]
            normal = sum((np.cross(a,b) for a,b in zip(polygon,np.roll(polygon,-1,axis=0))),np.zeros(3))
            if normal @ (polygon.mean(0)-center) < 0:
                polygon = polygon[::-1]
            face(polygon,sign)

    for center in columns:
        for z0 in (-10,-30):
            for radius,sign in ((8,1),(6,-1)):
                for half in (profile[:9],profile[8:]+profile[:1]):
                    bottom = [(radius*x+center,max(4,-1-(radius*z+z0)/2),radius*z+z0) for x,z in half]
                    top = [(radius*x+center,24,radius*z+z0) for x,z in half]
                    loft(bottom,top,sign)
    for center in stud_centres:
        loft([(6*x+center,-4,6*z) for x,z in profile],[(6*x+center,0,6*z) for x,z in profile],1)
    return np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU


def test_nominal33_body_actual_source_roof_front_ledge_CAD_full_tensor_and_closure(proof):
    assert len(proof['cells']) == 42
    assert proof['coverage']['source_triangles'] == 512
    assert proof['coverage']['exact_material_attachment_footprints_checked'] is True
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
                              [[-.008,-.020,-.0096],[.008,.004,.0016]],rtol=0,atol=1e-18)
    probes = slope.labelled_material_probes(proof)
    assert probes['status'] == 'passed' and len(probes['probes']) == 24
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


@pytest.mark.parametrize('change',[
    {'cavity_profiles':(((4,-10),(20,-46),(24,-46),(24,6),(4,6)),)}, # hulled void erases shelf
    {'cavity_profiles':(((4,-10),(22,-46),(24,-46),(24,6),(4,6)),)}, # continued slope fills real void
    {'support_origins':((0,-10),)}, # source second tube omitted
    {'support_radii':(8,0)}, # source bores filled
    {'support_radii':(8,5)}, # source bores narrowed
])
def test_no_hulled_cavity_omitted_ledge_support_or_changed_bore(actual_source,proof,change):
    recipe = dict(slope.ANNULAR_SUPPORT_33_3X2,**change)
    candidate = slope.proposed_slope_cells(slope.source_profile(actual_source[0]),recipe)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
        prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


@pytest.mark.parametrize('path',[
    'source/ldraw/p/stud4s.dat','source/ldraw/p/4-4cyls.dat',
    'source/ldraw/p/box2-5.dat','source/ldraw/p/box2-7.dat'])
def test_every_new_sloped_bore_and_ledge_descendant_remains_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n3 16 0 0 0 1 0 0 0 1 0\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_actual3298_manifest_records_two_voids_and_real_attachment_contract(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    contract = part['validation']['source_geometric_contract']
    assert contract['void_partition_components'] == 2
    assert contract['void_partition_rule'] == 'disjoint_convex_open_voids_never_a_cavity_hull'
    assert contract['support_origins_xz_ldu'] == [[0,-10],[0,-30]]
    assert contract['ceiling_segments_ldu'] == [[-46,-42,[0,1,0,20]],[-42,-10,[0,2,1,-2]],[-10,6,[0,1,0,4]]]
    assert part['material']['measured'] is False
    assert part['validation']['rust_dynamics']['status'] == 'not_run'


def test_all26_previous_slope_proofs_retain_exact_cells_and_inertials_if_requested(actual_source):
    value = os.environ.get('RUST_CATALOG_SLOPE_COHORT')
    if not value:
        pytest.skip('set immutable existing slope cohort for26member regression-only replay')
    report_path = Path(value)/'bounded-cohort.json'
    assert rc.digest(report_path) == 'b985920711c9cd4b460474b409d0aa605eab18e19afd6dcc2a44f1e6730545ba'
    report = json.loads(report_path.read_text())
    root = actual_source[0]
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    assert report['proved_count'] == 26
    for row in report['proved_source_and_sampled_geometry']:
        identity = row['part_id']
        receipt_path = Path(report['receipt_pins'][identity]['path'])
        assert rc.digest(receipt_path) == report['receipt_pins'][identity]['sha256']
        receipt = json.loads(receipt_path.read_text())
        asset = receipt_path.parent.parent/receipt['asset']
        assert rc.digest(asset) == receipt['asset_sha256']
        previous = json.loads(asset.read_text())
        current = slope.prove_slope_source(root,entries[identity])
        assert current['coverage']['exact_material_attachment_footprints_checked'] is True
        assert current['shapes'] == previous['shapes']
        assert current['inertial'] == previous['inertial']
