"""Actual3043: opposing roofs, no top stud, and a real double-clipped bore."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import prove_source_faces, validate_exact_sections
from test_rust_catalog_slope import copy_source, independent_CAD, repin, signed_moments

ATTACHMENTS = [(0,1,1,4),(0,1,-1,4)]


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3043 double-roof controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3043')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def test_original_opposing_roofs_stud_free_bounds_source_closure_and_independent_CAD(proof):
    assert len(proof['cells']) == 22
    assert proof['coverage']['source_triangles'] == 220
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    assert proof['coverage']['exact_material_attachment_footprints_checked'] is True
    cad = independent_CAD(20,(8,6),(),(0,),
        outer_profile=[(0,0),(20,-20),(24,-20),(24,20),(20,20)],
        cavity_profile=[(4,0),(20,-16),(24,-16),(24,16),(20,16)],
        support_z=0,roof_height=lambda z:4+abs(z))
    expected = signed_moments(cad)
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.008,-.008,-.0096],[.008,.008,0]],rtol=0,atol=1e-18)
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    witnesses = slope.labelled_material_probes(proof)
    assert witnesses['status'] == 'passed' and len(witnesses['probes']) == 22
    assert not proof['recipe']['stud_centres']


@pytest.mark.parametrize('change',[
    {'stud_centres':(-10,10)}, # no source top studs may be fabricated
    {'support_radii':(8,0)}, # actual bore filled
    {'support_radii':(8,5)}, # actual bore narrowed
    {'support_origins':((0,F('1e-30')),)}, # no attachment snapping
    {'cavity_profiles':(((20,-16),(24,-16),(24,16),(20,16)),)}, # false flat ceiling
    {'outer_profile':((0,0),(20,-20),(24,-20),(24,20),(0,20))}, # one real roof omitted
])
def test_source_double_roof_cannot_be_filled_flattened_shifted_or_given_studs(actual_source,proof,change):
    recipe = dict(slope.DOUBLE_ROOF_45_2X2,**change)
    candidate = slope.proposed_slope_cells(slope.source_profile(actual_source[0]),recipe)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
        prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


@pytest.mark.parametrize('path',['source/ldraw/parts/3043.dat','source/ldraw/p/box4o4a.dat'])
def test_root_BFC_lines_and_openwall_descendant_remain_hash_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_all11_previous3298_proofs_retain_exact_cells_and_inertials_if_requested(actual_source):
    value = os.environ.get('RUST_CATALOG_SLOPE_3298_COHORT')
    if not value:
        pytest.skip('set immutable existing3298 cohort for11member regression-only replay')
    report_path = Path(value)/'bounded-cohort.json'
    assert rc.digest(report_path) == '226f95d2f1e5d1fa2933b77e7899c509a5a5ac0792d7e4fbe09468fe0cd33b59'
    report = json.loads(report_path.read_text())
    assert report['schema'] == 'rust-catalog-bounded-slope-cohort-v1' and report['proved_count'] == 11
    root = actual_source[0]
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    for row in report['proved_source_and_sampled_geometry']:
        identity = row['part_id']
        path = Path(report['receipt_pins'][identity]['path'])
        assert rc.digest(path) == report['receipt_pins'][identity]['sha256']
        receipt = json.loads(path.read_text())
        asset = path.parent.parent/receipt['asset']
        assert rc.digest(asset) == receipt['asset_sha256']
        previous = json.loads(asset.read_text())
        current = slope.prove_slope_source(root,entries[identity])
        assert current['shapes'] == previous['shapes']
        assert current['inertial'] == previous['inertial']


def test_double_roof_manifest_declares_no_borrowed_stud_and_keeps_real_contact_regions(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    json.dumps(part,allow_nan=False)
    rc.validate_manifest(part)
    contract = part['validation']['source_geometric_contract']
    assert contract['support_origins_xz_ldu'] == [[0,0]]
    assert contract['ceiling_segments_ldu'] == [[-16,0,[0,1,1,4]],[0,16,[0,1,-1,4]]]
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['provenance']['canonical_xml_used'] is False
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
