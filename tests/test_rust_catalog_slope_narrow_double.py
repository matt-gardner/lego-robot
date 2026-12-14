"""Actual3044a narrow bare double roof, not3044b with its bar/ribs omitted."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import copy_source, independent_CAD, repin, signed_moments


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3044a own-source controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3044a'],entries


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source[:2])


def test_original_narrow_hollow_no_features_and_independent_CAD_full_tensor(proof):
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD(10,(0,0),(),(),
        outer_profile=[(0,0),(20,-20),(24,-20),(24,20),(20,20)],
        cavity_profile=[(4,0),(20,-16),(24,-16),(24,16),(20,16)]))
    actual = signed_moments(proof['reference_triangles_m'])
    np.testing.assert_allclose(actual[0],expected[0],rtol=1e-12,atol=0)
    np.testing.assert_allclose(actual[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(actual[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(proof['bounds_m'],[[-.004,-.008,-.0096],[.004,.008,0]],rtol=0,atol=1e-18)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


@pytest.mark.parametrize('change',[
    {'half_width':20}, # borrowing3043 body
    {'support_origins':((0,0),),'support_radii':(4,0)},
    {'stud_centres':(0,)},
    {'cavity_profiles':(((20,-16),(24,-16),(24,16),(20,16)),)},
    {'outer_profile':((0,0),(20,-20),(24,-20),(24,20),(0,20))},
])
def test_width_support_stud_and_either_actual_roof_cannot_be_borrowed_or_filled(actual_source,change):
    recipe = dict(slope.DOUBLE_ROOF_45_2X1_NO_SUPPORT,**change)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source[:2],recipe=recipe)


def test_root_lines_and_full_source_remain_pinned(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source[:2])
    path = entry['source']['path']
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_actual3044b_cannot_pass_as_bare3044a(actual_source):
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(actual_source[0],actual_source[2]['3044b'],recipe=slope.DOUBLE_ROOF_45_2X1_NO_SUPPORT)


def test_manifest_no_features_native_not_inherited(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source[:2])
    json.dumps(part,allow_nan=False)
    rc.validate_manifest(part)
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
    contract = part['validation']['source_geometric_contract']
    assert contract['support_origins_xz_ldu'] == contract['stud_origins_xz_ldu'] == []
