"""Actual3297 six real annuli, four studs, nonconvex front ledge; no aliases."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import copy_source, repin, signed_moments
from test_rust_catalog_slope_33 import independent_CAD

ORIGINS = ((-20,-10),(0,-10),(20,-10),(-20,-30),(0,-30),(20,-30))


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3297 six-support controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3297')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def test_original_six_annuli_four_studs_ledge_independent_CAD_mass_COM_full_tensor(proof):
    assert len(proof['cells']) == 108
    assert proof['coverage']['source_triangles'] == 1312
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD(40,(-20,0,20),(-30,-10,10,30)))
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(proof['bounds_m'],[[-.016,-.020,-.0096],[.016,.004,.0016]],rtol=0,atol=1e-18)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert len(slope.labelled_material_probes(proof)['probes']) == 44
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


@pytest.mark.parametrize('omitted',ORIGINS)
def test_each_of_six_actual_supports_required_not_just_any_row(actual_source,omitted):
    recipe = dict(slope.ANNULAR_SUPPORT_33_3X4,support_origins=tuple(p for p in ORIGINS if p != omitted))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source,recipe=recipe)


@pytest.mark.parametrize('change',[
    {'half_width':20},
    {'support_radii':(8,0)},
    {'support_radii':(8,5)},
    {'support_origins':tuple((x,z+F('1e-40')) for x,z in ORIGINS)},
    {'cavity_profiles':(((4,-10),(20,-46),(24,-46),(24,6),(4,6)),)},
    {'stud_centres':(-10,10)},
])
def test_no_borrowed_width_filled_bores_shifted_rows_hulled_cavity_or_missing_studs(actual_source,change):
    recipe = dict(slope.ANNULAR_SUPPORT_33_3X4,**change)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source,recipe=recipe)


@pytest.mark.parametrize('path',['source/ldraw/parts/3297.dat','source/ldraw/parts/s/3297s01.dat'])
def test_complete_root_subpart_edge_affines_and_BFC_remain_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_source_subpart_shadow_rejects(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source)
    shadow = tmp_path/'source/ldraw/parts/stud4s.dat'
    shadow.write_text((tmp_path/'source/ldraw/p/stud4s.dat').read_text())
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_manifest_true_population_original_appearance_and_no_native_inheritance(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    contract = part['validation']['source_geometric_contract']
    assert contract['support_origins_xz_ldu'] == [list(p) for p in ORIGINS]
    assert contract['stud_origins_xz_ldu'] == [[-30,0],[-10,0],[10,0],[30,0]]
    assert contract['void_partition_components'] == 2
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert len(part['appearance']['surface_triangles_m']) == 1312
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
