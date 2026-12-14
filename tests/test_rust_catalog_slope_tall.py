"""Actual3678a: full48LDU height, unequal literal slopes, no fabricated tube."""
from fractions import Fraction as F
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
        pytest.skip('set RUST_CATALOG_SOURCE for original3678a tall-body controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3678a'],entries


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source[:2])


def compare_CAD(proof):
    # Literal independently enumerated closed outer and cavity polygon lofts,
    # neither source decoder nor candidate halfspaces/cells. Note the INNER
    # 40/18 slope is NOT parallel to OUTER44/20 or fitted to nominal65degrees.
    cad = independent_CAD(20,(0,0),(-10,10),(),
        outer_profile=[(0,-10),(44,-30),(48,-30),(48,10),(0,10)],
        cavity_profile=[(4,-8),(44,-26),(48,-26),(48,6),(4,6)])
    expected = signed_moments(cad)
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(proof['bounds_m'],[[-.008,-.012,-.0192],[.008,.004,.0016]],rtol=0,atol=1e-18)
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    assert slope.labelled_material_probes(proof)['status'] == 'passed'


def test_original_tall_unequal_roofs_no_tube_independent_CAD_mass_COM_fulltensor(proof):
    assert len(proof['cells']) == 8
    assert proof['coverage']['source_triangles'] == 132
    assert len(slope.labelled_material_probes(proof)['probes']) == 16
    compare_CAD(proof)


@pytest.mark.parametrize('change',[
    {'cavity_profiles':(((4,-8),(F('43.6'),-26),(48,-26),(48,6),(4,6)),)}, # false parallel inner slope
    {'outer_profile':((0,-10),(F('42.89013841019117'),-30),(48,-30),(48,10),(0,10))}, # idealized65angle
    {'cavity_profiles':(((4,-8),(44+F('1e-40'),-26),(48,-26),(48,6),(4,6)),)},
    {'outer_profile':((0,-10),(44,-30),(47,-30),(47,10),(0,10))}, # shortened full bounds
    {'support_origins':((0,-10),),'support_radii':(8,6)}, # absent tube invented
    {'stud_centres':(0,)}, # actual two studs replaced by one
])
def test_no_parallelized_idealized_shifted_shortened_or_feature_borrowed_body(actual_source,change):
    recipe = dict(slope.NO_SUPPORT_65_2X2_TALL,**change)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source[:2],recipe=recipe)


@pytest.mark.parametrize('path',['source/ldraw/parts/3678a.dat','source/ldraw/parts/s/3678as01.dat'])
def test_complete_root_subpart_lines_and_source_affines_remain_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source[:2])
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_shadowed_stud_descendant_rejects(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source[:2])
    shadow = tmp_path/'source/ldraw/parts/stud.dat'
    shadow.write_text((tmp_path/'source/ldraw/p/stud.dat').read_text())
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_actual_print_own_original_source_CAD_appearance_no_runtime_inheritance(actual_source):
    root,_,entries = actual_source
    proof = slope.prove_slope_source(root,entries['3678ap01'])
    assert proof['coverage']['source_triangles'] == 198
    assert set(proof['source_colours_ldraw']) == {'16','4','7'}
    compare_CAD(proof)
    part = slope.convert_hollow_prism_source(root,entries['3678ap01'])
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    assert len(part['appearance']['surface_triangles_m']) == 198
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'


def test_manifest_true_tall_bounds_roof_contract_and_no_support(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source[:2])
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    contract = part['validation']['source_geometric_contract']
    assert contract['support_origins_xz_ldu'] == []
    assert contract['stud_origins_xz_ldu'] == [[-10,0],[10,0]]
    assert contract['ceiling_segments_ldu'] == [[-26,-8,[0,9,20,-124]],[-8,6,[0,1,0,4]]]
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
