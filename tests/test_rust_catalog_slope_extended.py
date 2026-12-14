"""Distinct actual slopes: two annular supports versus genuinely no support."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import prove_source_faces, validate_exact_sections
from test_rust_catalog_slope import (ATTACHMENTS, copy_source, independent_CAD,
    repin, signed_moments)


@pytest.fixture(scope='module',params=['3038','3040a'])
def actual_source(request):
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original 3038/3040a controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']==request.param)
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def test_original_body_complete_source_independent_CAD_mass_COM_tensor_and_bounds(actual_source,proof):
    part = actual_source[1]['part_id']
    if part == '3038':
        cad = independent_CAD(30,(8,6),(-20,0,20),(-10,10))
        cells,triangles,width = 41,556,.012
    else:
        cad = independent_CAD(10,(4,0),(0,),())
        cells,triangles,width = 7,84,.004
    assert len(proof['cells']) == cells
    assert proof['coverage']['source_triangles'] == triangles
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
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
                              [[-width,-.012,-.0096],[width,.004,.0016]],rtol=0,atol=1e-18)
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    if part == '3038':
        assert any('CC BY 2.0' in credit for node in proof['source_graph']['dependencies'] for credit in node['credits'])


def test_actual_support_population_cannot_be_omitted_or_borrowed(actual_source,proof):
    if actual_source[1]['part_id'] == '3038':
        candidate = proof['cells'][:6]+proof['cells'][22:]
    else:
        candidate = slope.proposed_slope_cells(slope.source_profile(actual_source[0]),slope.SOLID_SUPPORT_2X1)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
        prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


def test_pinned_direct_root_lines_or_subpart_cannot_gain_unproved_geometry(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source)
    path = ('source/ldraw/parts/s/3038s01.dat' if entry['part_id']=='3038' else entry['source']['path'])
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 100 100 100\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)
