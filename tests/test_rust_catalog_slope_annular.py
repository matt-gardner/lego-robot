"""Actual 3039 hollow-support body: no filled bore or inherited runtime pass."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import ExactCell, prove_source_faces, validate_exact_sections
from test_rust_catalog_slope import (ATTACHMENTS, independent_CAD, signed_moments,
    copy_source, repin)


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original 3039 annular-slope controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3039')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def test_original_annular_body_source_closed_CAD_mass_COM_full_tensor(proof):
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    assert proof['coverage']['source_triangles'] == 352
    assert len(proof['cells']) == 24
    cad = signed_moments(independent_CAD(20,(8,6),(-10,10)))
    actual = signed_moments(proof['reference_triangles_m'])
    candidate = proof['inertial']
    assert actual[0] == pytest.approx(cad[0],rel=1e-12)
    assert candidate['solid_volume_m3'] == pytest.approx(cad[0],rel=1e-12)
    np.testing.assert_allclose(actual[1],cad[1],atol=1e-15)
    np.testing.assert_allclose(candidate['center_of_mass_m'],cad[1],atol=1e-15)
    np.testing.assert_allclose(actual[2],cad[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(candidate['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(candidate['diagonal_kg_m2']) @ axes.T,cad[2],rtol=1e-11,atol=1e-20)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.008,-.012,-.0096],[.008,.004,.0016]],rtol=0,atol=1e-18)
    for i,a in enumerate(proof['cells']):
        a.validate()
        for b in proof['cells'][:i]:
            assert a.intersect(b) is None


@pytest.mark.parametrize('radii',[(8,0),(8,5),(8,7),(7,6),(9,6)])
def test_filled_narrowed_enlarged_or_thinned_source_bore_never_accepted(actual_source,proof,radii):
    profile = slope.source_profile(actual_source[0])
    recipe = dict(slope.ANNULAR_SUPPORT_2X2,support_radii=radii)
    candidate = slope.proposed_slope_cells(profile,recipe)
    with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
        prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


def test_missing_roof_end_sector_and_exact_decimal_attachment_shift_rejected(proof):
    cells = proof['cells']
    variants = [cells[1:],cells[:6]+cells[7:]]
    truncated = [cell.clip((0,1,0,23)) for cell in cells[6:-2]]
    variants.append([*cells[:6],*truncated,*cells[-2:]])
    delta = F('1e-40')
    shifted = [ExactCell(tuple(tuple((p[0],p[1]+delta,p[2]) for p in face) for face in c.faces)) for c in cells[6:-2]]
    variants.append([*cells[:6],*shifted,*cells[-2:]])
    for candidate in variants:
        with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
            prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


@pytest.mark.parametrize('path,old,new',[
    ('source/ldraw/p/stud4a.dat','0 BFC INVERTNEXT','0 BFC CERTIFY CCW'),
    ('source/ldraw/p/2-4chrd.dat','0 BFC CERTIFY CCW','0 BFC CERTIFY CW'),
    ('source/ldraw/p/2-4ndis.dat','0 BFC CERTIFY CCW','0 BFC CERTIFY CW'),
    ('source/ldraw/p/stug-1x2.dat','0 BFC CERTIFY CCW','0 BFC CERTIFY CW')])
def test_annular_source_ceiling_chords_bore_orientation_and_descendant_pins_fail_closed(tmp_path,actual_source,path,old,new):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    text = file.read_text()
    assert old in text
    file.write_text(text.replace(old,new,1))
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_annular_manifest_keeps_bore_ceiling_material_and_source_appearance(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    probes = part['validation']['material_probes']
    assert probes['status'] == 'passed' and len(probes['probes']) == 18
    by_name = {p['label']:p for p in probes['probes']}
    assert by_name['bore_core_air']['candidate_material'] is False
    assert by_name['bore_flat_ceiling_material']['candidate_material'] is True
    assert by_name['bore_sloped_ceiling_material']['candidate_material'] is True
    assert len(part['appearance']['surface_triangles_m']) == 352
    assert part['appearance']['surface_colours_ldraw'] == ['16']*352
    assert part['provenance']['canonical_xml_used'] is False
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
