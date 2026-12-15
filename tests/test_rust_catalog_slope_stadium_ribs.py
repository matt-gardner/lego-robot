"""Actual3044b Z-stadium and BOTH horizontal roof-clipped ribs, no caps/gaps."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import copy_source, independent_CAD as shell_CAD, repin, signed_moments


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3044b stadium-and-both-ribs controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3044b')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def independent_CAD():
    triangles = []
    # Manually enumerated POSITIVE-Z half of the source-faceted stadium,
    # including the true straight bridge's ridge cut. No decoder/candidate
    # profile, clipping, hull or positive-component helper feeds this CAD.
    half = [(-1.5,0),(1.5,0),(1.5,2.5),(1.38585,3.07405),(1.06065,3.56065),
            (.57405,3.88585),(0,4),(-.57405,3.88585),(-1.06065,3.56065),
            (-1.38585,3.07405),(-1.5,2.5)]

    def loft(profile,end):
        top = np.asarray([(x,4+abs(z),z) for x,z in profile],float)
        bottom = np.asarray([(x,end,z) for x,z in profile],float)
        center = np.vstack([top,bottom]).mean(0)
        faces = [top,bottom]
        faces += [np.array([a,b,d,c]) for a,b,c,d in
                  zip(top,np.roll(top,-1,axis=0),bottom,np.roll(bottom,-1,axis=0))]
        for face in faces:
            normal = sum((np.cross(a,b) for a,b in zip(face,np.roll(face,-1,axis=0))),np.zeros(3))
            if normal @ (face.mean(0)-center) < 0:
                face = face[::-1]
            for i in range(1,len(face)-1):
                triangles.append(face[[0,i,i+1]])

    for zsign in (-1,1):
        loft([(x,zsign*z) for x,z in half],24)
        # Explicit rib operands touch, never overlap, the real bar side and
        # cavity wall. Their top follows the roof, not a fictional flatY5cap.
        for low,high in ((-6,-1.5),(1.5,6)):
            loft([(low,0),(high,0),(high,zsign),(low,zsign)],19)
    shell = shell_CAD(10,(0,0),(),(),
        outer_profile=[(0,0),(20,-20),(24,-20),(24,20),(20,20)],
        cavity_profile=[(4,0),(20,-16),(24,-16),(24,16),(20,16)])
    return np.concatenate([shell,np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU])


def test_original_stadium_and_two_ribs_independent_CAD_mass_COM_fulltensor_and_bounds(proof):
    assert len(proof['cells']) == 30
    assert proof['coverage']['source_triangles'] == 130
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD())
    source = signed_moments(proof['reference_triangles_m'])
    assert source[0] == pytest.approx(expected[0],rel=1e-12)
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(source[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(proof['bounds_m'],[[-.004,-.008,-.0096],[.004,.008,0]],rtol=0,atol=1e-18)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert len(slope.labelled_material_probes(proof)['probes']) == 20
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    for i,cell in enumerate(proof['cells']):
        assert all(cell.intersect(prior) is None for prior in proof['cells'][:i])


@pytest.mark.parametrize('change',[
    {'rib_sides':(-1,)},{'rib_sides':(1,)},{'rib_sides':()},
    {'rib_bottom':18},{'rib_blank_top':5}, # missing real material aboveY5
    {'rib_outer_x':5},{'rib_half_z':F('.9')},
    {'radius':F('1.4')},{'half_bridge':F('2.4')},{'bottom':23},
    {'half_bridge':F('2.5000000000000000000000000000000000000001')},
])
def test_no_omitted_rib_flat_cap_short_end_wrong_facets_or_decimal_shift(actual_source,change):
    recipe = dict(slope.DOUBLE_ROOF_45_2X1_BAR_RIBS,
                  bar_ribs=dict(slope.DOUBLE_ROOF_45_2X1_BAR_RIBS['bar_ribs'],**change))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source,recipe=recipe)


def test_ribs_without_bar_and_bar_without_ribs_cannot_explain_actual_source(actual_source,monkeypatch):
    original = slope._bar_rib_components
    for keep in ((0,),(1,2)):
        monkeypatch.setattr(slope,'_bar_rib_components',lambda profile,recipe:tuple(original(profile,recipe)[i] for i in keep))
        with pytest.raises(rc.UnsupportedPart):
            slope.prove_slope_source(*actual_source)


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3044b.dat','source/ldraw/parts/s/3044bs01.dat',
    'source/ldraw/p/rect3.dat','source/ldraw/p/rect2p.dat','source/ldraw/p/box3u2p.dat',
])
def test_new_actual_source_and_roof_rib_descendants_remain_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_shadowed_rib_primitive_rejects(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source)
    shadow = tmp_path/'source/ldraw/parts/box3u2p.dat'
    shadow.write_text((tmp_path/'source/ldraw/p/box3u2p.dat').read_text())
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


@pytest.mark.parametrize('shape',['idealized_radial_decimal','filled_rectangle'])
def test_source_facets_cannot_be_rounded_or_filled(actual_source,monkeypatch,shape):
    original = slope._bar_rib_components
    def changed(profile,recipe):
        if shape == 'filled_rectangle':
            profile = ((F(-1),F(-1)),(F(1),F(-1)),(F(1),F(1)),(F(-1),F(1)))
        else:
            profile = tuple(tuple(F('0.7071067811865476')*(1 if v > 0 else -1)
                                  if abs(v) == F('.7071') else v for v in point) for point in profile)
        return original(profile,recipe)
    monkeypatch.setattr(slope,'_bar_rib_components',changed)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source)


def test_non_equivalent_raw_affine_shift_rejects_even_with_explicit_source_repin(tmp_path,actual_source,monkeypatch):
    entry = copy_source(tmp_path,actual_source)
    radial = Path('source/ldraw/p/4-4edge.dat')
    (tmp_path/radial).write_bytes((actual_source[0]/radial).read_bytes())
    path = 'source/ldraw/parts/s/3044bs01.dat'
    file = tmp_path/path
    old = '1 16 -3.75 5 0 2.25 0 0 0 14 0 0 0 -1 box3u2p.dat'
    new = old.replace('-3.75 5','-3.7500000000000000000000000000000000000001 5')
    assert file.read_text().count(old) == 1
    file.write_text(file.read_text().replace(old,new))
    repin(entry,path,tmp_path)
    monkeypatch.setitem(slope.RECIPE_PINS,path,rc.digest(file))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(tmp_path,entry)


def test_manifest_true_rib_population_original_appearance_and_no_inherited_native(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    assert part['validation']['source_geometric_contract']['positive_internal_features'] == [
        'literal_source_faceted_stadium_bar','both_roof_clipped_horizontal_ribs']
    assert len(part['appearance']['surface_triangles_m']) == 130
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
