"""3048b original faceted bar AND triangular web: independently enumerated CAD."""
import json
import os
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import validate_exact_sections
from test_rust_catalog_slope import copy_source, repin, signed_moments
from test_rust_catalog_slope_triple import independent_CAD as shell_CAD


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3048b bar/web controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3048b']


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source)


def independent_CAD():
    # Independent literal source vertex enumeration. No producer profile,
    # clipping, halfspace decoder, proposed cells or candidate faces are used.
    profile = [(-4,0),(-3.88585,-.57405),(-3.56065,-1.06065),(-3.07405,-1.38585),
               (-2.5,-1.5),(2.5,-1.5),(3.07405,-1.38585),(3.56065,-1.06065),
               (3.88585,-.57405),(4,0),(3.88585,.57405),(3.56065,1.06065),
               (3.07405,1.38585),(2.5,1.5),(-2.5,1.5),(-3.07405,1.38585),
               (-3.56065,1.06065),(-3.88585,.57405)]
    triangles = []

    def closed(bottom,top,sign=1):
        bottom,top = np.asarray(bottom,float),np.asarray(top,float)
        center = np.vstack([bottom,top]).mean(0)
        faces = [bottom,top]
        faces += [np.array([a,b,d,c]) for a,b,c,d in
                  zip(bottom,np.roll(bottom,-1,axis=0),top,np.roll(top,-1,axis=0))]
        for face in faces:
            normal = sum((np.cross(a,b) for a,b in zip(face,np.roll(face,-1,axis=0))),np.zeros(3))
            if normal @ (face.mean(0)-center) < 0:
                face = face[::-1]
            for i in range(1,len(face)-1):
                tri = face[[0,i,i+1]]
                triangles.append(tri if sign == 1 else tri[::-1])

    # Bar, full web, then subtract their true overlapping rectangular wedge.
    closed([(x,14-z,z) for x,z in profile],[(x,24,z) for x,z in profile])
    web = [(8,6),(19,-5),(19,6)]
    closed([(-1,y,z) for y,z in web],[(1,y,z) for y,z in web])
    overlap = [(-1,-1.5),(1,-1.5),(1,1.5),(-1,1.5)]
    closed([(x,14-z,z) for x,z in overlap],[(x,19,z) for x,z in overlap],-1)
    features = np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU
    return np.concatenate([shell_CAD(),features])


def test_original_bar_web_exact_union_independent_CAD_mass_COM_full_tensor(proof):
    assert len(proof['cells']) == 31
    assert proof['coverage']['source_triangles'] == 120
    assert proof['closure']['status'] == proof['coverage']['status'] == 'passed'
    expected = signed_moments(independent_CAD())
    actual = signed_moments(proof['reference_triangles_m'])
    assert actual[0] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(actual[1],expected[1],atol=1e-15)
    np.testing.assert_allclose(actual[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    assert proof['inertial']['solid_volume_m3'] == pytest.approx(expected[0],rel=1e-12)
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    assert F(proof['source_moments']['volume_ldu3_exact']) == sum(c.volume for c in proof['cells'])
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    for i,cell in enumerate(proof['cells']):
        assert all(cell.intersect(prior) is None for prior in proof['cells'][:i])


@pytest.mark.parametrize('change',[
    {'half_bridge':F('2.4')}, {'radius':F('1.4')}, {'bottom':23},
    {'web_half_width':F('.9')}, {'web_profile':((8,6),(18,-4),(18,6))},
    {'web_profile':((9,5),(19,-5),(19,5))},
    {'web_profile':((8,6),(19,-4),(19,6))},
    {'half_bridge':F('2.5000000000000000000000000000000000000001')},
])
def test_missing_or_changed_real_web_bar_end_facets_contacts_or_decimal_reject(actual_source,change):
    recipe = dict(slope.TRIPLE_ROOF_45_1X2_BAR_WEB,
                  bar_web=dict(slope.TRIPLE_ROOF_45_1X2_BAR_WEB['bar_web'],**change))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source,recipe=recipe)


def test_bar_without_web_and_web_without_bar_cannot_inherit_source(proof,actual_source,monkeypatch):
    original = slope._bar_web_components
    for keep in (0,1):
        monkeypatch.setattr(slope,'_bar_web_components',lambda profile,recipe:(original(profile,recipe)[keep],))
        with pytest.raises(rc.UnsupportedPart):
            slope.prove_slope_source(*actual_source)


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3048b.dat','source/ldraw/p/2-4cyls.dat','source/ldraw/p/tri3u1.dat',
    'source/ldraw/p/recte3.dat','source/ldraw/p/box2-9p.dat','source/ldraw/p/rect1.dat',
])
def test_every_new_actual_descendant_including_line_only_stays_guarded(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


@pytest.mark.parametrize('shape',['idealized_radial_decimal','filled_rectangle'])
def test_idealized_circle_and_filled_capsule_cannot_replace_literal_facets(actual_source,monkeypatch,shape):
    original = slope._bar_web_components
    def changed(profile,recipe):
        if shape == 'filled_rectangle':
            profile = ((F(-1),F(-1)),(F(1),F(-1)),(F(1),F(1)),(F(-1),F(1)))
        else:
            profile = tuple(tuple(F('0.7071067811865476')*(1 if v > 0 else -1)
                                  if abs(v) == F('.7071') else v for v in point) for point in profile)
        return original(profile,recipe)
    monkeypatch.setattr(slope,'_bar_web_components',changed)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source)


def test_shadowed_feature_descendant_fails_before_surface_expansion(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source)
    shadow = tmp_path/'source/ldraw/parts/tri3u1.dat'
    shadow.write_text((tmp_path/'source/ldraw/p/tri3u1.dat').read_text())
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_line_only_header_and_unknown_records_remain_unrelaxed(tmp_path,actual_source,monkeypatch):
    entry = copy_source(tmp_path,actual_source)
    path = 'source/ldraw/p/recte3.dat'
    file = tmp_path/path
    assert file.read_text().startswith('0 Rectangle Empty with 3 Edges')
    file.write_text(file.read_text()+'\n0 !TEXMAP START\n')
    repin(entry,path,tmp_path)
    monkeypatch.setitem(slope.RECIPE_PINS,path,rc.digest(file))
    with pytest.raises(rc.UnsupportedPart,match='appearance directive'):
        slope.prove_slope_source(tmp_path,entry)
    file.write_text(file.read_text().replace('0 !TEXMAP START','6 16 0 0 0'))
    repin(entry,path,tmp_path)
    monkeypatch.setitem(slope.RECIPE_PINS,path,rc.digest(file))
    with pytest.raises(rc.UnsupportedPart,match='unknown slope source record'):
        slope.prove_slope_source(tmp_path,entry)


def test_non_equivalent_raw_decimal_affine_shift_rejects_even_when_explicitly_repinning_source(tmp_path,actual_source,monkeypatch):
    entry = copy_source(tmp_path,actual_source)
    # The independent design profile is a separately pinned producer operand,
    # not a recursively referenced3048b descendant. Copy it for this deep
    # geometry mutation; original descendant mutations reject before this read.
    radial = Path('source/ldraw/p/4-4edge.dat')
    (tmp_path/radial).write_bytes((actual_source[0]/radial).read_bytes())
    path = entry['source']['path']
    file = tmp_path/path
    old = '1 16 2.5 15.5 0 0 0 1.5 0 -1.5 0 -1.5 0 0 2-4cyls.dat'
    new = old.replace('2.5 15.5','2.5000000000000000000000000000000000000001 15.5')
    assert file.read_text().count(old) == 1
    file.write_text(file.read_text().replace(old,new))
    repin(entry,path,tmp_path)
    monkeypatch.setitem(slope.RECIPE_PINS,path,rc.digest(file))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(tmp_path,entry)


def test_manifest_retains_source_appearance_true_features_and_untested_native(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    assert len(part['appearance']['surface_triangles_m']) == 120
    assert len(part['appearance']['surface_colours_ldraw']) == 120
    contract = part['validation']['source_geometric_contract']
    assert contract['positive_internal_features'] == ['literal_source_faceted_stadium_bar','full_triangular_web']
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
    assert part['validation']['geometry']['status'] == 'passed_sampled'
