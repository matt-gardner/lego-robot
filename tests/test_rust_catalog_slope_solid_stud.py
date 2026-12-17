"""Allocation244: actual3684c SOURCE/CAD-ONLY, distinct solid studs and mass."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import convex_prism, dot, validate_exact_sections
from test_rust_catalog_slope import PROFILE, copy_source, repin, signed_moments
from test_rust_catalog_slope_hollow_stud import independent_CAD


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for actual3684c source/CAD-only controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3684c'],entries


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source[:2])


def physical_tensor(proof):
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    return axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T


def analytic_added_stud_cores():
    """Independent exact polygon integrals, not source decoder/candidate CAD.

    Adding two radius4 faceted columns atX+-10,Y[-4,0] is the SHAPE/MASS
    hypothesis to be proved from both actual roots, never inferred by name.
    No circles/trigonometry or borrowed hollow-body mass enter this formula.
    """
    points = [(4*F(x),4*F(z)) for x,z in PROFILE]
    area = F(0)
    second_x = second_z = F(0)
    for (x,z),(u,v) in zip(points,(*points[1:],points[0])):
        cross = x*v-u*z
        area += cross/2
        second_x += cross*(x*x+x*u+u*u)/12
        second_z += cross*(z*z+z*v+v*v)/12
    volume = 2*4*area
    mass = float(volume/F(2500)**3)*1050
    # SI frame=(X,Z,-Y). Pair centerX=0; raw meanY=-2; each columnYvar=4/3.
    center = np.array([0.,0.,float(F(2,2500))])
    covariance = np.diag([float((second_x/area+100)/2500**2),
                          float(second_z/area/2500**2),float(F(4,3)/2500**2)])
    tensor = mass*(np.trace(covariance)*np.eye(3)-covariance)
    return volume,mass,center,tensor


def test_original_solid_body_own_source_independent_CAD_volume_mass_COM_fulltensor_and_bounds(proof):
    # This CAD directly constructs the complete solid-stud body, not an old
    # hollow-body manifest plus a correction. The optional test-only CAD bore
    # parameter defaults to4 so all pre-existing3684a controls stay unchanged.
    expected = signed_moments(independent_CAD(stud_bore=0))
    source = signed_moments(proof['reference_triangles_m'])
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    np.testing.assert_allclose(source[0],expected[0],rtol=1e-12,atol=0)
    np.testing.assert_allclose(proof['inertial']['solid_volume_m3'],expected[0],rtol=1e-12,atol=0)
    np.testing.assert_allclose(source[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(physical_tensor(proof),expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(proof['bounds_m'],[[-.008,-.012,-.0288],[.008,.004,.0016]],rtol=0,atol=1e-18)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert len(slope.labelled_material_probes(proof)['probes']) == 26
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'
    for i,cell in enumerate(proof['cells']):
        assert all(cell.intersect(prior) is None for prior in proof['cells'][:i])


def test_original_shape_difference_exactly_two_stud_cores_and_no_removed_material(actual_source,proof):
    root,_,entries = actual_source
    hollow = slope.prove_slope_source(root,entries['3684a'])
    body = lambda p:[c for c in p['cells'] if max(v[1] for v in c.vertices)>0]
    studs = lambda p:[c for c in p['cells'] if max(v[1] for v in c.vertices)<=0]
    assert body(proof) == body(hollow)  # all shell/tube exact cells verbatim
    solid_studs,hollow_studs = studs(proof),studs(hollow)
    assert len(solid_studs) == 2 and len(hollow_studs) == 32
    for cell in hollow_studs:
        assert any(all(dot(plane[:3],p)<=plane[3] for plane in solid.planes for p in cell.vertices)
                   for solid in solid_studs)  # NO removed material
    remainder = list(solid_studs)
    for old in hollow_studs:
        remainder = [piece for cell in remainder for piece in cell.subtract(old)]
    cores = [convex_prism([(4*F(x)+center,4*F(z)) for x,z in PROFILE],-4,0,axis=1)
             for center in (-10,10)]
    for cell in remainder:
        assert any(all(dot(plane[:3],p)<=plane[3] for plane in core.planes for p in cell.vertices)
                   for core in cores)
    expected_volume,_,_,_ = analytic_added_stud_cores()
    assert sum(c.volume for c in remainder) == sum(c.volume for c in cores) == expected_volume
    assert F(proof['source_moments']['volume_ldu3_exact'])-F(hollow['source_moments']['volume_ldu3_exact']) == expected_volume


def test_changed_mass_COM_and_FULL_tensor_equal_independent_analytic_addition(actual_source,proof):
    root,_,entries = actual_source
    hollow = slope.prove_slope_source(root,entries['3684a'])
    volume,dmass,dcenter,dtensor = analytic_added_stud_cores()
    old = hollow['inertial']
    new = proof['inertial']
    assert new['mass_kg'] > old['mass_kg']
    np.testing.assert_allclose(new['mass_kg']-old['mass_kg'],dmass,rtol=1e-12,atol=0)
    center = (old['mass_kg']*np.array(old['center_of_mass_m'])+dmass*dcenter)/(old['mass_kg']+dmass)
    np.testing.assert_allclose(new['center_of_mass_m'],center,rtol=0,atol=1e-15)
    total = np.zeros((3,3))
    for mass,com,tensor in ((old['mass_kg'],np.array(old['center_of_mass_m']),physical_tensor(hollow)),
                            (dmass,dcenter,dtensor)):
        offset = com-center
        total += tensor+mass*(np.dot(offset,offset)*np.eye(3)-np.outer(offset,offset))
    np.testing.assert_allclose(physical_tensor(proof),total,rtol=1e-11,atol=1e-20)
    assert not np.array_equal(new['center_of_mass_m'],old['center_of_mass_m'])
    assert not np.array_equal(physical_tensor(proof),physical_tensor(hollow))


@pytest.mark.parametrize('change',[
    {'stud_radii':(6,4)}, {'stud_radii':(5,0)},
    {'stud_centres':(-10,)}, {'stud_centres':(0,)},
    {'support_y_bounds':(4,39)}, {'support_radii':(8,0)}, {'support_origins':()},
    {'source_support_shell_joins':False},
    {'cavity_profiles':(((67,-26),(72,-26),(72,6),(67,6)),)}, # cavity falsely filled above bottom slab
    {'cavity_profiles':(((4,-8),(F('65.2'),-26),(72,-26),(72,6),(4,6)),)},
    {'outer_profile':((0,-10),(68,-30),(71,-30),(71,10),(0,10))},
])
def test_wrong_bores_caps_cavity_roof_tube_height_or_identity_rejected(actual_source,change):
    recipe = dict(slope.SOLID_STUD_75_2X2_TALL,**change)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source[:2],recipe=recipe)


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3684c.dat','source/ldraw/parts/s/3684s01.dat',
    'source/ldraw/p/stug-1x2.dat','source/ldraw/p/stud.dat','source/ldraw/p/4-4disc.dat',
])
def test_actual_solid_root_group_and_cap_descendants_stay_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source[:2])
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_non_equivalent_raw_stud_group_affine_rejected_after_explicit_repin(tmp_path,actual_source,monkeypatch):
    entry = copy_source(tmp_path,actual_source[:2])
    path = entry['source']['path']
    file = tmp_path/path
    old = '1 16 0 0 0 1 0 0 0 1 0 0 0 1 stug-1x2.dat'
    new = old.replace('1 16 0 0 0','1 16 0.0000000000000000000000000000000000000001 0 0')
    assert file.read_text().count(old) == 1
    file.write_text(file.read_text().replace(old,new))
    repin(entry,path,tmp_path)
    monkeypatch.setitem(slope.RECIPE_PINS,path,rc.digest(file))
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(tmp_path,entry)


def test_shadowed_solid_stud_primitive_rejected(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source[:2])
    shadow = tmp_path/'source/ldraw/parts/stud.dat'
    shadow.write_text((tmp_path/'source/ldraw/p/stud.dat').read_text())
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_solid_recipe_cannot_be_borrowed_by_actual_hollow_body(actual_source):
    root,_,entries = actual_source
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(root,entries['3684a'],recipe=slope.SOLID_STUD_75_2X2_TALL)


def test_metadata_explicit_NO_BORE_not_hollow_blind_floor_and_native_UNEXECUTED(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source[:2])
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    contract = part['validation']['source_geometric_contract']
    assert contract['stud_radii_ldu'] == [6,0]
    assert contract['stud_bore_termination'] == 'NO_BORE_solid_studs'
    assert contract['support_y_bounds_ldu'] == [4,72]
    assert contract['raw_support_shell_joins'].startswith('finite_exact_')
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
    assert part['material']['measured'] is False
