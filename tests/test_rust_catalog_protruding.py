"""Source-only prototype: a real stud4 end below the shell is not clamped."""
import copy
from fractions import Fraction
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
from shapely.geometry import Polygon

from so101 import rust_catalog as rc

FLAGS = dict(structural_family=True, hollow_shell_family=True, stepped_shell_family=True,
    underside_pin_family=True, cut_ceiling_family=True, top_hollow_stud_family=True)
# Independent CAD enumeration of the source's actual 16-facet polygon, not an
# ideal circle and not copied from the candidate or source decoder output.
PROFILE = [('1','0'),('.9239','.3827'),('.7071','.7071'),('.3827','.9239'),('0','1'),
    ('-.3827','.9239'),('-.7071','.7071'),('-.9239','.3827'),('-1','0'),
    ('-.9239','-.3827'),('-.7071','-.7071'),('-.3827','-.9239'),('0','-1'),
    ('.3827','-.9239'),('.7071','-.7071'),('.9239','-.3827')]


@pytest.fixture(scope='module')
def source_catalog():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for actual protruding source controls')
    root = Path(value)
    return root, {e['part_id']: e for e in json.loads((root/'catalog.json').read_text())['parts']}


def cad_fixture():
    outer = [[-.006,-.006,-.012],[.006,.006,0.]]
    cavity = [[-.0048,-.0048,-.012],[.0048,.0048,-.0016]]
    feature = {'primitive':'independent_CAD_tube','role':'protruding_underside_tube',
        'origin_m':[0.,0.,-.0016], 'basis_m_per_ldu':(np.asarray(rc.FRAME) @ np.diag([1.,-7.25,1.])*rc.LDU).tolist(),
        'outer_radius_ldu':8.,'inner_radius_ldu':6.}
    profile = np.array([[float(Fraction(v)) for v in row] for row in PROFILE])
    reference = {'outer_bounds_m':outer,'cavity_bounds_m':cavity,'features':[feature],
        'source_radial_profile_xz':profile.tolist()}
    bounds = [([-.006,-.006,-.0016],[.006,.006,0.]),
        ([-.006,-.006,-.012],[-.0048,.006,-.0016]),([.0048,-.006,-.012],[.006,.006,-.0016]),
        ([-.0048,-.006,-.012],[.0048,-.0048,-.0016]),([-.0048,.0048,-.012],[.0048,.006,-.0016])]
    candidates = [{'kind':'convex_hull','vertices_m':[list(p) for p in itertools.product(*zip(lo,hi))],
        'pose':copy.deepcopy(rc.IDENTITY)} for lo,hi in bounds]
    tube_surface = []
    def p(i,radius,z):
        return np.array([float(Fraction(PROFILE[i%16][0])*Fraction(radius)),
            float(Fraction(PROFILE[i%16][1])*Fraction(radius)),z])
    for i in range(16):
        lo,hi = -.0132,-.0016
        a,b,c,d = p(i,'.0032',lo),p(i+1,'.0032',lo),p(i+1,'.0032',hi),p(i,'.0032',hi)
        e,f,g,h = p(i,'.0024',lo),p(i+1,'.0024',lo),p(i+1,'.0024',hi),p(i,'.0024',hi)
        # Independent outward CAD surface: outer/inner walls and both annuli.
        for quad in ([a,b,c,d],[e,h,g,f],[a,e,f,b],[d,c,g,h]):
            tube_surface.extend([np.array(quad)[[0,1,2]],np.array(quad)[[0,2,3]]])
        candidates.append(rc.shape_from_hull([a,b,c,d,e,f,g,h]))
    reference['triangles'] = np.concatenate([rc._closed_shell_triangles(rc._shell_faces(outer,cavity)),tube_surface])
    return reference,candidates


def independent_moments():
    q = np.array([[float(Fraction(v)) for v in row] for row in PROFILE])
    area = Polygon(q).area
    polar = 0.
    for (x,y),(u,v) in zip(q,np.roll(q,-1,axis=0)):
        polar += (x*v-u*y)*(x*x+x*u+u*u+y*y+y*v+v*v)/12.
    rho,R,r,H = 1050.,.0032,.0024,.0116
    A,J = area*(R*R-r*r),polar*(R**4-r**4)
    tube_mass = rho*A*H
    components = []
    for sign,dimensions,z in ((1.,[.012,.012,.012],-.006),(-1.,[.0096,.0096,.0104],-.0068)):
        x,y,h = dimensions
        mass = sign*rho*x*y*h
        tensor = mass/12*np.diag([y*y+h*h,x*x+h*h,x*x+y*y])
        components.append((mass,np.array([0.,0.,z]),tensor))
    components.append((tube_mass,np.array([0.,0.,-.0074]),
        rho*np.diag([H*J/2+A*H**3/12,H*J/2+A*H**3/12,H*J])))
    mass = sum(m for m,_,_ in components)
    com = sum(m*c for m,c,_ in components)/mass
    tensor = sum(I+m*((c-com) @ (c-com)*np.eye(3)-np.outer(c-com,c-com)) for m,c,I in components)
    return mass,com,tensor


def assert_moments(cells):
    expected_mass,expected_com,expected_tensor = independent_moments()
    inertial = rc.nominal_solid_inertial(cells)
    assert inertial['mass_kg'] == pytest.approx(expected_mass,rel=1e-12)
    np.testing.assert_allclose(inertial['center_of_mass_m'],expected_com,atol=1e-15)
    axes = rc.rotation(inertial['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(inertial['diagonal_kg_m2']) @ axes.T,expected_tensor,rtol=1e-11,atol=1e-20)


def test_independent_CAD_protruding_bore_end_bounds_mass_COM_tensor():
    reference,cells = cad_fixture()
    assert len(cells)==21 and rc.surface_edge_incidence(reference['triangles'])['all_edges_incident_twice']
    assert rc.validate_geometry(cells,reference['triangles'])['status']=='passed_sampled'
    assert rc.source_material_probes(reference,cells)['status']=='passed'
    assert rc.constructive_contains(reference,[[.0028,.0001,-.0126],[.0001,.0001,-.0126],
        [.0028,.0001,-.0134],[.0001,.0001,-.0008]])==[True,False,False,True]
    assert_moments(cells)


@pytest.mark.parametrize('mutation',['missing_tube','shortened_to_shell','filled_bore','capped_bore','shifted_tube','filled_hull','wrong_end_extent'])
def test_independent_CAD_missing_shortened_filled_capped_shifted_material_rejects(mutation):
    reference,cells = cad_fixture()
    if mutation=='missing_tube':
        cells=cells[:5]
    elif mutation in ('shortened_to_shell','wrong_end_extent'):
        for cell in cells[5:]:
            cell['vertices_m']=[[x,y,(-.012 if mutation=='shortened_to_shell' else -.014) if z==-.0132 else z]
                for x,y,z in cell['vertices_m']]
    elif mutation in ('filled_bore','capped_bore'):
        low,high = (-.0132,-.0016) if mutation=='filled_bore' else (-.0132,-.0128)
        cells.append(rc.shape_from_hull([[float(Fraction(x)*Fraction('.0024')),float(Fraction(y)*Fraction('.0024')),z]
            for z in (low,high) for x,y in PROFILE]))
    elif mutation=='shifted_tube':
        for cell in cells[5:]: cell['pose']['xyz']=[.001,0.,0.]
    else:
        cells=[rc.shape_from_hull(np.vstack([rc.shape_points(c) for c in cells]))]
    try:
        result=rc.validate_geometry(cells,reference['triangles'])
        assert result['status']=='failed'
    except rc.UnsupportedPart as error:
        assert 'bounds disagree' in str(error)
    assert rc.source_material_probes(reference,cells)['status']=='failed'


def test_actual_protruding_source_requires_explicit_mode_and_preserves_every_extent(source_catalog):
    root,entries=source_catalog
    with pytest.raises(rc.UnsupportedPart,match='tube does not terminate'):
        rc.source_primitive_reference(root,entries['19729p00'],**FLAGS)
    with pytest.raises(rc.UnsupportedPart,match='requires explicit structural and hollow-shell'):
        rc.source_primitive_reference(root,entries['19729p00'],protruding_tube_family=True)
    reference=rc.source_primitive_reference(root,entries['19729p00'],protruding_tube_family=True,**FLAGS)
    assert reference['source_coordinate_evaluation']=='original_decimal_rationals_then_one_SI_float'
    assert reference['positive_protruding_underside_tubes']==1
    feature=reference['features'][0]
    assert feature['role']=='protruding_underside_tube' and feature['primitive_sha256']==rc.CONSTRUCTIVE_PRIMITIVES['source/ldraw/p/stud4.dat']
    assert feature['source_annular_end_preserved'] and not feature['clamped_or_stretched_to_shell_base']
    assert feature['source_end_m']==[0.,0.,-.0132]
    assert feature['source_extent_below_shell_base_m']==pytest.approx(.0012,abs=1e-17)
    assert reference['outer_bounds_m'][0][2]==-.012 and reference['source_material_bounds_m'][0][2]==-.0132
    # Independently equivalent raw-decimal expressions must yield EXACTLY the
    # same binary coordinate, not merely be closer than an epsilon.
    ceiling=-(Fraction('30')-Fraction('26'))*Fraction('.0004')
    attachment=-Fraction('4')*Fraction('.0004')
    assert ceiling==attachment==Fraction(-1,625)
    assert reference['cavity_bounds_m'][1][2]==feature['origin_m'][2]==float(ceiling)
    assert Fraction(feature['exact_source_affine']['origin_m'][2])==Fraction(-1,625)
    part=rc.convert_source_only(root,entries['19729p00'],protruding_tube_family=True,**FLAGS)
    assert part['validation']['geometry']['status']=='passed_sampled'
    assert part['validation']['geometry']['tolerance_m']==.00011
    assert part['validation']['material_probes']['status']=='passed'
    assert len(part['shapes'])==21 and rc.surface_edge_incidence(reference['triangles'])['all_edges_incident_twice']
    assert part['appearance']['source']==entries['19729p00']['source']
    assert part['provenance']['licenses']==entries['19729p00'].get('licenses',[])
    assert_moments(part['shapes'])
    cad_reference,cad_cells=cad_fixture()
    assert rc.validate_geometry(part['shapes'],cad_reference['triangles'])['status']=='passed_sampled'
    assert rc.validate_geometry(cad_cells,reference['triangles'])['status']=='passed_sampled'
    assert rc.source_material_probes(reference,cad_cells)['status']=='passed'


def copy_tree(root,entry,target):
    for dependency in rc.provenance_tree(root,entry)['dependencies']:
        path=target/dependency['path']; path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/dependency['path'],path)


@pytest.mark.parametrize('mutation',['changed_primitive','missing_end_ring','changed_ring','upward','wrong_attachment',
    'non_equivalent_tiny_decimal','sheared','tilted','escaped','overlap','extra_rib'])
def test_actual_source_identity_endface_transform_decimal_and_overlap_defects_reject(source_catalog,tmp_path,mutation):
    root,entries=source_catalog; entry=entries['19729p00']
    copy_tree(root,entry,tmp_path)
    path=tmp_path/'source/ldraw/parts/s/19729s01.dat'
    original=path.read_text(); line='1 16 0 4 0 1 0 0 0 -7.25 0 0 0 1 stud4.dat'
    assert line in original
    if mutation in ('changed_primitive','missing_end_ring','changed_ring'):
        changed=tmp_path/('source/ldraw/p/4-4ring3.dat' if mutation=='changed_ring' else 'source/ldraw/p/stud4.dat')
        raw=changed.read_text()
        changed.write_text(raw.replace('1 16 0 -4 0 2 0 0 0 1 0 0 0 2 4-4ring3.dat','0 actual end ring deliberately missing')
            if mutation=='missing_end_ring' else raw+'\n0 modified identity\n')
    else:
        replacements={'upward':'1 16 0 4 0 1 0 0 0 7.25 0 0 0 1 stud4.dat',
            'wrong_attachment':'1 16 0 5 0 1 0 0 0 -7.25 0 0 0 1 stud4.dat',
            'non_equivalent_tiny_decimal':'1 16 0 4.000000000000000000001 0 1 0 0 0 -7.25 0 0 0 1 stud4.dat',
            'sheared':'1 16 0 4 0 1 .1 0 0 -7.25 0 0 0 1 stud4.dat',
            'tilted':'1 16 0 4 0 0 1 0 -7.25 0 0 0 0 1 stud4.dat',
            'escaped':'1 16 20 4 0 1 0 0 0 -7.25 0 0 0 1 stud4.dat',
            'overlap':line+'\n'+line,'extra_rib':line+'\n4 16 0 5 -2 0 7 -2 0 7 2 0 5 2'}
        path.write_text(original.replace(line,replacements[mutation]))
    with pytest.raises(rc.UnsupportedPart) as error:
        rc.source_primitive_reference(tmp_path,entry,protruding_tube_family=True,**FLAGS)
    if mutation=='non_equivalent_tiny_decimal':
        assert 'non-equivalent exact decimal ceiling attachment' in str(error.value)


def test_actual_protruding_mirror_translation_and_inertia_are_not_recentered(source_catalog,tmp_path):
    root,entries=source_catalog
    entry=copy.deepcopy(entries['19729p00']); copy_tree(root,entry,tmp_path)
    wrapper=tmp_path/'source/ldraw/parts/wrapped.dat'
    wrapper.write_text('1 16 20 10 30 -1 0 0 0 1 0 0 0 1 19729p00.dat\n')
    entry['part_id']='wrapped_protruding'; entry['source']={'path':'source/ldraw/parts/wrapped.dat','sha256':rc.digest(wrapper)}
    old=rc.convert_source_only(root,entries['19729p00'],protruding_tube_family=True,**FLAGS)
    new=rc.convert_source_only(tmp_path,entry,protruding_tube_family=True,**FLAGS)
    assert new['validation']['geometry']['status']=='passed_sampled'
    assert new['validation']['material_probes']['status']=='passed'
    reflection=np.diag([-1.,1.,1.]); offset=np.asarray(rc.FRAME) @ np.array([20.,10.,30.])*rc.LDU
    a,b=old['inertial'],new['inertial']
    assert b['mass_kg']==pytest.approx(a['mass_kg'],rel=1e-12)
    np.testing.assert_allclose(b['center_of_mass_m'],reflection @ a['center_of_mass_m']+offset,atol=1e-14)
    def tensor(inertial):
        axes=rc.rotation(inertial['principal_axes_wxyz'])
        return axes @ np.diag(inertial['diagonal_kg_m2']) @ axes.T
    np.testing.assert_allclose(tensor(b),reflection @ tensor(a) @ reflection.T,rtol=1e-10,atol=1e-20)
    assert new['appearance']['surface_colours_ldraw']==old['appearance']['surface_colours_ldraw']


def test_placement_uses_full_actual_bounds_without_importing_real_Rust(source_catalog,monkeypatch):
    root,entries=source_catalog
    part=rc.convert_source_only(root,entries['19729p00'],protruding_tube_family=True,**FLAGS)
    captured={}
    class PlacementOnly(Exception): pass
    class World:
        @staticmethod
        def from_catalog_part(manifest,**kwargs):
            captured.update(kwargs)
            raise PlacementOnly('stop before any actual engine import or dynamics')
    fake=types.ModuleType('legophys'); fake.__path__=[]; fake.World=World
    native=types.ModuleType('legophys._native'); fake._native=native
    monkeypatch.setitem(sys.modules,'legophys',fake); monkeypatch.setitem(sys.modules,'legophys._native',native)
    with pytest.raises(PlacementOnly): rc.rust_drop_check(part)
    assert captured['xyz'][2]==pytest.approx(-.003-(-.0132)+.004,abs=1e-17)
    assert captured['xyz'][2]-( -.003-(-.012)+.004)==pytest.approx(.0012,abs=1e-17)


def test_all_prior_top_hollow_keys_and_negative_semantics_if_requested(source_catalog):
    value=os.environ.get('RUST_CATALOG_TOP_HOLLOW_SCAN')
    if not value: pytest.skip('set previous top scan for old-population-only regression replay')
    root,entries=source_catalog; scan=json.loads((Path(value)/'structural-scan.json').read_text())
    proved=[r for r in scan['entries'] if r['status']=='structure_proved']; assert len(proved)==1480
    for row in proved:
        baseline=None
        for enabled in (False,True):
            ref=rc.source_primitive_reference(root,entries[row['part_id']],protruding_tube_family=enabled,**FLAGS)
            assert ref['source_coordinate_evaluation']=='unchanged_legacy_float_affine'
            cells=rc.constructive_cells(ref)
            if baseline is None: baseline=cells
            else: assert cells==baseline,row['part_id']  # exact values, not grouping-round tolerance
            assert rc.structural_family_summary(ref)['physical_geometry_family_key']==row['structure']['physical_geometry_family_key'],row['part_id']
    rejected=[r for r in scan['entries'] if r['status']=='structure_rejected']
    for row in rejected:
        with pytest.raises(rc.UnsupportedPart) as error:
            rc.source_primitive_reference(root,entries[row['part_id']],**FLAGS)
        assert 'UnsupportedPart: '+str(error.value)==row['reason'],row['part_id']


def test_actual_protruding_rust04_full_bounds_and_mass_COM_tensor(source_catalog):
    legophys=pytest.importorskip('legophys')
    assert legophys.__version__=='0.4.0'
    root,entries=source_catalog
    part=rc.convert_source_only(root,entries['19729p00'],protruding_tube_family=True,**FLAGS)
    assert part['validation']['geometry']['status']=='passed_sampled'
    assert part['validation']['material_probes']['status']=='passed'
    assert part['validation']['geometry']['bounds_m'][0][2]==-.0132
    assert_moments(part['shapes'])
    result=rc.rust_drop_check(part)
    assert result['import_status']==result['mass_inertia_import_status']==result['drop_status']=='passed',result
    assert result['engine_binary_sha256']=='a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177'
    assert result['initial_xyz_m']==[0.,0.,.0142]
    actual=result['body_mass_properties'][0]
    assert actual['name']=='19729p00#1'
    assert actual['collision_bounds_m'][0][2]==pytest.approx(-.0132,abs=1e-9)


def test_actual_protruding_scan_receipts_and_prior_population_if_requested():
    value,old_value=os.environ.get('RUST_CATALOG_PROTRUDING_SCAN'),os.environ.get('RUST_CATALOG_TOP_HOLLOW_SCAN')
    if not value or not old_value: pytest.skip('set new protruding and previous top scan for evidence reconciliation')
    directory=Path(value)
    new=json.loads((directory/'structural-scan.json').read_text())
    old=json.loads((Path(old_value)/'structural-scan.json').read_text())
    assert new['phase']=='complete' and new['protruding_tube_family']
    assert new['source_catalog_sha256']==old['source_catalog_sha256']
    assert new['source_dependency_sha256']==old['source_dependency_sha256']
    assert len(new['source_dependency_sha256'])==30105
    rows={r['part_id']:r for r in new['entries']}; old_rows={r['part_id']:r for r in old['entries']}
    assert len(rows)==new['source_only_denominator']==19447
    prior={p for p,r in old_rows.items() if r['status']=='structure_proved'}
    assert len(prior)==1480
    for part_id in prior:
        assert rows[part_id]['status']=='structure_proved'
        assert rows[part_id]['structure']['physical_geometry_family_key']==old_rows[part_id]['structure']['physical_geometry_family_key']
    quarantined=[p for p,r in old_rows.items() if r['reason']=='UnsupportedPart: source shell faces do not cover the proposed material shell']
    assert len(quarantined)==117
    for part_id in quarantined: assert rows[part_id]['status']=='structure_rejected'
    proved={p for p,r in rows.items() if r['status']=='structure_proved'}
    assert len(proved)==1491 and len(new['families'])==64
    assert proved-prior=={f'19729p{i:02}' for i in range(10)}|{'25194'}
    assert proved=={p for f in new['families'].values() for p in f['entry_ids']}
    assert all(rows[p]['structure']['positive_protruding_underside_tubes']>0 for p in proved-prior)
    assert {rows[p]['structure']['physical_geometry_family_key'] for p in proved-prior}=={
        '0c3dea63ac510144434d0a449256ccbd716975047edcfc1600b7077a254386fa'}
    assert new['rust_imports_checked']==new['physics_checks_passed']==0
    assert not new['canonical_pointer_changed']
    attempts=0
    for row in rows.values():
        if row['status'] in ('structure_proved','structure_rejected'):
            attempts+=1
            receipt=json.loads((directory/'structural-receipts'/f"{row['part_id']}.json").read_text())
            assert receipt['fingerprint']==new['configuration_fingerprint']
            assert receipt['closure_sha256']==row['closure_sha256']
            assert receipt['worker']['exitcode']==0 and receipt['worker']['response_written'] is True
    assert attempts==2636
    assert rows['19729p00']['status']=='structure_proved'
    assert rows['2431p00']['status']==rows['3068bp01']['status']==rows['10353']['status']==rows['11203p01']['status']=='structure_rejected'


def test_protruding_cli_requires_explicit_parent_modes(tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/migrate_rust_catalog.py'
    run=subprocess.run([sys.executable,str(script),'--catalog',str(tmp_path/'catalog.json'),'--solid-root',str(tmp_path/'solids'),
        '--output',str(tmp_path/'output'),'--protruding-tube-family'],capture_output=True,text=True,timeout=30)
    assert run.returncode!=0 and '--protruding-tube-family requires --structural-family --hollow-shell-family' in run.stderr
