"""Actual-source, independent-CAD and mutation controls for the first slope."""
import copy
from fractions import Fraction as F
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import (ExactCell, convex_prism, prove_source_faces)

# Independent CAD enumeration, deliberately not the source profile decoder.
PROFILE = [(1,0),('.9239','.3827'),('.7071','.7071'),('.3827','.9239'),(0,1),
    ('-.3827','.9239'),('-.7071','.7071'),('-.9239','.3827'),(-1,0),
    ('-.9239','-.3827'),('-.7071','-.7071'),('-.3827','-.9239'),(0,-1),
    ('.3827','-.9239'),('.7071','-.7071'),('.9239','-.3827')]
ATTACHMENTS = [(0,1,0,0),(0,1,0,4),(0,1,1,-6)]


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original 3040b source controls')
    root = Path(value)
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['parts'] if e['part_id']=='3040b')
    return root,entry


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_2x1_source(*actual_source)


def signed_moments(triangles):
    volume, first, second = 0.,np.zeros(3),np.zeros((3,3))
    for p in np.asarray(triangles,dtype=float):
        v = np.linalg.det(p)/6
        total = p.sum(0)
        volume += v
        first += v*total/4
        second += v*(p.T @ p+np.outer(total,total))/20
    center = first/volume
    covariance = second/volume-np.outer(center,center)
    return volume,center,1050*volume*(np.trace(covariance)*np.eye(3)-covariance)


def independent_CAD(half_width=10,support_radii=(4,0),stud_centres=(0,),support_centres=(0,),
                    *,outer_profile=None,cavity_profile=None,support_z=-10,roof_height=None):
    """Signed unpartitioned shell + linear-roof lofts, no clipping-core calls."""
    tris = []

    def loft(bottom,top,sign=1):
        # Outward orientation is chosen using an interior centroid, not the
        # candidate cells, hull triangulator, source decoder or inertia code.
        points = np.array([*bottom,*top],dtype=float)
        center = points.mean(0)
        n = len(bottom)
        faces = [list(range(n)),list(range(n,2*n))]
        faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        for face in faces:
            p = points[face]
            if np.dot(np.cross(p[1]-p[0],p[2]-p[0]),p.mean(0)-center) < 0:
                p = p[::-1]
            for i in range(1,len(p)-1):
                tri = p[[0,i,i+1]]
                tris.append(tri if sign == 1 else tri[::-1])

    outer_profile = outer_profile or [(0,-10),(20,-30),(24,-30),(24,10),(0,10)]
    cavity_profile = cavity_profile or [(4,-10),(20,-26),(24,-26),(24,6),(4,6)]
    for extent,profile,sign in [(half_width,outer_profile,1),(half_width-4,cavity_profile,-1)]:
        loft([(-extent,y,z) for y,z in profile],[(extent,y,z) for y,z in profile],sign)
    profile = [(float(F(x)),float(F(z))) for x,z in PROFILE]
    # Support halves share only the source diameter. The rear half is a
    # linear loft y=-z-6, while the front half starts at y=4.
    for center in support_centres:
        for radius,sign in ((support_radii[0],1),(support_radii[1],-1)):
            if not radius:
                continue
            for half in (profile[:9],profile[8:]+profile[:1]):
                loft([(radius*x+center,roof_height(radius*z+support_z) if roof_height else max(4,4-radius*z),
                       radius*z+support_z) for x,z in half],
                     [(radius*x+center,24,radius*z+support_z) for x,z in half],sign)
    for c in stud_centres:
        loft([(6*x+c,-4,6*z) for x,z in profile],[(6*x+c,0,6*z) for x,z in profile])
    return np.array(tris) @ np.asarray(rc.FRAME).T*rc.LDU


def assert_moments(shapes):
    volume,center,tensor = signed_moments(independent_CAD())
    result = rc.nominal_solid_inertial(shapes)
    assert result['solid_volume_m3'] == pytest.approx(volume,rel=1e-12)
    np.testing.assert_allclose(result['center_of_mass_m'],center,atol=1e-15)
    axes = rc.rotation(result['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(result['diagonal_kg_m2']) @ axes.T,tensor,rtol=1e-11,atol=1e-20)


def test_original_body_all_facets_closed_independent_CAD_bounds_and_full_tensor(proof):
    assert proof['coverage']['source_triangles'] == 178
    assert proof['coverage']['status'] == 'passed'
    assert len(proof['cells']) == 8
    assert_moments(proof['shapes'])
    source_moments = signed_moments(proof['reference_triangles_m'])
    cad_moments = signed_moments(independent_CAD())
    assert source_moments[0] == pytest.approx(cad_moments[0],rel=1e-12)
    np.testing.assert_allclose(source_moments[1],cad_moments[1],atol=1e-15)
    np.testing.assert_allclose(source_moments[2],cad_moments[2],rtol=1e-11,atol=1e-20)
    points = np.vstack([rc.shape_points(s) for s in proof['shapes']])
    np.testing.assert_allclose([points.min(0),points.max(0)],
                              [[-.004,-.012,-.0096],[.004,.004,.0016]],rtol=0,atol=1e-18)
    for i,a in enumerate(proof['cells']):
        a.validate()
        for b in proof['cells'][:i]:
            assert a.intersect(b) is None


@pytest.mark.parametrize('point,expected',[
    ((0,10,0),False),((5,10,-10),False),((8,10,0),True),((0,2,0),True),
    ((0,12,-20),True),((0,20,-20),False),((0,10,-10),True),((0,23,-10),True),
    ((0,25,-10),False),((0,5,-14),True),((0,10,-13),True),((0,-2,0),True),
    ((7,-2,0),False),((0,10,8),True),((0,22,-28),True)])
def test_independent_air_material_source_winding_and_candidate(proof,point,expected):
    p = np.asarray(point) @ np.asarray(rc.FRAME).T*rc.LDU
    # Points on the sloped-roof/support common boundary are deliberately not
    # used as solid-angle witnesses; all probes have a strict material/air side.
    candidate = any(all(sum(plane[i]*point[i] for i in range(3)) <= plane[3] for plane in cell.planes)
                    for cell in proof['cells'])
    winding = rc._solid_angle_winding(proof['reference_triangles_m'],p)
    assert candidate == expected
    assert winding == pytest.approx(int(expected),abs=1e-8)


def test_missing_roof_missing_support_filled_cavity_stretched_and_decimal_shift_rejected(proof):
    cells = proof['cells']
    outer = convex_prism([(0,-10),(20,-30),(24,-30),(24,10),(0,10)],-10,10)
    variants = [cells[:-1],cells[:-2]+cells[-1:],[outer,cells[-1]],
        [*cells[:-2],convex_prism([(F(x)*4,F(z)*4-10) for x,z in PROFILE],4,24,axis=1),cells[-1]]]
    delta = F('1e-40')
    shifted = ExactCell(tuple(tuple((p[0]+delta,p[1],p[2]) for p in face) for face in cells[-1].faces))
    variants.append([*cells[:-1],shifted])
    for candidate in variants:
        with pytest.raises(rc.UnsupportedPart,match='unexplained|missing'):
            prove_source_faces(candidate,proof['source_triangles_ldu'],attachment_planes=ATTACHMENTS)


def test_complete_manifest_exact_sections_source_appearance_and_nominal_material(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source)
    rc.validate_manifest(part)
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['geometry']['acceptance'] == 'exact_boundary_identity_no_tolerance_or_topology_waiver'
    assert all(3 <= len(axis['samples']) <= 43 for axis in part['validation']['geometry']['axes'].values())
    assert part['validation']['material_probes']['status'] == 'passed'
    assert part['material']['measured'] is False
    assert len(part['appearance']['surface_triangles_m']) == 178
    assert part['appearance']['surface_colours_ldraw'] == ['16']*178
    assert part['provenance']['canonical_xml_used'] is False
    # Keep the original float diagnostic visible, not rewritten to a pass.
    assert part['validation']['retained_legacy_float_union_diagnostic']['status'] == 'failed'


@pytest.mark.parametrize('description',['Slope rubber','Slope flexible','Slope metal','Slope assembly','Slope sticker'])
def test_unsupported_material_or_assembly_policy_never_inferred(actual_source,description):
    root,entry = actual_source
    entry = dict(entry,description=description)
    with pytest.raises(rc.UnsupportedPart,match='material'):
        slope.convert_hollow_prism_source(root,entry)


def copy_source(tmp_path,actual_source):
    root,entry = actual_source
    for node in rc.provenance_tree(root,entry)['dependencies']:
        target = tmp_path/node['path']
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/node['path'],target)
    return copy.deepcopy(entry)


def repin(entry,path,root):
    checksum = rc.digest(root/path)
    if entry['source']['path'] == path:
        entry['source']['sha256'] = checksum
    for node in entry['source_dependencies']:
        if node['path'] == path:
            node['sha256'] = checksum


@pytest.mark.parametrize('path,addition',[
    ('source/ldraw/p/4-4edge.dat','2 24 0 0 0 1 1 1'),
    ('source/ldraw/p/4-4disc.dat','3 16 0 0 0 1 0 0 0 1 0'),
    ('source/ldraw/parts/s/3040s01.dat','0 BFC INVERTNEXT'),
    ('source/ldraw/parts/3040b.dat','0 BFC CW'),
    ('source/ldraw/parts/3040b.dat','2 24 0 0 0 1 1 1'),
    ('source/ldraw/parts/3040b.dat','1 16 0 0 0 1 0 0 0 1 0 0 0 1 unknown.dat'),
    ('source/ldraw/parts/3040b.dat','3 16 0 1 0 1 1 0 0 1 1')])
def test_unknown_shadowed_lines_faces_BFC_and_descendants_fail_closed(tmp_path,actual_source,path,addition):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/path
    file.write_text(file.read_text()+'\n'+addition+'\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_2x1_source(tmp_path,entry)


def test_roof_shift_even_rehashed_root_rejected(tmp_path,actual_source):
    entry = copy_source(tmp_path,actual_source)
    file = tmp_path/entry['source']['path']
    file.write_text(file.read_text().replace('10 20 -30 10 0 -10','10 20 -30 10 0.00000000000000001 -10'))
    repin(entry,entry['source']['path'],tmp_path)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_2x1_source(tmp_path,entry)
