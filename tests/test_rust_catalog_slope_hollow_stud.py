"""Actual3684a: annular hollow studs/blind floors and source Y39->72 tube join."""
from fractions import Fraction as F
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101 import rust_catalog as rc
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_prism import (convex_prism, prove_source_faces, validate_exact_sections,
    dot, planar_faces, uncovered, polygon_area, _clip_polygon)
from test_rust_catalog_slope import PROFILE, copy_source, independent_CAD as shell_CAD, repin, signed_moments


@pytest.fixture(scope='module')
def actual_source():
    value = os.environ.get('RUST_CATALOG_SOURCE')
    if not value:
        pytest.skip('set RUST_CATALOG_SOURCE for original3684a hollow-stud controls')
    root = Path(value)
    entries = {e['part_id']:e for e in json.loads((root/'catalog.json').read_text())['parts']}
    return root,entries['3684a'],entries


@pytest.fixture(scope='module')
def proof(actual_source):
    return slope.prove_slope_source(*actual_source[:2])


def independent_CAD(stud_bore=4):
    # Literal outer/cavity profiles, separate from producer decoding/clipping.
    shell = shell_CAD(20,(0,0),(),(),
        outer_profile=[(0,-10),(68,-30),(72,-30),(72,10),(0,10)],
        cavity_profile=[(4,-8),(67,-26),(72,-26),(72,6),(4,6)])
    radial = [(F(x),F(z)) for x,z in PROFILE]
    triangles = []

    def loft(top,bottom,sign):
        top,bottom = np.asarray(top,float),np.asarray(bottom,float)
        center = np.vstack([top,bottom]).mean(0)
        faces = [top,bottom]
        faces += [np.array([a,b,d,c]) for a,b,c,d in
                  zip(top,np.roll(top,-1,axis=0),bottom,np.roll(bottom,-1,axis=0))]
        for face in faces:
            normal = sum((np.cross(a,b) for a,b in zip(face,np.roll(face,-1,axis=0))),np.zeros(3))
            if normal @ (face.mean(0)-center) < 0:
                face = face[::-1]
            for i in range(1,len(face)-1):
                tri = face[[0,i,i+1]]
                triangles.append(tri if sign == 1 else tri[::-1])

    for radius,sign in ((8,1),(6,-1)):
        # Independent exact intersection of literal facet edge(.9239,.3827)
        # with actual roof kinkZ=-8. Material X is NOT display-edge7.6023/5.6.
        intersection = F(radius)-F(1522,3827)
        flat = [(intersection,F(-8)),*[(radius*x,radius*z-10) for x,z in radial[1:8]],(-intersection,F(-8))]
        inclined = [(-intersection,F(-8)),*[(radius*x,radius*z-10) for x,z in (*radial[8:],radial[0])],(intersection,F(-8))]
        for profile in (flat,inclined):
            loft([(x,max(F(4),-24-F(7,2)*z),z) for x,z in profile],[(x,72,z) for x,z in profile],sign)
    for center in (-10,10):
        for radius,sign in ((6,1),(stud_bore,-1)):
            if not radius:
                continue
            # Subtract ONLY inside the stud heightY[-4,0]. Body roofY0 remains
            # the original blind floor; do not extend bore throughY4 ceiling.
            loft([(radius*x+center,-4,radius*z) for x,z in radial],
                 [(radius*x+center,0,radius*z) for x,z in radial],sign)
    return np.concatenate([shell,np.array(triangles) @ np.asarray(rc.FRAME).T*rc.LDU])


def source_regions(proof):
    result = {}
    for plane,faces in slope._source_attachment_regions(slope.source_profile(proof['root']),proof['recipe']).items():
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        result[plane] = [tuple(tuple(p[i] for i in range(3) if i != axis) for p in face) for face in faces]
    return result


def test_original_hollow_studs_blind_floors_full_tube_exact_source_and_independent_CAD_fulltensor(proof):
    assert len(proof['cells']) == 77
    assert proof['coverage']['source_triangles'] == 416
    assert proof['coverage']['status'] == proof['closure']['status'] == 'passed'
    expected = signed_moments(independent_CAD())
    source = signed_moments(proof['reference_triangles_m'])
    np.testing.assert_allclose(source[0],expected[0],rtol=1e-12,atol=0)
    np.testing.assert_allclose(proof['inertial']['solid_volume_m3'],expected[0],rtol=1e-12,atol=0)
    np.testing.assert_allclose(source[1],expected[1],rtol=0,atol=1e-15)
    np.testing.assert_allclose(source[2],expected[2],rtol=1e-11,atol=1e-20)
    axes = rc.rotation(proof['inertial']['principal_axes_wxyz'])
    np.testing.assert_allclose(axes @ np.diag(proof['inertial']['diagonal_kg_m2']) @ axes.T,expected[2],rtol=1e-11,atol=1e-20)
    np.testing.assert_allclose(proof['bounds_m'],[[-.008,-.012,-.0288],[.008,.004,.0016]],rtol=0,atol=1e-18)
    assert slope.labelled_material_probes(proof)['status'] == 'passed'
    assert len(slope.labelled_material_probes(proof)['probes']) == 26
    assert validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'])['status'] == 'passed_sampled'


@pytest.mark.parametrize('change',[
    {'stud_radii':(6,0)}, # filled open studs
    {'stud_radii':(6,3)}, {'stud_radii':(5,4)},
    {'support_y_bounds':(4,39)}, # retained rejected early inference
    {'source_support_shell_joins':False}, # retained rejected simpleclip hypothesis
    {'support_y_bounds':(4,71)},
    {'support_radii':(8,0)}, {'support_radii':(8,5)},
    {'support_origins':()},
    {'cavity_profiles':(((4,-8),(F('65.2'),-26),(72,-26),(72,6),(4,6)),)}, # false parallel inner roof
    {'support_origins':((F('1e-40'),-10),)},
])
def test_no_filled_studs_omitted_bores_shortened_tube_or_unbounded_join_waivers(actual_source,change):
    recipe = dict(slope.HOLLOW_STUD_75_2X2_TALL,**change)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source[:2],recipe=recipe)


def test_original_blind_floor_cannot_be_removed_or_replaced_by_through_body_bore(actual_source,proof):
    profile = slope.source_profile(actual_source[0])
    changed = list(proof['cells'])
    for center in (-10,10):
        bore = convex_prism([(4*x+center,4*z) for x,z in profile],0,4,axis=1)
        changed = [piece for cell in changed for piece in cell.subtract(bore)]
    local = dict(proof,root=actual_source[0])
    regions = source_regions(local)
    with pytest.raises(rc.UnsupportedPart):
        prove_source_faces(changed,proof['source_triangles_ldu'],attachment_planes=regions,attachment_regions=regions)


def test_primitive_Y39_join_never_becomes_a_fabricated_bore_floor(actual_source,proof):
    profile = slope.source_profile(actual_source[0])
    cap = convex_prism([(6*x,6*z-10) for x,z in profile],F('38.9'),39,axis=1)
    regions = source_regions(dict(proof,root=actual_source[0]))
    with pytest.raises(rc.UnsupportedPart):
        prove_source_faces([*proof['cells'],cap],proof['source_triangles_ldu'],
                           attachment_planes=regions,attachment_regions=regions)


def test_overlap_masks_are_finite_actual_intersections_not_infinite_named_planes(actual_source,proof):
    profile = slope.source_profile(actual_source[0])
    shell,raw,overlaps = slope._source_support_shell_models(profile,proof['recipe'])
    assert overlaps
    for overlap in overlaps:
        assert all(4 <= p[1] <= 39 for p in overlap.vertices)
        assert any(all(dot(plane[:3],p) <= plane[3] for plane in operand.planes for p in overlap.vertices) for operand in raw)
        assert any(all(dot(plane[:3],p) <= plane[3] for plane in material.planes for p in overlap.vertices) for material in shell)
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(*actual_source[:2],recipe=dict(proof['recipe'],source_support_shell_joins=False))


def test_artificial_annular_partition_sections_never_waive_extra_source_sheets(actual_source,proof):
    profile = slope.source_profile(actual_source[0])
    _,raw,overlaps = slope._source_support_shell_models(profile,proof['recipe'])
    sections = slope._feature_sections(overlaps,tuple(dict.fromkeys(p for c in raw for p in c.planes)))
    regions = source_regions(dict(proof,root=actual_source[0]))
    external,internal = planar_faces(proof['cells'])
    for plane,faces in sections.items():
        opposite = tuple(-v for v in plane)
        if plane not in external and opposite not in external:
            continue
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        other = [i for i in range(3) if i != axis]
        broad = [tuple(tuple(p[i] for i in other) for p in face) for face in faces]
        covers = [*regions.get(plane,()),*regions.get(opposite,()),
                  *external.get(plane,()),*external.get(opposite,())]
        for interface in [*internal.get(plane,()),*internal.get(opposite,())]:
            for clip in broad:
                clip = tuple(reversed(clip)) if polygon_area(clip) < 0 else clip
                piece = interface
                for a,b in zip(clip,(*clip[1:],clip[0])):
                    piece = _clip_polygon(piece,lambda p:(b[1]-a[1])*(p[0]-a[0])-(b[0]-a[0])*(p[1]-a[1]))
                    if not piece:
                        break
                for extra in uncovered([piece],covers) if piece else ():
                    triangle = []
                    for point in extra[:3]:
                        p = [F(0)]*3
                        for i,v in zip(other,point):
                            p[i] = v
                        p[axis] = (plane[3]-sum(plane[i]*p[i] for i in other))/plane[axis]
                        triangle.append(tuple(p))
                    # Even a real CANCELED candidate interface inside an old
                    # annulus-plane section is insufficient: this extra sheet
                    # lies outside actual bounded raw-cylinder source faces.
                    with pytest.raises(rc.UnsupportedPart,match='unexplained'):
                        prove_source_faces(proof['cells'],[*proof['source_triangles_ldu'],tuple(triangle)],
                                           attachment_planes=regions,attachment_regions=regions)
                    broad_regions = dict(regions)
                    broad_regions[plane] = [*broad_regions.get(plane,()),*broad]
                    assert prove_source_faces(proof['cells'],[*proof['source_triangles_ldu'],tuple(triangle)],
                        attachment_planes=broad_regions,attachment_regions=broad_regions)['status'] == 'passed'
                    return
    pytest.fail('expected a real artificial annulus-partition section for the negative source-sheet control')


@pytest.mark.parametrize('path',[
    'source/ldraw/parts/3684a.dat','source/ldraw/parts/s/3684s01.dat',
    'source/ldraw/p/stud2.dat','source/ldraw/p/4-4ring2.dat',
])
def test_actual_hollow_stud_root_subpart_and_bore_descendants_stay_pinned(tmp_path,actual_source,path):
    entry = copy_source(tmp_path,actual_source[:2])
    file = tmp_path/path
    file.write_text(file.read_text()+'\n2 24 0 0 0 99 99 99\n')
    repin(entry,path,tmp_path)
    with pytest.raises(rc.UnsupportedPart,match='unknown or changed'):
        slope.prove_slope_source(tmp_path,entry)


def test_source_edge_only_rounding_never_replaces_material_intersections():
    assert F(8)-F(1522,3827) != F('7.6023')
    assert F(6)-F(1522,3827) != F('5.6')


def test_actual_solid_stud3684c_does_not_inherit_hollow_stud_recipe(actual_source):
    root,_,entries = actual_source
    with pytest.raises(rc.UnsupportedPart):
        slope.prove_slope_source(root,entries['3684c'],recipe=slope.HOLLOW_STUD_75_2X2_TALL)


def test_manifest_true_hollow_studs_end_join_bounded_masks_and_no_native_inheritance(actual_source):
    part = slope.convert_hollow_prism_source(*actual_source[:2])
    rc.validate_manifest(part)
    json.dumps(part,allow_nan=False)
    contract = part['validation']['source_geometric_contract']
    assert contract['stud_radii_ldu'] == [6,4]
    assert contract['support_y_bounds_ldu'] == [4,72]
    assert contract['stud_bore_termination'] == 'original_source_body_roof_Y0_blind_floor_retained'
    assert contract['raw_support_shell_joins'].startswith('finite_exact_')
    assert part['validation']['geometry']['status'] == 'passed_sampled'
    assert part['validation']['rust_dynamics']['status'] == 'not_run'
