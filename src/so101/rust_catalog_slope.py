"""Bounded source-proved slope recipes backed by the exact hollow-prism core.

A proposed recipe is NEVER accepted by name or by its nominal envelope. Its
entire original source closure is pinned and expanded and every exact facet
must cover the actual external material boundary. This initial recipe targets
the 2x1 solid-support body; other sizes/bores require their own source proof.
"""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
import re

import numpy as np

from so101.rust_catalog import (CONSTRUCTIVE_PRIMITIVES, FRAME, LDU, SCHEMA,
    UnsupportedPart, digest, nominal_solid_inertial, provenance_tree, rotation,
    validate_geometry, validate_manifest, within, _solid_angle_winding)
from so101.rust_catalog_prism import (convex_prism, disjoint_hollow_prism, dot,
    cross, exact_surface_closure, face_plane, prove_source_faces, uncovered,
    validate_exact_sections)

RECIPE_PINS = {**{p: CONSTRUCTIVE_PRIMITIVES[p] for p in (
    'source/ldraw/p/4-4edge.dat', 'source/ldraw/p/4-4disc.dat',
    'source/ldraw/p/4-4cyli.dat', 'source/ldraw/p/stud.dat')},
    'source/ldraw/parts/s/3040s01.dat': 'e350abf28f7b7e91b9dfbc7f6780974f0841960a0c8d50b7abf5a9e8c9550bf5',
    'source/ldraw/p/stud3a.dat': '91b1f54ed55b2f57dd73225da3198b5198e31f7587a5e8b7d3351b1478c8881c',
    'source/ldraw/p/2-4edge.dat': '665400f76566b161c28303cdadce40d17d979a8ff9a8a133675af2d17fbe6763',
    'source/ldraw/p/1-4cyls.dat': 'aaee6ffe6e4a191d6cad4496677132eb0349303d6e48c13c7a2240dcea1db621',
    'source/ldraw/p/2-4cyli.dat': 'd486780f0f84893899d9eadcd13150f13a42e15e77a3cda38cdf24ded98862c6'}


def _matmul(a, b):
    return tuple(tuple(sum(x*y for x,y in zip(row,col)) for col in zip(*b)) for row in a)


def _apply(matrix, point, origin):
    return tuple(dot(row,point)+v for row,v in zip(matrix,origin))


def exact_source_triangles(root, entry):
    """Guard all descendants (including line-only children) before expansion."""
    root = Path(root)
    graph = provenance_tree(root,entry)
    source = entry['source']['path']
    for node in graph['dependencies']:
        if node['path'] != source and RECIPE_PINS.get(node['path']) != node['sha256']:
            raise UnsupportedPart('unknown or changed slope source descendant: '+node['path'])
    for reference in graph['references']:
        if reference['bfc_invertnext']:
            raise UnsupportedPart('slope recipe does not interpret BFC inversion as Boolean subtraction')
    triangles, colours = [], []
    library = root/'source/ldraw'

    def walk(path, basis, origin, colour='16'):
        rel = str(path.relative_to(root))
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split()
            if not fields:
                continue
            kind = fields[0]
            if kind == '0':
                if (fields[1:2] == ['BFC'] and fields[2:] != ['CERTIFY','CCW']):
                    raise UnsupportedPart('unsupported slope source BFC directive')
                if fields[1:2] in (['!TEXMAP'], ['!DATA']):
                    raise UnsupportedPart('unsupported slope source appearance directive')
            elif kind == '1':
                if len(fields) != 15:
                    raise UnsupportedPart('malformed slope source reference')
                name = fields[14].replace('\\','/').lower()
                candidates = [within(library,folder+'/'+name) for folder in ('parts','p')]
                child = next((p for p in candidates if p.is_file()),None)
                if child is None:
                    raise UnsupportedPart('missing slope source descendant')
                values = tuple(F(v) for v in fields[2:14])
                matrix = tuple(tuple(values[3+3*i+j] for j in range(3)) for i in range(3))
                walk(child,_matmul(basis,matrix),_apply(basis,values[:3],origin),
                     colour if fields[1] == '16' else fields[1])
            elif kind in ('3','4'):
                count = int(kind)
                if len(fields) != 2+3*count:
                    raise UnsupportedPart('malformed slope source facet')
                points = tuple(_apply(basis,tuple(F(v) for v in fields[i:i+3]),origin)
                               for i in range(2,len(fields),3))
                if dot(basis[0],cross(basis[1],basis[2])) < 0:
                    points = tuple(reversed(points))
                triangles.extend((points[0],points[i],points[i+1]) for i in range(1,count-1))
                colours.extend([colour if fields[1] == '16' else fields[1]]*(count-2))
            elif kind in ('2','5'):
                # Pinned line-only recipes can have arbitrary display-control
                # coordinates, but unknown root lines cannot bypass coverage.
                if rel not in RECIPE_PINS:
                    raise UnsupportedPart('unproved root line/conditional-line geometry')
            else:
                raise UnsupportedPart('unknown slope source record')
    walk(within(root,source),((F(1),F(0),F(0)),(F(0),F(1),F(0)),(F(0),F(0),F(1))), (F(0),)*3)
    return triangles,graph,colours


def source_profile(root):
    """Read the actual faceted polygon, not samples of a mathematical circle."""
    path = within(root,'source/ldraw/p/4-4edge.dat')
    if digest(path) != RECIPE_PINS['source/ldraw/p/4-4edge.dat']:
        raise UnsupportedPart('source radial facet profile changed')
    segments = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields[:1] == ['2']:
            p = tuple(F(v) for v in fields[2:])
            if p[1] or p[4]:
                raise UnsupportedPart('radial source profile is nonplanar')
            segments.append(((p[0],p[2]),(p[3],p[5])))
    # Chain actual source edges; orientation is chosen explicitly, without
    # trigonometric reconstruction or rounding of source coordinates.
    links = {}
    for a,b in segments:
        links.setdefault(a,[]).append(b)
        links.setdefault(b,[]).append(a)
    if len(links) != 16 or any(len(v) != 2 for v in links.values()):
        raise UnsupportedPart('source profile is not one closed 16-facet cycle')
    first = min(links)
    points, prior, point = [],None,first
    while point not in points:
        points.append(point)
        following = next(p for p in links[point] if p != prior)
        prior,point = point,following
    if point != first or len(points) != 16:
        raise UnsupportedPart('disconnected source radial profile')
    area = sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,(*points[1:],points[0])))
    return tuple(reversed(points)) if area < 0 else tuple(points)


def proposed_2x1_cells(profile):
    """Independent design hypothesis, accepted only after full source proof."""
    outer = convex_prism([(0,-10),(20,-30),(24,-30),(24,10),(0,10)],-10,10)
    cavity = convex_prism([(4,-10),(20,-26),(24,-26),(24,6),(4,6)],-6,6)
    support = convex_prism([(4*x,4*z-10) for x,z in profile],4,24,axis=1)
    cells = disjoint_hollow_prism(outer,cavity,[support])
    stud = convex_prism([(6*x,6*z) for x,z in profile],-4,0,axis=1)
    cells.append(stud)
    return cells


def independent_source_boundary(triangles, profile):
    """Close actual raw source joins by removing only their attachment area.

    This reference is built from original facets, not candidate cell faces.
    Raw LDraw deliberately draws the shell roof through stud/support joins.
    Their exact material footprints must be removed, not treated as voids or
    duplicate boundaries in signed moments and independent section checks.
    """
    stud = tuple((6*x, F(0), 6*z) for x,z in profile)
    pin = tuple((4*x, max(F(4), -4*z+4), 4*z-10) for x,z in profile)
    attachments = {(0,1,0,0): stud,
        (0,1,0,4): tuple(p for p in pin if p[1] == 4),
        (0,1,1,-6): tuple(p for p in pin if p[1]+p[2] == -6)}
    # Each half-profile includes the diameter endpoints already present in
    # the source cycle, so no fitted or interpolated circular boundary exists.
    result = []
    for tri in triangles:
        plane = face_plane(tri)
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        other = [i for i in range(3) if i != axis]
        key = plane if plane in attachments else tuple(-v for v in plane)
        polygon = tuple(tuple(p[i] for i in other) for p in tri)
        if key in attachments:
            footprint = tuple(tuple(p[i] for i in other) for p in attachments[key])
            pieces = uncovered([polygon],[footprint])
        else:
            pieces = [polygon]
        for piece in pieces:
            lifted = []
            for point in piece:
                p = [F(0)]*3
                for i,v in zip(other,point):
                    p[i] = v
                p[axis] = (plane[3]-sum(plane[i]*p[i] for i in other))/plane[axis]
                lifted.append(tuple(p))
            # Difference preserves the original, mirror-corrected BFC order.
            result.extend((lifted[0],lifted[i],lifted[i+1]) for i in range(1,len(lifted)-1))
    return result


def source_boundary_moments(triangles):
    """Independent exact signed-surface moments, not cell/hull integration."""
    volume,first,second = F(0),[F(0)]*3,[[F(0)]*3 for _ in range(3)]
    for tri in triangles:
        v = dot(tri[0],cross(tri[1],tri[2]))/6
        total = [sum(p[i] for p in tri) for i in range(3)]
        volume += v
        for i in range(3):
            first[i] += v*total[i]/4
            for j in range(3):
                second[i][j] += v*(sum(p[i]*p[j] for p in tri)+total[i]*total[j])/20
    if volume <= 0:
        raise UnsupportedPart('independent source boundary has nonpositive volume')
    center = [v/volume for v in first]
    covariance = [[second[i][j]/volume-center[i]*center[j] for j in range(3)] for i in range(3)]
    frame = np.asarray(FRAME)
    center_si = frame @ np.asarray([float(v/2500) for v in center])
    covariance_si = frame @ np.asarray([[float(v/2500**2) for v in row] for row in covariance]) @ frame.T
    mass = float(volume/F(2500)**3)*1050
    tensor = mass*(np.trace(covariance_si)*np.eye(3)-covariance_si)
    return {'volume_ldu3_exact':str(volume),'volume_m3':float(volume/F(2500)**3),
        'center_of_mass_m':center_si.tolist(),'tensor_kg_m2':tensor.tolist(),
        'density_kg_m3':1050,'measured':False,'method':'independent_exact_signed_original_source_boundary'}


def prove_2x1_source(root,entry):
    triangles,graph,colours = exact_source_triangles(root,entry)
    cells = proposed_2x1_cells(source_profile(root))
    coverage = prove_source_faces(cells,triangles,
        attachment_planes=[(0,1,0,0),(0,1,0,4),(0,1,1,-6)])
    # Re-pin after the exact proof so no source can change unnoticed mid-read.
    for node in graph['dependencies']:
        if digest(within(root,node['path'])) != node['sha256']:
            raise UnsupportedPart('source changed during slope proof')
    shapes = [cell.si_shape() for cell in cells]
    source_boundary = independent_source_boundary(triangles, source_profile(root))
    closure = exact_surface_closure(source_boundary)
    boundary_si = np.asarray([[[float(x/2500),float(z/2500),float(-y/2500)] for x,y,z in tri]
                              for tri in source_boundary])
    inertial = nominal_solid_inertial(shapes)
    moments = source_boundary_moments(source_boundary)
    if F(moments['volume_ldu3_exact']) != sum(cell.volume for cell in cells):
        raise UnsupportedPart('candidate volume differs from exact original source boundary')
    axes = rotation(inertial['principal_axes_wxyz'])
    tensor = axes @ np.diag(inertial['diagonal_kg_m2']) @ axes.T
    if (not np.allclose(inertial['center_of_mass_m'],moments['center_of_mass_m'],rtol=0,atol=1e-15)
            or not np.allclose(tensor,moments['tensor_kg_m2'],rtol=1e-11,atol=1e-20)):
        raise UnsupportedPart('candidate COM/full tensor differs from independent source boundary')
    return {'cells':cells,'shapes':shapes,'source_triangles_ldu':triangles,
        'source_moments':moments,'source_colours_ldraw':colours,
        'reference_triangles_m':boundary_si,'reference_triangles_ldu':source_boundary,
        'source_graph':graph,'coverage':coverage,'closure':closure,'inertial':inertial,
        'material_policy':{'measured':False,'class':'intended_rigid_plastic_geometry_only',
            'density_and_friction':'existing nominal ABS policy, not material identification'},
        'bounds_m':[np.concatenate([np.asarray(s['vertices_m']) for s in shapes]).min(0).tolist(),
                    np.concatenate([np.asarray(s['vertices_m']) for s in shapes]).max(0).tolist()]}


def labelled_material_probes(proof):
    witnesses = [('cavity_air',(0,10,0),False),('between_wall_and_support_air',(5,10,-10),False),
        ('side_wall',(8,10,0),True),('flat_roof',(0,2,0),True),
        ('inclined_roof',(0,12,-20),True),('below_inclined_roof_air',(0,20,-20),False),
        ('support_core',(0,10,-10),True),('support_open_end',(0,23,-10),True),
        ('below_support_air',(0,25,-10),False),('above_clipped_support_roof',(0,5,-14),True),
        ('clipped_support_facet_material',(0,10,-13),True),('stud_material',(0,-2,0),True),
        ('beside_stud_air',(7,-2,0),False),('back_wall',(0,10,8),True),
        ('front_wall',(0,22,-28),True)]
    rows = []
    for label,point,expected in witnesses:
        candidate = any(all(dot(plane[:3],point) <= plane[3] for plane in cell.planes) for cell in proof['cells'])
        p = np.asarray(point) @ np.asarray(FRAME).T*LDU
        winding = _solid_angle_winding(proof['reference_triangles_m'],p)
        rows.append({'label':label,'point_ldu':point,'expected_material':expected,
            'candidate_material':candidate,'independent_source_boundary_winding':winding,
            'passed':bool(candidate == expected and abs(winding-int(expected)) < 1e-8)})
    return {'status':'passed' if all(r['passed'] for r in rows) else 'failed','probes':rows}


def convert_hollow_prism_source(root,entry,*,maximum_samples=43):
    """Explicit new staged path; never borrows canonical XML geometry/physics."""
    part_id = entry['part_id']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',part_id) or part_id in ('.','..'):
        raise UnsupportedPart('invalid part ID')
    metadata = ' '.join(str(entry.get(k,'')) for k in ('description','family','ldraw_org','tags','decoration'))
    if re.search(r'(?i)rubber|flexible|metal|electric|assembly|assembled|sticker|tyre|tire|spring|magnet',metadata):
        raise UnsupportedPart('unsupported nonrigid/mixed-material/actual-thickness slope policy')
    proof = prove_2x1_source(root,entry)
    geometry = validate_exact_sections(proof['cells'],proof['reference_triangles_ldu'],maximum_samples=maximum_samples)
    probes = labelled_material_probes(proof)
    if probes['status'] != 'passed':
        geometry['status'] = 'failed'
        geometry['failures'].append('independent source material/air witnesses failed')
    # Retain this diagnosis visibly. It is not the acceptance test for rational
    # geometry: independent float unions can manufacture internal sliver holes.
    legacy = validate_geometry(proof['shapes'],proof['reference_triangles_m'],maximum_samples=maximum_samples)
    part = {'schema':SCHEMA,'schema_version':1,'part_id':part_id,
        'description':entry['description'],'family':entry.get('family'),
        'units':{'length':'m','mass':'kg','inertia':'kg*m^2'},
        'frame':{'up':'+Z','handedness':'right','ldraw_to_body':FRAME,'metres_per_ldu':LDU},
        'inertial':proof['inertial'],
        'material':{'density_kg_m3':1050.,'friction':.5,'measured':False,
            'policy':'existing_nominal_uniform_ABS_not_measured_material_identification'},
        'shapes':proof['shapes'],
        'appearance':{'decoration':entry.get('decoration'),'source':entry['source'],
            'surface_triangles_m':[[[float(x/2500),float(z/2500),float(-y/2500)] for x,y,z in tri]
                                   for tri in proof['source_triangles_ldu']],
            'surface_colours_ldraw':proof['source_colours_ldraw'],
            'base_part_id':entry.get('base_part_id'),'base_part_relationship':entry.get('base_part_relationship'),
            'model':'Original source appearance and exact transforms retained; no print mass/thickness borrowed'},
        'representation':{'method':'source_proved_exact_hollow_prism_and_piecewise_roof_clipped_support',
            'whole_part_convex_hull':False,'native_arbitrary_tube':False,
            'shape_counts':{'convex_hull':len(proof['shapes'])}},
        'provenance':{'source':entry['source'],'authors':entry.get('authors',[]),
            'licenses':entry.get('licenses',[]),**proof['source_graph'],
            'slope_producer_sha256':digest(__file__),
            'prism_core_sha256':digest(Path(__file__).with_name('rust_catalog_prism.py')),
            'canonical_xml_used':False,'source_coordinate_evaluation':'raw_decimal_rationals_then_one_SI_float'},
        'validation':{'geometry':geometry,'source_face_coverage':proof['coverage'],
            'material_probes':probes,
            'independent_source_boundary_closure':proof['closure'],
            'independent_source_mass_COM_full_tensor':proof['source_moments'],
            'retained_legacy_float_union_diagnostic':legacy,
            'rust_dynamics':{'status':'not_run'}}}
    validate_manifest(part)
    return part
