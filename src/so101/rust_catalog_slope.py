"""Bounded source-proved slope recipes backed by the exact hollow-prism core.

A proposed recipe is NEVER accepted by name or by its nominal envelope. Its
entire original source closure is pinned and expanded and every exact facet
must cover the actual external material boundary. The 2x1 solid-support and
2x2/2x3/2x4 annular-support bodies and genuinely support-free 2x1 body have
distinct pinned recipes and independent proofs; every other body still needs
its own complete source proof.
"""
from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path
import re

import numpy as np

from so101.rust_catalog import (CONSTRUCTIVE_PRIMITIVES, FRAME, LDU, SCHEMA,
    UnsupportedPart, digest, nominal_solid_inertial, provenance_tree, rotation,
    validate_geometry, validate_manifest, within, _solid_angle_winding)
from so101.rust_catalog_prism import (bounded_halfspace_cell, convex_prism, disjoint_hollow_polyhedra, dot,
    cross, exact_surface_closure, face_plane, plane_key, prove_source_faces, rational, uncovered,
    validate_exact_sections, _clip_polygon)

RECIPE_PINS = {**{p: CONSTRUCTIVE_PRIMITIVES[p] for p in (
    'source/ldraw/p/4-4edge.dat', 'source/ldraw/p/4-4disc.dat',
    'source/ldraw/p/4-4cyli.dat', 'source/ldraw/p/stud.dat')},
    'source/ldraw/parts/s/3040s01.dat': 'e350abf28f7b7e91b9dfbc7f6780974f0841960a0c8d50b7abf5a9e8c9550bf5',
    'source/ldraw/p/stud3a.dat': '91b1f54ed55b2f57dd73225da3198b5198e31f7587a5e8b7d3351b1478c8881c',
    'source/ldraw/p/2-4edge.dat': '665400f76566b161c28303cdadce40d17d979a8ff9a8a133675af2d17fbe6763',
    'source/ldraw/p/1-4cyls.dat': 'aaee6ffe6e4a191d6cad4496677132eb0349303d6e48c13c7a2240dcea1db621',
    'source/ldraw/p/2-4cyli.dat': 'd486780f0f84893899d9eadcd13150f13a42e15e77a3cda38cdf24ded98862c6',
    'source/ldraw/parts/s/3039s01.dat': 'febe4e468e966574084aac811cbf5321670d940736fe3ab748276fa585ac9962',
    'source/ldraw/p/stug-1x2.dat': '5842fa1baf6ea7f18fe4e355238cd733ff9bdbdc3d722be5cf8988f1c5fce414',
    'source/ldraw/p/stud4a.dat': '29e414ab757f2a79073aa0d5d10c4c925da1fc239d20019d7615c06db612e2f6',
    'source/ldraw/p/4-4ring3.dat': '1f2835ac308154edc2d6f479d8e742a55be981f6167b20bfa100c195bc0731dd',
    'source/ldraw/p/2-4chrd.dat': '3b0dfcf2cb881fae0acfe1e53b703104768878636477e540d0c893fc3fd87f8f',
    'source/ldraw/p/2-4ndis.dat': '7557eae598be3f530b840471535198e6b07b03486ffbcc18a00e862c3d25d925',
    'source/ldraw/p/box3u4a.dat': '15463f41f9947dd75486dc7af3231b1037704f1b654c2555e3ba705817a2db75',
    'source/ldraw/p/rect.dat': 'ffeb2dd3d9b83c38841f18f1f74800fbba9e90c5fb6badfff2a795f08a96cb71',
    'source/ldraw/p/box4-4a.dat': '58c69e00462c0a74c1bd6d75d757d826ae13e98bd3928b0e685209003bfbee54',
    'source/ldraw/parts/s/3037s01.dat': '2f508bdabed2f88761f033ee1e319dd05250c4d7f3cb25e35f22fb368ed05a96',
    'source/ldraw/parts/s/3038s01.dat': 'c12260fca55218d2c93b0ee93793aa2c08fbc9acd3617b9278c616b204b75596',
    'source/ldraw/parts/3040a.dat': '13ee6a8653934c2286b451b70706fd1ab7d6438ba3d894b8a2b26fa42e50a811',
    'source/ldraw/parts/3678a.dat': '72d80d3923fbc7dadfaa0ea0bc54025a6fd279673b3168b2f38f247487442e15',
    'source/ldraw/parts/s/3678as01.dat': '7887db811e3195d0b530018586daabba91df5e8ad85c1b031f8826d27a7ac3d3',
    'source/ldraw/parts/3684a.dat': '8288af210cb4a34aa452ce633be16234881a72e78dff894e1110b58280f99cb0',
    'source/ldraw/parts/3684c.dat': 'a7e6b34ebf31c5a8e52de28b76aa278018056864128d795607dd5256cd47a651',
    'source/ldraw/parts/s/3684s01.dat': 'e1b120e33a0483acfb0134d1ed07637fb7647a0180ca1b20a05b25d87ce73e00',
    'source/ldraw/p/stud2.dat': '5ed3702c7d7000bfac2906f12b74ae312c59194a8e3b504952820c826b51c810',
    'source/ldraw/p/4-4ring2.dat': '6fb38804b1f5e9bee8c0b80caf1397b09454fc58b048dc19045b6f37c8762ab0',
    'source/ldraw/parts/s/3298s01.dat': '6f034691077dfe42a89713261283b27066560bac70001532442172c26cc622db',
    'source/ldraw/parts/3297.dat': 'c0a6c0eb76c4d410bde9d9dc6b30c8335a26ae30a24754e4a9b6dbe859a7696c',
    'source/ldraw/parts/s/3297s01.dat': 'd389018a7547bc874e85aa0e89cbe78d919e42fd011e1d0b94db2f852589fd33',
    'source/ldraw/p/stud4s.dat': '4cdb054167ab5b860990b20c84f7245b60b64b809a002fe909cc8e946a6708dc',
    'source/ldraw/p/4-4cyls.dat': 'eb26a554261899f82fda150ee70827a010b7d29206b5b577b2ee5831851d8f29',
    'source/ldraw/p/box2-5.dat': '8f297b754f87da1dbe19eec8704a5ce03a23b794ccd7cd015508e3758a206174',
    'source/ldraw/p/box2-7.dat': 'e0474c5ad7fb9ff77b67883a5b1e327d028e3eb4e59921a626b4215632dd9f00',
    'source/ldraw/parts/3043.dat': 'a898dae958e21f8a5fdda63fec772358e7d75c4e8c2d7f227ffd26783601505d',
    'source/ldraw/parts/3044a.dat': '9b8e18ca0950ac4219e8c9a0f05ec89d10d09b59330d2ca33d2c64693c8e855b',
    'source/ldraw/parts/3044b.dat': '69d91d80542a17b36341a1ab3eb55db98f367f49ba664a478178a26958a06da8',
    'source/ldraw/parts/s/3044bs01.dat': 'f0bf860f67abcc9489045c8dfd75ac876098668110ff071aa394265ba86d8cd4',
    'source/ldraw/p/rect3.dat': '07ac46908b6668d993b6de0fb001a34cd996542106b80ebc7de63317d8dde865',
    'source/ldraw/p/rect2p.dat': 'faac2b36241a9de0c0108471e59c45734df6c79813332d9cacf97f6391886acc',
    'source/ldraw/p/box3u2p.dat': 'df73118b95f23d693c3b7d25c57c483db3bf61ae017d757848119955d28d59e0',
    'source/ldraw/p/box4o4a.dat': 'a66f3fc32d0209b5b2432c82414997dc0910c48a074be1d96ef5ec088a2594dd',
    'source/ldraw/parts/3045.dat': 'f79a67b997d96ab662880966a17603b38ad80e87b65be89d8b018411235d2f9e',
    'source/ldraw/p/1-4edge.dat': '9ce2de7e67bbac575d52cfdc771b9d00856efc9b88002d97db8e665e50f4d467',
    'source/ldraw/p/3-8edge.dat': 'a590f230678d592d514a9c5e307c6a30945e50e4c529fc06accf37530d0e0ed5',
    'source/ldraw/p/1-8cyls.dat': '95945719c0c6075f3f1222f77ba390d7e5c59f99933ffafda039808a6fcd4522',
    'source/ldraw/p/1-4cyli.dat': '5a7168952a5a3570327873b9a5802fa7b3be40967ab78c03b6a2bfd4419a1f10',
    'source/ldraw/p/3-4cyli.dat': '4a54732476cf4eaad2c9f7b40a3cef24db025132004328e4e84c0666cd217533',
    'source/ldraw/parts/3046.dat': 'dad7f71350f7d3cf821132fafb818b1c7de8caad44c61962c0195518e7073da3',
    'source/ldraw/p/3-4edge.dat': 'd7f5aff979bc227b601abbb8e0226d6055d08eafb5faaf507b3055f712cd4c04',
    'source/ldraw/p/1-8edge.dat': '50436a0bce461198c342dccbccb658a1bffae13e44b7c48689b158c946c2c2ab',
    'source/ldraw/parts/3048a.dat': '723bcccf68ece90756236b5500eb7cc7cf403d728d773e1c2d24fdc35ce6072a',
    'source/ldraw/p/triangle.dat': '67e7a72ed488412a974d622570704c4a734d9ba9fe671b03261fcec8520e01f2',
    'source/ldraw/parts/3048b.dat': 'ca1ff1849314e8993f7f72fbe30992eabc316a86b29ddee649b7c25fa7777f3a',
    'source/ldraw/p/2-4cyls.dat': '0b0d6602c4a5d86542312f2428a6c384483eb435b9a0057ddde80de33ec7b441',
    'source/ldraw/p/tri3u1.dat': 'fefd16b0813a80cbce7361752cf6ce3a71f08c8a8700ced562047abf40829efc',
    'source/ldraw/p/recte3.dat': 'e7f5ccbb040191aaa4cd469a25b086299cba4a3eaa8d3b0fbf71240e3de0359a',
    'source/ldraw/p/box2-9p.dat': '6c68301a34e42d105e716e5ae5edf02e3d58978db24619f0364887c339edd331',
    'source/ldraw/p/rect1.dat': '48fdcd3181587b4bdc89d356a5aee21268688f3f2fcdd4d6f5c1a3d49b1a1ceb'}

SOLID_SUPPORT_2X1 = {'half_width':10,'stud_centres':(0,),'support_radii':(4,0)}
ANNULAR_SUPPORT_2X2 = {'half_width':20,'stud_centres':(-10,10),'support_radii':(8,6)}
ANNULAR_SUPPORT_2X4 = {'half_width':40,'stud_centres':(-30,-10,10,30),
    'support_centres':(-20,0,20),'support_radii':(8,6)}
ANNULAR_SUPPORT_2X3 = {'half_width':30,'stud_centres':(-20,0,20),
    'support_centres':(-10,10),'support_radii':(8,6)}
NO_SUPPORT_2X1 = {'half_width':10,'stud_centres':(0,),
    'support_centres':(),'support_radii':(4,0)}
NO_SUPPORT_65_2X2_TALL = {'half_width':20,'stud_centres':(-10,10),
    'support_origins':(),'support_radii':(0,0),
    'outer_profile':((0,-10),(44,-30),(48,-30),(48,10),(0,10)),
    'cavity_profiles':(((4,-8),(44,-26),(48,-26),(48,6),(4,6)),),
    'ceiling_segments':((-26,-8,(0,9,20,-124)),(-8,6,(0,1,0,4)))}
HOLLOW_STUD_75_2X2_TALL = {'half_width':20,'stud_centres':(-10,10),'stud_radii':(6,4),
    'support_origins':((0,-10),),'support_radii':(8,6),'support_y_bounds':(4,72),
    'source_support_shell_joins':True,
    'outer_profile':((0,-10),(68,-30),(72,-30),(72,10),(0,10)),
    'cavity_profiles':(((4,-8),(67,-26),(72,-26),(72,6),(4,6)),),
    'ceiling_segments':((-26,-8,(0,2,7,-48)),(-8,6,(0,1,0,4)))}
SOLID_STUD_75_2X2_TALL = {**HOLLOW_STUD_75_2X2_TALL,'stud_radii':(6,0)}
ANNULAR_SUPPORT_33_3X2 = {'half_width':20,'stud_centres':(-10,10),
    'support_origins':((0,-10),(0,-30)),'support_radii':(8,6),
    'outer_profile':((0,-10),(20,-50),(24,-50),(24,10),(0,10)),
    'cavity_profiles':(((4,-10),(20,-42),(24,-42),(24,6),(4,6)),
                       ((20,-46),(24,-46),(24,-42),(20,-42))),
    'ceiling_segments':((-46,-42,(0,1,0,20)),(-42,-10,(0,2,1,-2)),(-10,6,(0,1,0,4)))}
ANNULAR_SUPPORT_33_3X4 = {**ANNULAR_SUPPORT_33_3X2,'half_width':40,
    'stud_centres':(-30,-10,10,30),
    'support_origins':((-20,-10),(0,-10),(20,-10),(-20,-30),(0,-30),(20,-30))}
DOUBLE_ROOF_45_2X2 = {'half_width':20,'stud_centres':(),
    'support_origins':((0,0),),'support_radii':(8,6),
    'outer_profile':((0,0),(20,-20),(24,-20),(24,20),(20,20)),
    'cavity_profiles':(((4,0),(20,-16),(24,-16),(24,16),(20,16)),),
    'ceiling_segments':((-16,0,(0,1,1,4)),(0,16,(0,1,-1,4)))}
DOUBLE_ROOF_45_2X1_NO_SUPPORT = {**DOUBLE_ROOF_45_2X2,'half_width':10,
    'support_origins':(),'support_radii':(0,0)}
CORNER_ROOF_45_2X2 = {'stud_centres':(0,),'support_origins':((10,-10),),'support_radii':(8,6),
    'outer_polyhedron':{'bounds':((-10,0,-30),(30,24,10)),
                        'planes':((1,-1,0,10),(0,-1,-1,10))},
    'cavity_polyhedra':({'bounds':((-6,4,-26),(26,24,6)),
                          'planes':((1,-1,0,6),(0,-1,-1,6))},)}
CONCAVE_ROOF_45_2X2 = {'stud_centres':(),'stud_origins':((20,0),(0,0),(0,-20)),
    'support_origins':((10,-10),),'support_radii':(8,6),
    'outer_polyhedra':({'bounds':((-10,0,-30),(30,24,10)),
                           'planes':((1,-1,0,10),(1,0,1,0))},
                        {'bounds':((-10,0,-30),(30,24,10)),
                           'planes':((0,-1,-1,10),(-1,0,-1,0))}),
    'cavity_polyhedra':({'bounds':((-6,4,-26),(26,24,6)),
                            'planes':((1,-1,0,6),(1,0,1,0))},
                         {'bounds':((-6,4,-26),(26,24,6)),
                            'planes':((0,-1,-1,6),(-1,0,-1,0))})}


TRIPLE_ROOF_45_1X2_NO_BAR = {'stud_centres':(),'stud_origins':(),
    'support_origins':(),'support_radii':(0,0),
    'outer_polyhedron':{'bounds':((-20,0,-10),(20,24,10)),
                        'planes':((1,-1,0,0),(-1,-1,0,0),(0,-1,-1,-10))},
    'cavity_polyhedra':({'bounds':((-16,4,-6),(16,24,6)),
                          'planes':((1,-1,0,-4),(-1,-1,0,-4),(0,-1,-1,-14))},)}


TRIPLE_ROOF_45_1X2_BAR_WEB = {**TRIPLE_ROOF_45_1X2_NO_BAR,
    'bar_web': {'half_bridge':F('2.5'),'radius':F('1.5'),'bottom':24,
                'web_half_width':1,'web_profile':((8,6),(19,-5),(19,6))}}


def _bar_web_components(profile, recipe):
    """Literal faceted positive components; never a circular capsule or hull of both."""
    spec = recipe['bar_web']
    bridge,radius = rational(spec['half_bridge']),rational(spec['radius'])
    # The two X=0 source vertices each produce both ends of a straight bridge.
    # Splice the actual half cycles at their two original centers, without
    # angular sorting, sampling or decimal normalization.
    footprint = []
    for x,z in profile:
        if x == 0:
            footprint.extend(((-bridge,radius*z),(bridge,radius*z)) if z < 0
                             else ((bridge,radius*z),(-bridge,radius*z)))
        else:
            footprint.append((radius*x+(-bridge if x < 0 else bridge),radius*z))
    bar = convex_prism(footprint,0,spec['bottom'],axis=1)
    width = spec['web_half_width']
    web = convex_prism(spec['web_profile'],-width,width)
    cavities = [bounded_halfspace_cell(**component) for component in recipe['cavity_polyhedra']]
    return tuple(piece for component in (bar,web) for cavity in cavities
                 if (piece := component.intersect(cavity)) is not None)


DOUBLE_ROOF_45_2X1_BAR_RIBS = {**DOUBLE_ROOF_45_2X1_NO_SUPPORT,
    'bar_ribs':{'radius':F('1.5'),'half_bridge':F('2.5'),'bottom':24,
                'rib_outer_x':6,'rib_half_z':1,'rib_bottom':19,'rib_blank_top':0,'rib_sides':(-1,1)}}


def _bar_rib_components(profile,recipe):
    """Real Z-aligned source-faceted bar AND both roof-clipped side ribs."""
    spec = recipe['bar_ribs']
    radius,bridge = rational(spec['radius']),rational(spec['half_bridge'])
    footprint = []
    for x,z in profile:
        if z == 0:
            footprint.extend(((radius*x,bridge),(radius*x,-bridge)) if x < 0
                             else ((radius*x,-bridge),(radius*x,bridge)))
        else:
            footprint.append((radius*x,radius*z+(-bridge if z < 0 else bridge)))
    blanks = [convex_prism(footprint,0,spec['bottom'],axis=1)]
    for side in spec['rib_sides']:
        xs = sorted((side*radius,side*spec['rib_outer_x']))
        blanks.append(bounded_halfspace_cell(((xs[0],spec['rib_blank_top'],-spec['rib_half_z']),
                                             (xs[1],spec['rib_bottom'],spec['rib_half_z']))))
    width = recipe['half_width']
    cavities = [convex_prism(p,4-width,width-4) for p in recipe['cavity_profiles']]
    return tuple(piece for blank in blanks for cavity in cavities
                 if (piece := blank.intersect(cavity)) is not None)


def _positive_feature_key(recipe):
    return next((key for key in ('bar_web','bar_ribs') if key in recipe),None)


def _positive_components(profile,recipe):
    return (_bar_web_components(profile,recipe) if 'bar_web' in recipe
            else _bar_rib_components(profile,recipe))


def _feature_sections(components, planes):
    """Exact sections of independent positive operands on named source planes."""
    result = {}
    for raw in planes:
        plane = plane_key(raw)
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        other = [i for i in range(3) if i != axis]
        for component in components:
            # Intersect a planar polygon, not an epsilon-thick slab.
            vertices = component.vertices
            lo = [min(p[i] for p in vertices) for i in other]
            hi = [max(p[i] for p in vertices) for i in other]
            polygon = ((lo[0],lo[1]),(hi[0],lo[1]),(hi[0],hi[1]),(lo[0],hi[1]))
            def lift(point):
                p = [F(0)]*3
                for i,v in zip(other,point):
                    p[i] = v
                p[axis] = (plane[3]-sum(plane[i]*p[i] for i in other))/plane[axis]
                return tuple(p)
            for cut in component.planes:
                polygon = _clip_polygon(polygon,lambda p: dot(cut[:3],lift(p))-cut[3])
                if not polygon:
                    break
            if polygon:
                result.setdefault(plane,[]).append(tuple(lift(p) for p in polygon))
    return result


def _conforming_positive_union(components):
    """Disjoint union, then exact cuts on real operand planes for join coverage."""
    cells = []
    for component in components:
        pieces = [component]
        for previous in cells:
            pieces = [piece for cell in pieces for piece in cell.subtract(previous)]
        cells.extend(pieces)
    for plane in dict.fromkeys(p for c in components for p in c.planes):
        split = []
        for cell in cells:
            a,b = cell.clip(plane),cell.clip(tuple(-v for v in plane))
            split.extend(c for c in (a,b) if c is not None)
        cells = split
    return cells


def _support_origins(recipe):
    return recipe.get('support_origins',tuple((c,-10) for c in recipe.get('support_centres',(0,))))


def _stud_origins(recipe):
    return recipe.get('stud_origins',tuple((c,0) for c in recipe['stud_centres']))


def _ceiling_segments(recipe):
    if 'cavity_polyhedra' in recipe:
        return ()  # A genuinely two-dimensional roof is not a Z-only profile.
    return recipe.get('ceiling_segments',((-26,-10,(0,1,1,-6)),(-10,6,(0,1,0,4))))


def _ceiling_patches(recipe):
    if 'cavity_polyhedra' not in recipe:
        return tuple((plane,((0,-1,-low),(0,1,high))) for low,high,plane in _ceiling_segments(recipe))
    # Each explicitly disjoint void component contributes its actual roof
    # domain. This also preserves a real nonconvex/min-affine cavity; its
    # partition is never replaced by a global max-envelope or a cavity hull.
    return tuple(patch for spec in recipe['cavity_polyhedra'] for patch in _polyhedron_roof_patches(spec))


def _polyhedron_roof_patches(spec):
    # Derive max-affine regions of ONE convex source component, independently
    # of the candidate's tessellated material faces.
    low,high = [tuple(rational(v) for v in row) for row in spec['bounds']]
    roofs = [plane_key((0,1,0,low[1]))]
    common = [(1,0,high[0]),(-1,0,-low[0]),(0,1,high[2]),(0,-1,-low[2])]
    for raw in spec.get('planes',()):
        plane = plane_key(raw)
        if plane[1] < 0:
            roofs.append(tuple(-v for v in plane))
        elif plane[1] == 0:
            common.append((plane[0],plane[2],plane[3]))
        else:
            raise UnsupportedPart('3D roof void must open at its actual flat underside, not an upper cut')
    roofs = tuple(dict.fromkeys(roofs))
    result = []
    for plane in roofs:
        domain = list(common)
        for other in roofs:
            if other == plane:
                continue
            a = F(plane[0],plane[1])-F(other[0],other[1])
            b = F(plane[2],plane[1])-F(other[2],other[1])
            d = F(plane[3],plane[1])-F(other[3],other[1])
            if not (a or b):
                if d < 0:
                    break  # This parallel roof is nowhere dominant.
                continue
            domain.append((a,b,d))
        else:
            normalized = []
            for a,b,d in domain:
                q = plane_key((a,0,b,d))
                normalized.append((q[0],q[2],q[3]))
            # A bound may be inactive (or touch at only an edge) after the
            # other roof cuts. Such a zero-area domain is not a ceiling face.
            footprint = ((low[0],low[2]),(high[0],low[2]),(high[0],high[2]),(low[0],high[2]))
            for a,b,d in normalized:
                footprint = _clip_polygon(footprint,lambda p: a*p[0]+b*p[1]-d)
                if not footprint:
                    break
            if footprint:
                result.append((plane,tuple(normalized)))
    return tuple(result)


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
        if (node['path'] != source or node['path'] in RECIPE_PINS) and RECIPE_PINS.get(node['path']) != node['sha256']:
            raise UnsupportedPart('unknown or changed slope source descendant: '+node['path'])
    for reference in graph['references']:
        if reference['bfc_invertnext'] and reference['parent'] not in RECIPE_PINS:
            raise UnsupportedPart('unproved root BFC inversion is not Boolean subtraction')
    triangles, colours = [], []
    library = root/'source/ldraw'

    def walk(path, basis, origin, colour='16', invert=False):
        rel = str(path.relative_to(root))
        invert_next = False
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            fields = line.split()
            if not fields:
                continue
            kind = fields[0]
            if kind == '0':
                if fields[1:2] == ['BFC']:
                    if fields[2:] == ['INVERTNEXT'] and rel in RECIPE_PINS:
                        # Orientation only, never inferred Boolean subtraction.
                        invert_next = True
                    elif fields[2:] != ['CERTIFY','CCW']:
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
                     colour if fields[1] == '16' else fields[1], invert ^ invert_next)
                invert_next = False
            elif kind in ('3','4'):
                count = int(kind)
                if len(fields) != 2+3*count:
                    raise UnsupportedPart('malformed slope source facet')
                points = tuple(_apply(basis,tuple(F(v) for v in fields[i:i+3]),origin)
                               for i in range(2,len(fields),3))
                if invert ^ (dot(basis[0],cross(basis[1],basis[2])) < 0):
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


def _radial_support_blanks(profile,recipe):
    radius,bore = recipe['support_radii']
    low,high = recipe.get('support_y_bounds',(4,24))
    result = []
    for center,z_origin in _support_origins(recipe):
        outer = convex_prism([(radius*x+center,radius*z+z_origin) for x,z in profile],low,high,axis=1)
        if bore:
            inner = convex_prism([(bore*x+center,bore*z+z_origin) for x,z in profile],low,high,axis=1)
            result.extend(outer.subtract(inner))
        else:
            result.append(outer)
    return result


def _source_support_shell_models(profile,recipe):
    """Finite raw-positive/shell overlap operands, NOT candidate reference faces.

    This is explicit source-recipe geometry, not a universal Boolean BFC rule.
    Raw cylindrical primitive sheets can pass through the original shell roof;
    their source-proved positive-component joins must be bounded in all axes.
    """
    width = recipe['half_width']
    outer = convex_prism(recipe['outer_profile'],-width,width)
    cavities = [convex_prism(p,4-width,width-4) for p in recipe['cavity_profiles']]
    shell = disjoint_hollow_polyhedra((outer,),cavities)
    raw = _radial_support_blanks(profile,recipe)
    overlaps = [piece for operand in raw for material in shell
                if (piece := operand.intersect(material)) is not None]
    return shell,raw,overlaps


def _source_support_shell_join_regions(profile,recipe):
    """Only ACTUAL bounded source-cylinder faces inside shell material.

    Annulus subtraction creates extra partition-plane extensions and end cuts.
    Those artificial sections are NOT source positive-component joins and may
    never grant a raw source-face waiver. Clip the literal cylinder quads,
    rather than granting whole plane sections of an annular cell partition.
    """
    shell,_,_ = _source_support_shell_models(profile,recipe)
    low,high = recipe.get('support_y_bounds',(4,24))
    result = {}
    for center,z_origin in _support_origins(recipe):
        for radius in dict.fromkeys(recipe['support_radii']):
            if not radius:
                continue
            for (x,z),(u,v) in zip(profile,(*profile[1:],profile[0])):
                face = ((radius*x+center,low,radius*z+z_origin),
                        (radius*u+center,low,radius*v+z_origin),
                        (radius*u+center,high,radius*v+z_origin),
                        (radius*x+center,high,radius*z+z_origin))
                plane = face_plane(face)
                for material in shell:
                    clipped = face
                    for cut in material.planes:
                        clipped = _clip_polygon(clipped,lambda p: dot(cut[:3],p)-cut[3])
                        if not clipped:
                            break
                    if clipped:
                        result.setdefault(plane,[]).append(clipped)
    return result


def _partition_material_at_operands(material,operands):
    """Volume-preserving finite cuts exposing actual canceled join interfaces."""
    cells = list(material)
    for operand in operands:
        result = []
        for cell in cells:
            inside = cell.intersect(operand)
            if inside is None:
                result.append(cell)
            else:
                result.extend([*cell.subtract(operand),inside])
        cells = result
    return cells


def proposed_slope_cells(profile,recipe):
    """Independent design hypothesis, accepted only after full source proof."""
    if 'outer_polyhedra' in recipe:
        outers = [bounded_halfspace_cell(**component) for component in recipe['outer_polyhedra']]
        cavities = [bounded_halfspace_cell(**component) for component in recipe['cavity_polyhedra']]
    elif 'outer_polyhedron' in recipe:
        outers = [bounded_halfspace_cell(**recipe['outer_polyhedron'])]
        cavities = [bounded_halfspace_cell(**component) for component in recipe['cavity_polyhedra']]
    else:
        width = recipe['half_width']
        outers = [convex_prism(recipe.get('outer_profile',((0,-10),(20,-30),(24,-30),(24,10),(0,10))),-width,width)]
        cavity_profiles = recipe.get('cavity_profiles',(((4,-10),(20,-26),(24,-26),(24,6),(4,6)),))
        cavities = [convex_prism(profile,4-width,width-4) for profile in cavity_profiles]
    blanks = _radial_support_blanks(profile,recipe)
    # The untrimmed mathematical support blank is not itself source material.
    # Pre-clip it at the actual piecewise roof, including its nonflat bore cap.
    supports = []
    for blank in blanks:
        pieces = [piece for cavity in cavities if (piece := blank.intersect(cavity)) is not None]
        if not pieces:
            raise UnsupportedPart('source-clipped radial support lost a material sector')
        supports.extend(pieces)
    if _positive_feature_key(recipe):
        supports.extend(_conforming_positive_union(_positive_components(profile,recipe)))
    cells = disjoint_hollow_polyhedra(outers,cavities,supports)
    if recipe.get('source_support_shell_joins'):
        shell,raw,_ = _source_support_shell_models(profile,recipe)
        cells = [*_partition_material_at_operands(shell,raw),*supports]
    stud_radius,stud_bore = recipe.get('stud_radii',(6,0))
    for center,z_origin in _stud_origins(recipe):
        outer_stud = convex_prism([(stud_radius*x+center,stud_radius*z+z_origin) for x,z in profile],-4,0,axis=1)
        if stud_bore:
            inner_stud = convex_prism([(stud_bore*x+center,stud_bore*z+z_origin) for x,z in profile],-4,0,axis=1)
            # Hollow stud2 is open through its own height. Its source-proved
            # blind floor is the ORIGINAL body roof atY0, never an added cap
            # atY-4 or an invented bore extending through the shell ceiling.
            cells.extend(outer_stud.subtract(inner_stud))
        else:
            cells.append(outer_stud)
    return cells


def proposed_2x1_cells(profile):
    return proposed_slope_cells(profile,SOLID_SUPPORT_2X1)


def _source_attachment_regions(profile,recipe):
    """Exact material contact footprints, independent of candidate cell faces."""
    attachments = {plane_key(plane):[] for plane,_ in _ceiling_patches(recipe)}
    stud_radius,stud_bore = recipe.get('stud_radii',(6,0))
    if stud_bore:
        stud_footprints = [((stud_radius*x,stud_radius*z),(stud_radius*u,stud_radius*v),
                            (stud_bore*u,stud_bore*v),(stud_bore*x,stud_bore*z))
                          for (x,z),(u,v) in zip(profile,(*profile[1:],profile[0]))]
        attachments[(0,1,0,0)] = [tuple((x+c,F(0),z+z_origin) for x,z in footprint)
            for c,z_origin in _stud_origins(recipe) for footprint in stud_footprints]
    else:
        attachments[(0,1,0,0)] = [tuple((stud_radius*x+c,F(0),stud_radius*z+z_origin) for x,z in profile)
                                   for c,z_origin in _stud_origins(recipe)]
    radius,bore = recipe['support_radii']
    if bore:
        footprints = [((radius*x,radius*z),(radius*u,radius*v),(bore*u,bore*v),(bore*x,bore*z))
                      for (x,z),(u,v) in zip(profile,(*profile[1:],profile[0]))]
    else:
        footprints = [tuple((radius*x,radius*z) for x,z in profile)]
    for center,z_origin in _support_origins(recipe):
        for footprint in footprints:
            positioned = tuple((x+center,z+z_origin) for x,z in footprint)
            for plane,domain in _ceiling_patches(recipe):
                section = positioned
                for a,b,d in domain:
                    section = _clip_polygon(section,lambda p: a*p[0]+b*p[1]-d)
                    if not section:
                        break
                if not section:
                    continue
                if plane[1] <= 0:
                    raise UnsupportedPart('ceiling patch must be a positive-Y height plane')
                lifted = tuple((x,(plane[3]-plane[0]*x-plane[2]*z)/plane[1],z) for x,z in section)
                attachments[plane_key(plane)].append(lifted)
    if _positive_feature_key(recipe):
        components = _positive_components(profile,recipe)
        planes = tuple(dict.fromkeys(p for c in components for p in c.planes))
        for plane,faces in _feature_sections(components,planes).items():
            attachments.setdefault(plane,[]).extend(faces)
    if recipe.get('source_support_shell_joins'):
        for plane,faces in _source_support_shell_join_regions(profile,recipe).items():
            attachments.setdefault(plane,[]).extend(faces)
    return attachments


def independent_source_boundary(triangles, profile, recipe=SOLID_SUPPORT_2X1):
    """Close actual raw source joins by removing only their attachment area.

    This reference is built from original facets, not candidate cell faces.
    Raw LDraw deliberately draws the shell roof through stud/support joins.
    Their exact material footprints must be removed, not treated as voids or
    duplicate boundaries in signed moments and independent section checks.
    """
    attachments = _source_attachment_regions(profile,{k:v for k,v in recipe.items() if k not in ('bar_web','bar_ribs')})
    directed_feature_contacts = {}
    if _positive_feature_key(recipe):
        components = _positive_components(profile,recipe)
        for plane in dict.fromkeys(face_plane(tri) for tri in triangles):
            # Trim only where ORIGINAL facets face into another positive
            # component or cut its strict interior. Same-facing exposed facets
            # and zero-area touches remain untouched, including source facets.
            blockers = [c for c in components
                        if min(dot(plane[:3],p)-plane[3] for p in c.vertices) <= 0
                        and max(dot(plane[:3],p)-plane[3] for p in c.vertices) > 0]
            for key,faces in _feature_sections(blockers,(plane,)).items():
                directed_feature_contacts.setdefault(key,[]).extend(faces)
    # Source facets are intersected exactly with actual roof intervals; a
    # clipped annular sector is never replaced by a filled disc or ideal arc.
    result = []
    for tri in triangles:
        plane = face_plane(tri)
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        other = [i for i in range(3) if i != axis]
        key = plane if plane in attachments else tuple(-v for v in plane)
        polygon = tuple(tuple(p[i] for i in other) for p in tri)
        contacts = [*attachments.get(key,()),*directed_feature_contacts.get(plane,())]
        if contacts:
            footprints = [tuple(tuple(p[i] for i in other) for p in footprint) for footprint in contacts]
            pieces = uncovered([polygon],footprints)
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


def prove_slope_source(root,entry,*,recipe=None):
    triangles,graph,colours = exact_source_triangles(root,entry)
    if recipe is None:
        paths = {node['path'] for node in graph['dependencies']}
        recipe = (TRIPLE_ROOF_45_1X2_BAR_WEB if 'source/ldraw/parts/3048b.dat' in paths else
                  TRIPLE_ROOF_45_1X2_NO_BAR if 'source/ldraw/parts/3048a.dat' in paths else
                  CONCAVE_ROOF_45_2X2 if 'source/ldraw/parts/3046.dat' in paths else
                  CORNER_ROOF_45_2X2 if 'source/ldraw/parts/3045.dat' in paths else
                  DOUBLE_ROOF_45_2X1_BAR_RIBS if 'source/ldraw/parts/s/3044bs01.dat' in paths else
                  DOUBLE_ROOF_45_2X1_NO_SUPPORT if 'source/ldraw/parts/3044a.dat' in paths else
                  DOUBLE_ROOF_45_2X2 if 'source/ldraw/parts/3043.dat' in paths else
                  ANNULAR_SUPPORT_33_3X4 if 'source/ldraw/parts/s/3297s01.dat' in paths else
                  ANNULAR_SUPPORT_33_3X2 if 'source/ldraw/parts/s/3298s01.dat' in paths else
                  ANNULAR_SUPPORT_2X4 if 'source/ldraw/parts/s/3037s01.dat' in paths else
                  ANNULAR_SUPPORT_2X3 if 'source/ldraw/parts/s/3038s01.dat' in paths else
                  ANNULAR_SUPPORT_2X2 if 'source/ldraw/parts/s/3039s01.dat' in paths else
                  SOLID_STUD_75_2X2_TALL if 'source/ldraw/parts/3684c.dat' in paths else
                  HOLLOW_STUD_75_2X2_TALL if 'source/ldraw/parts/s/3684s01.dat' in paths else
                  NO_SUPPORT_65_2X2_TALL if 'source/ldraw/parts/s/3678as01.dat' in paths else
                  NO_SUPPORT_2X1 if 'source/ldraw/parts/3040a.dat' in paths else SOLID_SUPPORT_2X1)
    profile = source_profile(root)
    cells = proposed_slope_cells(profile,recipe)
    attachment_faces = _source_attachment_regions(profile,recipe)
    attachment_regions = {}
    for plane,faces in attachment_faces.items():
        axis = next(i for i,v in enumerate(plane[:3]) if v)
        attachment_regions[plane] = [tuple(tuple(p[i] for i in range(3) if i != axis) for p in face)
                                     for face in faces]
    coverage = prove_source_faces(cells,triangles,
        attachment_planes=attachment_regions,attachment_regions=attachment_regions)
    # Re-pin after the exact proof so no source can change unnoticed mid-read.
    for node in graph['dependencies']:
        if digest(within(root,node['path'])) != node['sha256']:
            raise UnsupportedPart('source changed during slope proof')
    shapes = [cell.si_shape() for cell in cells]
    source_boundary = independent_source_boundary(triangles, profile,recipe)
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
        'source_moments':moments,'source_colours_ldraw':colours,'recipe':recipe,
        'reference_triangles_m':boundary_si,'reference_triangles_ldu':source_boundary,
        'source_graph':graph,'coverage':coverage,'closure':closure,'inertial':inertial,
        'material_policy':{'measured':False,'class':'intended_rigid_plastic_geometry_only',
            'density_and_friction':'existing nominal ABS policy, not material identification'},
        'bounds_m':[np.concatenate([np.asarray(s['vertices_m']) for s in shapes]).min(0).tolist(),
                    np.concatenate([np.asarray(s['vertices_m']) for s in shapes]).max(0).tolist()]}


def prove_2x1_source(root,entry):
    return prove_slope_source(root,entry,recipe=SOLID_SUPPORT_2X1)


def labelled_material_probes(proof):
    witnesses = [('cavity_air',(0,10,0),False),('between_wall_and_support_air',(5,10,-10),False),
        ('side_wall',(8,10,0),True),('flat_roof',(0,2,0),True),
        ('inclined_roof',(0,12,-20),True),('below_inclined_roof_air',(0,20,-20),False),
        ('support_core',(0,10,-10),True),('support_open_end',(0,23,-10),True),
        ('below_support_air',(0,25,-10),False),('above_clipped_support_roof',(0,5,-14),True),
        ('clipped_support_facet_material',(0,10,-13),True),('stud_material',(0,-2,0),True),
        ('beside_stud_air',(7,-2,0),False),('back_wall',(0,10,8),True),
        ('front_wall',(0,22,-28),True)]
    if not proof['recipe'].get('support_centres',(0,)):
        witnesses = [(label,point,False if label in ('support_core','support_open_end','clipped_support_facet_material') else expected)
                     for label,point,expected in witnesses]
    if proof['recipe']['support_radii'][1] and len(proof['recipe']['stud_centres']) >= 2:
        anchor = proof['recipe'].get('support_centres',(0,))[0]
        stud_centres = proof['recipe']['stud_centres']
        gap = (stud_centres[0]+stud_centres[1])//2
        witnesses = [('cavity_air',(0,10,0),False),('between_wall_and_tube_air',(anchor+10,10,-10),False),
            ('side_wall',(proof['recipe']['half_width']-2,10,0),True),('flat_roof',(0,2,0),True),
            ('inclined_roof',(0,12,-20),True),('below_inclined_roof_air',(12,20,-20),False),
            ('bore_core_air',(anchor,10,-10),False),('bore_flat_ceiling_material',(anchor,2,-10),True),
            ('tube_wall',(anchor+7,15,-10),True),('tube_open_end',(anchor+7,23,-10),True),
            ('below_tube_air',(anchor+7,25,-10),False),('clipped_tube_wall',(anchor,13,-17),True),
            ('sloped_bore_air',(anchor,13,-15),False),('bore_sloped_ceiling_material',(anchor,7,-15),True),
            ('stud_material',(stud_centres[0],-2,0),True),('between_studs_air',(gap,-2,0),False),
            ('back_wall',(0,10,8),True),('front_wall',(0,22,-28),True)]
        for center in proof['recipe'].get('support_centres',()):
            witnesses.extend([(f'bore_core_air_{center}',(center,15,-10),False),
                (f'tube_wall_{center}',(center+7,15,-10),True),
                (f'tube_end_{center}',(center+7,23,-10),True),
                (f'sloped_bore_ceiling_{center}',(center,7,-15),True)])
    if proof['recipe'] == ANNULAR_SUPPORT_33_3X2:
        witnesses = [('cavity_air',(0,10,0),False),('between_tubes_air',(0,21,-20),False),
            ('side_wall',(18,15,-25),True),('back_wall',(0,10,8),True),
            ('front_wall',(0,22,-48),True),('flat_roof',(0,2,0),True),
            ('above_inclined_roof_air',(0,8,-30),False),('inclined_roof_material',(12,12,-30),True),
            ('front_ledge_material',(0,19,-44),True),('front_reentrant_material',(0,19,-42),True),
            ('front_void_below_real_ledge',(0,21,-45),False),
            ('first_bore_air',(0,15,-10),False),('first_bore_flat_ceiling',(0,2,-10),True),
            ('first_tube_wall',(7,15,-10),True),('first_tube_end',(7,23,-10),True),
            ('second_bore_air',(0,20,-30),False),('second_bore_sloped_ceiling',(0,12,-30),True),
            ('second_tube_wall',(7,20,-30),True),('second_tube_end',(7,23,-30),True),
            ('second_clipped_wall',(0,19,-37),True),('second_sloped_bore_air',(0,19,-35),False),
            ('below_part_air',(7,25,-30),False),('stud_material',(10,-2,0),True),
            ('between_studs_air',(0,-2,0),False)]
    if proof['recipe'] == DOUBLE_ROOF_45_2X2:
        witnesses = [('cavity_air',(12,15,0),False),('bore_air',(0,15,0),False),
            ('tube_wall',(7,15,0),True),('tube_actual_end',(7,23,0),True),
            ('left_roof_material',(12,5,-3),True),('right_roof_material',(12,5,3),True),
            ('above_roof_air',(0,2,6),False),('below_left_roof_air',(12,15,-8),False),
            ('below_right_roof_air',(12,15,8),False),('side_wall',(18,18,0),True),
            ('front_wall',(0,22,-18),True),('back_wall',(0,22,18),True),
            ('bore_ridge_ceiling_material',(0,2,0),True),
            ('left_bore_ceiling_material',(0,7,-5),True),('right_bore_ceiling_material',(0,7,5),True),
            ('left_sloped_bore_air',(0,12,-5),False),('right_sloped_bore_air',(0,12,5),False),
            ('left_clipped_tube_wall',(0,12,-7),True),('right_clipped_tube_wall',(0,12,7),True),
            ('exterior_air',(22,18,0),False),('below_part_air',(7,25,0),False),
            ('above_stud_free_ridge_air',(0,-2,0),False)]
    if proof['recipe'] == CORNER_ROOF_45_2X2:
        witnesses = [('cavity_air',(0,10,0),False),('bore_air',(10,15,-10),False),
            ('left_tube_wall',(3,15,-10),True),('right_tube_wall',(17,15,-10),True),
            ('front_tube_wall',(10,15,-17),True),('back_tube_wall',(10,15,-3),True),
            ('tube_actual_end',(17,23,-10),True),('below_part_air',(17,25,-10),False),
            ('flat_roof_material',(0,2,0),True),('right_roof_material',(22,14,0),True),
            ('front_roof_material',(0,14,-22),True),('diagonal_roof_material',(22,14,-22),True),
            ('above_right_roof_air',(22,10,0),False),('above_front_roof_air',(0,10,-22),False),
            ('below_right_roof_air',(22,20,0),False),('below_front_roof_air',(0,20,-22),False),
            ('bore_corner_ceiling_material',(14,6,-14),True),('bore_corner_air',(14,12,-14),False),
            ('left_wall',(-8,15,0),True),('back_wall',(0,15,8),True),
            ('right_wall',(28,22,0),True),('front_wall',(0,22,-28),True),
            ('stud_material',(0,-2,0),True),('beside_stud_air',(7,-2,0),False),
            ('sloped_tube_roof_material',(17,9,-10),True),('sloped_tube_wall',(17,13,-10),True)]
    if proof['recipe'] == CONCAVE_ROOF_45_2X2:
        witnesses = [('cavity_air',(0,10,0),False),('bore_air',(10,15,-10),False),
            ('flat_roof_material',(0,2,0),True),('right_flat_wing',(20,2,0),True),
            ('front_flat_wing',(0,2,-20),True),('right_concave_roof',(24,7,-14),True),
            ('front_concave_roof',(14,7,-24),True),('above_valley_air',(20,5,-20),False),
            ('below_right_roof_air',(24,12,-14),False),('below_front_roof_air',(14,12,-24),False),
            ('left_tube_wall',(3,15,-10),True),('right_tube_wall',(17,15,-10),True),
            ('front_tube_wall',(10,15,-17),True),('diagonal_tube_wall',(15,15,-15),True),
            ('bore_corner_ceiling',(14,6,-14),True),('bore_corner_air',(14,12,-14),False),
            ('sloped_tube_wall',(15,11,-15),True),('tube_actual_end',(17,23,-10),True),
            ('below_part_air',(17,25,-10),False),('stud_right',(20,-2,0),True),
            ('stud_middle',(0,-2,0),True),('stud_front',(0,-2,-20),True),
            ('missing_fourth_stud_air',(20,-2,-20),False),('left_wall',(-8,15,0),True),
            ('back_wall',(0,15,8),True),('right_wall',(28,22,-20),True),
            ('front_wall',(20,22,-28),True),('exterior_air',(32,22,-10),False)]
    if proof['recipe'] == TRIPLE_ROOF_45_1X2_NO_BAR:
        witnesses = [('cavity_air',(0,20,0),False),('back_ridge_void_air',(0,10,5),False),
            ('back_ridge_ceiling_material',(0,7,5),True),('no_bottom_bar_air',(0,23,0),False),
            ('no_top_stud_air',(0,-2,10),False),('front_roof_material',(0,12,0),True),
            ('right_roof_material',(14,16,5),True),('left_roof_material',(-14,16,5),True),
            ('above_right_roof_air',(14,12,5),False),('above_front_roof_air',(0,8,0),False),
            ('below_roof_air',(0,18,0),False),('left_wall',(-18,22,0),True),
            ('right_wall',(18,22,0),True),('front_wall',(0,22,-8),True),
            ('back_wall',(0,22,8),True),('below_part_air',(0,25,0),False),
            ('exterior_air',(22,22,0),False),('back_apex_material',(0,2,9),True)]
    if proof['recipe'] == SOLID_STUD_75_2X2_TALL:
        witnesses = [('tube_bore_air',(0,50,-10),False),('tube_wall_after_Y39_join',(7,50,-10),True),
            ('tube_actual_Y72_end',(7,71,-10),True),('below_tall_part_air',(7,73,-10),False),
            ('no_fake_Y39_bore_cap',(0,40,-10),False),('outside_tube_facet_air',(8.1,50,-10),False),
            ('finite_shell_join_material',(7.8,6,-9.5),True),('sloped_bore_air',(0,31,-15),False),
            ('sloped_bore_ceiling_material',(0,27,-15),True),('front_cavity_air',(12,65,-24),False),
            ('literal_steep_roof_material',(12,40,-20),True),('above_literal_roof_air',(12,30,-20),False),
            ('left_tall_wall',(-18,50,-15),True),('right_tall_wall',(18,50,-15),True),
            ('front_wall',(0,70,-28),True),('back_wall',(0,30,8),True)]
        for center in (-10,10):
            witnesses.extend([(f'solid_stud_core_NO_BORE_{center}',(center,-2,0),True),
                (f'solid_stud_near_cap_{center}',(center,-3.9,0),True),
                (f'continuous_stud_body_material_{center}',(center,1,0),True),
                (f'cavity_below_body_roof_{center}',(center,5,0),False),
                (f'above_solid_stud_air_{center}',(center,-5,0),False)])
    if proof['recipe'] == HOLLOW_STUD_75_2X2_TALL:
        witnesses = [('tube_bore_air',(0,50,-10),False),('tube_wall_after_Y39_join',(7,50,-10),True),
            ('tube_actual_Y72_end',(7,71,-10),True),('below_tall_part_air',(7,73,-10),False),
            ('no_fake_Y39_bore_cap',(0,40,-10),False),('outside_tube_facet_air',(8.1,50,-10),False),
            ('finite_shell_join_material',(7.8,6,-9.5),True),('sloped_bore_air',(0,31,-15),False),
            ('sloped_bore_ceiling_material',(0,27,-15),True),('front_cavity_air',(12,65,-24),False),
            ('literal_steep_roof_material',(12,40,-20),True),('above_literal_roof_air',(12,30,-20),False),
            ('left_tall_wall',(-18,50,-15),True),('right_tall_wall',(18,50,-15),True),
            ('front_wall',(0,70,-28),True),('back_wall',(0,30,8),True)]
        for center in (-10,10):
            witnesses.extend([(f'hollow_stud_air_{center}',(center,-2,0),False),
                (f'stud_annular_wall_{center}',(center+5,-2,0),True),
                (f'original_blind_floor_{center}',(center,1,0),True),
                (f'cavity_below_blind_floor_{center}',(center,5,0),False),
                (f'above_open_stud_air_{center}',(center,-5,0),False)])
    if proof['recipe'] == NO_SUPPORT_65_2X2_TALL:
        witnesses = [('tall_cavity_air',(0,35,0),False),('no_centre_tube_air',(0,47,-10),False),
            ('front_cavity_near_bottom_air',(0,47,-25),False),('below_tall_part_air',(0,49,0),False),
            ('flat_roof_material',(0,2,0),True),('literal_inclined_roof_material',(0,26,-20),True),
            ('above_literal_outer_roof_air',(0,20,-20),False),('below_literal_inner_roof_air',(0,35,-20),False),
            ('left_tall_wall',(-18,30,-15),True),('right_tall_wall',(18,30,-15),True),
            ('front_wall',(0,46,-28),True),('back_wall',(0,20,8),True),
            ('left_stud',(-10,-2,0),True),('right_stud',(10,-2,0),True),
            ('between_studs_air',(0,-2,0),False),('beyond_tall_side_air',(22,30,-15),False)]
    if proof['recipe'] == ANNULAR_SUPPORT_33_3X4:
        witnesses = [('cavity_air',(0,10,0),False),('between_tube_rows_air',(0,21,-20),False),
            ('wide_side_wall',(38,15,-25),True),('back_wall',(0,10,8),True),
            ('front_wall',(0,22,-48),True),('front_ledge_material',(0,19,-44),True),
            ('front_void_below_real_ledge',(0,21,-45),False),('roof_material',(32,12,-30),True),
            ('sloped_cavity_air',(32,20,-30),False),('between_studs_air',(0,-2,0),False)]
        for center,z in _support_origins(proof['recipe']):
            witnesses.extend([(f'bore_air_{center}_{z}',(center,20,z),False),
                (f'tube_wall_{center}_{z}',(center+7,20,z),True),
                (f'tube_end_{center}_{z}',(center+7,23,z),True),
                (f'below_tube_air_{center}_{z}',(center+7,25,z),False),
                (f'bore_ceiling_material_{center}_{z}',(center,2 if z == -10 else 12,z),True)])
        for center in proof['recipe']['stud_centres']:
            witnesses.append((f'actual_stud_{center}',(center,-2,0),True))
    if proof['recipe'] == DOUBLE_ROOF_45_2X1_NO_SUPPORT:
        witnesses = [('ridge_cavity_air',(0,10,0),False),('no_bottom_support_air',(0,23,0),False),
            ('left_cavity_air',(0,15,-8),False),('right_cavity_air',(0,15,8),False),
            ('left_roof_material',(0,5,-3),True),('right_roof_material',(0,5,3),True),
            ('ridge_ceiling_material',(0,2,0),True),('above_roof_air',(0,2,6),False),
            ('left_wall',(-8,18,0),True),('right_wall',(8,18,0),True),
            ('front_wall',(0,22,-18),True),('back_wall',(0,22,18),True),
            ('below_part_air',(0,25,0),False),('no_top_stud_air',(0,-2,0),False),
            ('exterior_air',(12,22,0),False)]
    if 'bar_web' in proof['recipe']:
        witnesses = [('bar_core',(0,22,0),True),('bar_left_end',(-3.8,22,0),True),
            ('bar_right_end',(3.8,22,0),True),('bar_near_actual_bottom',(0,23.9,0),True),
            ('bar_facet_outside_air',(3.9,22,1),False),('beyond_bar_end_air',(4.1,22,0),False),
            ('web_back_upper',(0,10,5),True),('web_back_lower',(0,18,5),True),
            ('web_front_lower',(0,18,-3),True),('beside_web_air',(1.2,18,5),False),
            ('below_web_beside_bar_air',(0,20,5),False),('above_web_and_roof_air',(0,8,0),False),
            ('bar_web_overlap',(0,17,0),True),('below_part_air',(0,25,0),False),
            ('roof_material',(0,12,0),True),('back_wall',(0,22,8),True),
            ('right_wall',(18,22,0),True),('left_wall',(-18,22,0),True),
            ('front_wall',(0,22,-8),True),('cavity_air',(8,22,0),False),
            ('no_top_stud_air',(0,-2,10),False)]
    if 'bar_ribs' in proof['recipe']:
        witnesses = [('bar_core',(0,22,0),True),('bar_front_end',(0,22,-3.8),True),
            ('bar_back_end',(0,22,3.8),True),('beyond_bar_end_air',(0,22,4.1),False),
            ('bar_facet_outside_air',(1,22,3.9),False),('left_rib',(-4,10,0),True),
            ('right_rib',(4,10,0),True),('left_rib_roof_join',(-4,4.75,.5),True),
            ('right_rib_roof_join',(4,4.75,.5),True),('below_left_rib_air',(-4,20,0),False),
            ('below_right_rib_air',(4,20,0),False),('beside_left_rib_air',(-4,10,1.2),False),
            ('beside_right_rib_air',(4,10,-1.2),False),('left_wall',(-8,18,0),True),
            ('right_wall',(8,18,0),True),('front_wall',(0,22,-18),True),
            ('back_wall',(0,22,18),True),('cavity_air',(4,22,10),False),
            ('above_ridge_air',(0,-1,0),False),('below_part_air',(0,25,0),False)]
    rows = []
    for label,point,expected in witnesses:
        candidate = any(all(dot(plane[:3],point) <= plane[3] for plane in cell.planes) for cell in proof['cells'])
        p = np.asarray(point) @ np.asarray(FRAME).T*LDU
        winding = _solid_angle_winding(proof['reference_triangles_m'],p)
        rows.append({'label':label,'point_ldu':point,'expected_material':expected,
            'candidate_material':candidate,'independent_source_boundary_winding':winding,
            'passed':bool(candidate == expected and abs(winding-int(expected)) < 1e-8)})
    return {'status':'passed' if all(r['passed'] for r in rows) else 'failed','probes':rows}


def _assert_nominal_rigid_metadata(entry):
    """Keep physical/material exclusions, without treating printed ink names as substrate.

    This is the existing unmeasured nominal rigid-plastic policy, not material
    identification. Only an explicit pattern_of print with a Pattern tail may
    distinguish its physical description prefix from its graphic description.
    Structural fields/flags always take precedence over that narrow exception.
    """
    reason = 'unsupported nonrigid/mixed-material/actual-thickness slope policy'
    flags = ('assembly','is_assembly','assembled','is_assembled','mixed_material','is_mixed_material',
             'flexible','is_flexible','nonrigid','is_nonrigid','contains_metal','contains_rubber')
    if any(entry.get(key) for key in flags):
        raise UnsupportedPart(reason)
    if any(entry.get(key) is False for key in ('rigid','is_rigid','rigid_material_supported')):
        raise UnsupportedPart(reason)
    blocked = r'(?i)rubber|flexible|non.?rigid|metal|steel|electric|mixed|multi.?material|assembly|assembled|shortcut|sticker|tyre|tire|spring|magnet'
    structural = ' '.join(str(entry.get(key,'')) for key in
        ('family','ldraw_org','tags','material','materials','material_type','body_material','decoration'))
    if re.search(blocked,structural):
        raise UnsupportedPart(reason)
    description = entry.get('description','')
    relation = entry.get('base_part_relationship')
    if (entry.get('decoration') == 'print' and isinstance(relation,dict)
            and relation.get('kind') == 'pattern_of' and re.search(r'(?i)\bpattern\s*$',description)):
        description = re.split(r'(?i)\s+with\s+',description,maxsplit=1)[0]
    if re.search(blocked,description):
        raise UnsupportedPart(reason)


def convert_hollow_prism_source(root,entry,*,maximum_samples=43):
    """Explicit new staged path; never borrows canonical XML geometry/physics."""
    part_id = entry['part_id']
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',part_id) or part_id in ('.','..'):
        raise UnsupportedPart('invalid part ID')
    _assert_nominal_rigid_metadata(entry)
    proof = prove_slope_source(root,entry)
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
            'source_geometric_contract':{
                'void_partition_components':len(proof['recipe'].get('cavity_polyhedra',proof['recipe'].get('cavity_profiles',(None,)))),
                'void_partition_rule':'disjoint_convex_open_voids_never_a_cavity_hull',
                'outer_partition_components':len(proof['recipe'].get('outer_polyhedra',(None,))),
                'support_origins_xz_ldu':[list(p) for p in _support_origins(proof['recipe'])],
                'stud_origins_xz_ldu':[list(p) for p in _stud_origins(proof['recipe'])],
                **({'stud_radii_ldu':list(proof['recipe']['stud_radii']),
                    'stud_bore_termination':('original_source_body_roof_Y0_blind_floor_retained'
                        if proof['recipe']['stud_radii'][1] else 'NO_BORE_solid_studs')}
                   if 'stud_radii' in proof['recipe'] else {}),
                **({'support_y_bounds_ldu':list(proof['recipe']['support_y_bounds'])}
                   if 'support_y_bounds' in proof['recipe'] else {}),
                **({'raw_support_shell_joins':'finite_exact_positive_operand_shell_intersection_and_actual_cancelled_interfaces'}
                   if proof['recipe'].get('source_support_shell_joins') else {}),
                'ceiling_segments_ldu':[[low,high,list(plane)] for low,high,plane in _ceiling_segments(proof['recipe'])],
                'ceiling_patches_ldu':[{'plane':list(plane),'xz_halfspaces':[list(p) for p in domain]}
                    for plane,domain in _ceiling_patches(proof['recipe'])],
                'actual_material_attachment_footprints_checked':True,
                **({'positive_internal_features':['literal_source_faceted_stadium_bar',
                        'full_triangular_web' if 'bar_web' in proof['recipe'] else 'both_roof_clipped_horizontal_ribs'],
                    'positive_feature_union':'exact_disjoint_overlap_subtraction_and_operand_plane_conformity',
                    'source_join_trimming':'original_facets_only_strict_positive_component_interiors_or_opposed_contacts'}
                   if _positive_feature_key(proof['recipe']) else {})},
            'material_probes':probes,
            'independent_source_boundary_closure':proof['closure'],
            'independent_source_mass_COM_full_tensor':proof['source_moments'],
            'retained_legacy_float_union_diagnostic':legacy,
            'rust_dynamics':{'status':'not_run'}}}
    validate_manifest(part)
    return part
