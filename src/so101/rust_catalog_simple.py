"""#260 minimal-primitive collision bodies for source-proved slope parts.

Replaces the long-plane annulus partition (which produced near-concurrent
sliver cells) with a deliberately small representation:

* shell: the 2D outer-minus-cavity profile is split into a few convex
  polygons (exact rationals, ear clipping + greedy convex merging) and each
  is extruded over the FULL part width; the cavity profile is extruded only
  across the two 4-LDU side walls. Axis-aligned pieces become boxes.
* solid studs: one native cylinder each (chord deviation reported).
* hollow studs / underside tubes: one prism per source facet, bounded ONLY by
  that facet's own outer face, inner face and two radial planes through the
  matching source vertices, then intersected with the convex cavity. No
  extended partition planes, so no slivers.
  Variant 'native_tube' additionally replaces the unclipped lower tube band
  and hollow studs with the engine's annular_tube kind (requires a legophys
  build that accepts annular_tube; the pinned 0.4.0 binary does not).

A faceted twin (studs as their literal 16-facet source prisms) is checked
EXACTLY against the old source-proved cells: pairwise disjoint, every new
cell inside the union of proved cells, and equal total volume. Hence the
faceted twin is the identical solid; the native variant differs only by the
analytic cylinder-versus-facet chord regions that are reported.
"""
from __future__ import annotations

from fractions import Fraction as F
import math

import numpy as np

from so101.rust_catalog import UnsupportedPart
from so101.rust_catalog_prism import ExactCell, convex_prism, dot
from so101 import rust_catalog_slope as slope

LDU_M = 0.0004


# ---------------------------------------------------------------- 2D helpers
def _area2(poly):
    return sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(poly, (*poly[1:], poly[0])))


def _cross(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])


def _drop_collinear(poly):
    poly = list(poly)
    changed = True
    while changed and len(poly) > 3:
        changed = False
        for i in range(len(poly)):
            if _cross(poly[i-1], poly[i], poly[(i+1) % len(poly)]) == 0:
                del poly[i]
                changed = True
                break
    return tuple(poly)


def _strictly_convex(poly):
    n = len(poly)
    return n >= 3 and all(_cross(poly[i-1], poly[i], poly[(i+1) % n]) > 0 for i in range(n))


def _point_in_triangle(p, a, b, c):
    return _cross(a, b, p) >= 0 and _cross(b, c, p) >= 0 and _cross(c, a, p) >= 0


def _ear_clip(poly):
    poly = list(poly)
    triangles = []
    while len(poly) > 3:
        for i in range(len(poly)):
            a, b, c = poly[i-1], poly[i], poly[(i+1) % len(poly)]
            if _cross(a, b, c) <= 0:
                continue
            if any(_point_in_triangle(p, a, b, c) for p in poly if p not in (a, b, c)):
                continue
            triangles.append((a, b, c))
            del poly[i]
            break
        else:
            raise UnsupportedPart('ear clipping failed on simple profile polygon')
    triangles.append(tuple(poly))
    return triangles


def _merge(p, q):
    """Union of two CCW convex polygons sharing one edge, or None."""
    for i in range(len(p)):
        a, b = p[i], p[(i+1) % len(p)]
        for j in range(len(q)):
            if q[j] == b and q[(j+1) % len(q)] == a:
                # walk p from b to a, then q from a to b
                path = [p[(i+1+k) % len(p)] for k in range(len(p))]          # b ... a
                path += [q[(j+1+k) % len(q)] for k in range(1, len(q)-1)]   # after a ... before b
                merged = _drop_collinear(path)
                return merged if _strictly_convex(merged) else None
    return None


def convex_decomposition(poly):
    """Few convex pieces covering a simple CCW polygon exactly."""
    poly = _drop_collinear(poly)
    if _area2(poly) <= 0:
        raise UnsupportedPart('profile polygon must be CCW with positive area')
    if _strictly_convex(poly):
        return [poly]
    pieces = [_drop_collinear(t) for t in _ear_clip(poly)]
    while True:
        best = None
        for i in range(len(pieces)):
            for j in range(i+1, len(pieces)):
                merged = _merge(pieces[i], pieces[j])
                if merged is not None:
                    score = _area2(merged)
                    if best is None or score > best[0]:
                        best = (score, i, j, merged)
        if best is None:
            break
        _, i, j, merged = best
        pieces = [p for k, p in enumerate(pieces) if k not in (i, j)] + [merged]
    if sum(_area2(p) for p in pieces) != _area2(poly):
        raise UnsupportedPart('convex decomposition does not preserve exact area')
    return pieces


def _polygon_difference_simple(outer, holes):
    """outer minus holes that open onto the outer boundary -> one simple polygon."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    region = Polygon([tuple(map(float, p)) for p in outer]).difference(
        unary_union([Polygon([tuple(map(float, p)) for p in h]) for h in holes]))
    if region.geom_type != 'Polygon' or region.interiors:
        raise UnsupportedPart('shell profile is not one simple polygon')
    ring = list(region.exterior.coords)[:-1]
    poly = tuple((F(x), F(y)) for x, y in ring)
    if any(v.denominator != 1 for p in poly for v in p):
        raise UnsupportedPart('non-integral shell profile vertex; refuse float boolean')
    if _area2(poly) < 0:
        poly = tuple(reversed(poly))
    expected = abs(_area2(tuple(map(lambda p: tuple(map(F, p)), outer))))
    expected -= sum(abs(_area2(tuple(map(lambda p: tuple(map(F, p)), h)))) for h in holes)
    if _area2(poly) != expected:
        raise UnsupportedPart('shell profile boolean changed exact area')
    return poly


def _union_simple(polys):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    region = unary_union([Polygon([tuple(map(float, p)) for p in h]) for h in polys])
    if region.geom_type != 'Polygon' or region.interiors:
        raise UnsupportedPart('cavity union is not one simple polygon')
    poly = tuple((F(x), F(y)) for x, y in list(region.exterior.coords)[:-1])
    if any(v.denominator != 1 for p in poly for v in p):
        raise UnsupportedPart('non-integral cavity union vertex')
    return poly if _area2(poly) > 0 else tuple(reversed(poly))


# ---------------------------------------------------------------- 3D pieces
def _ccw(poly):
    return tuple(poly) if _area2(poly) > 0 else tuple(reversed(poly))


def _facet_wedges(profile, center, z_origin, outer, inner, low, high):
    """One prism per source facet: own outer/inner faces + two radial planes."""
    cells = []
    n = len(profile)
    for i in range(n):
        p, q = profile[i], profile[(i+1) % n]
        quad = ((inner*p[0]+center, inner*p[1]+z_origin), (outer*p[0]+center, outer*p[1]+z_origin),
                (outer*q[0]+center, outer*q[1]+z_origin), (inner*q[0]+center, inner*q[1]+z_origin))
        cells.append(convex_prism(_ccw(quad), low, high, axis=1))
    return cells


def _faceted_disc(profile, center, z_origin, radius, low, high):
    return convex_prism([(radius*x+center, radius*z+z_origin) for x, z in profile], low, high, axis=1)


def _is_box(cell):
    vs = cell.vertices
    if len(vs) != 8:
        return False
    lo = tuple(min(v[i] for v in vs) for i in range(3))
    hi = tuple(max(v[i] for v in vs) for i in range(3))
    return all(all(v[i] in (lo[i], hi[i]) for i in range(3)) for v in vs)


def _cell_shape(cell):
    if _is_box(cell):
        vs = cell.vertices
        lo = [min(v[i] for v in vs) for i in range(3)]
        hi = [max(v[i] for v in vs) for i in range(3)]
        centre = [(lo[i]+hi[i])/2 for i in range(3)]
        half = [(hi[i]-lo[i])/2 for i in range(3)]
        # LDraw (x,y,z) -> body (x,z,-y)
        return {'kind': 'box', 'pose': {'xyz': [float(centre[0]*F(LDU_M).limit_denominator()) if False else float(centre[0]/2500),
                                                float(centre[2]/2500), float(-centre[1]/2500)],
                                        'quat': [1., 0., 0., 0.]},
                'half_extents_m': [float(half[0]/2500), float(half[2]/2500), float(half[1]/2500)]}
    return cell.si_shape()


def _cylinder(center, z_origin, radius, low, high):
    mid, half = F(low+high, 2), F(high-low, 2)
    return {'kind': 'cylinder', 'pose': {'xyz': [float(F(center)/2500), float(F(z_origin)/2500), float(-mid/2500)],
                                         'quat': [1., 0., 0., 0.]},
            'radius_m': float(F(radius)/2500), 'half_length_m': float(half/2500)}


def _annular(center, z_origin, outer, inner, low, high):
    mid, half = F(low+high, 2), F(high-low, 2)
    return {'kind': 'annular_tube', 'axis': '+Z',
            'pose': {'xyz': [float(F(center)/2500), float(F(z_origin)/2500), float(-mid/2500)],
                     'quat': [1., 0., 0., 0.]},
            'outer_radius_m': float(F(outer)/2500), 'inner_radius_m': float(F(inner)/2500),
            'half_length_m': float(half/2500)}


# ---------------------------------------------------------------- builder
def build(proof, profile, *, variant='pinned'):
    """Return dict(cells=faceted twin ExactCells, shapes=manifest shapes, roles=...)."""
    recipe = proof['recipe']
    if variant not in ('pinned', 'native_tube'):
        raise ValueError(variant)
    if 'outer_profile' not in recipe and 'half_width' in recipe:
        recipe = {**recipe, 'outer_profile': ((0, -10), (20, -30), (24, -30), (24, 10), (0, 10)),
                  'cavity_profiles': (((4, -10), (20, -26), (24, -26), (24, 6), (4, 6)),)}
    twin, shapes, roles = [], [], []

    def add(cell, shape, role):
        twin.append(cell)
        shapes.append(shape)
        roles.append(role)

    if 'outer_profile' not in recipe:
        # Non-prism bodies (e.g. 3048a triple roof): keep proved cells as-is.
        for cell in proof['cells']:
            add(cell, _cell_shape(cell), 'unchanged_source_proved_cell')
        return {'cells': twin, 'shapes': shapes, 'roles': roles, 'extra_native': []}

    width = F(recipe['half_width'])
    outer = tuple(tuple(map(F, p)) for p in recipe['outer_profile'])
    cavities = [tuple(tuple(map(F, p)) for p in c) for c in recipe['cavity_profiles']]
    cavity_cells = [convex_prism(c, 4-width, width-4) for c in cavities]
    # shell: outer-minus-cavity profile over full width
    for piece in convex_decomposition(_polygon_difference_simple(outer, cavities)):
        cell = convex_prism(piece, -width, width)
        add(cell, _cell_shape(cell), 'shell_full_width')
    # side walls: cavity profile across the two 4-LDU walls
    for piece in convex_decomposition(_union_simple(cavities)):
        for lo, hi in ((-width, 4-width), (width-4, width)):
            cell = convex_prism(piece, lo, hi)
            add(cell, _cell_shape(cell), 'side_wall')
    # underside tubes / solid pins
    radius, bore = map(F, recipe.get('support_radii', (0, 0)))
    low, high = map(F, recipe.get('support_y_bounds', (4, 24)))
    extra_native = []
    for cx, cz in slope._support_origins(recipe):
        if not radius:
            continue
        if not bore:
            raise UnsupportedPart('solid underside pin not handled by #260 builder')
        wedges = []
        for wedge in _facet_wedges(profile, F(cx), F(cz), radius, bore, low, high):
            pieces = [p for cav in cavity_cells if (p := wedge.intersect(cav)) is not None]
            if len(pieces) != 1:
                raise UnsupportedPart('tube facet prism is not inside exactly one convex cavity')
            wedges.append(pieces[0])
        if variant == 'native_tube':
            # native annulus for the band below the highest ceiling point over
            # the footprint; own-facet clipped prisms keep only the top band.
            top = max(min(v[1] for v in w.vertices) for w in wedges)
            for wedge in wedges:
                band = wedge.clip((0, 1, 0, top))   # keep y <= top
                if band is not None:
                    add(band, _cell_shape(band), 'tube_top_band_own_facet_prism')
            lower = [w.clip((0, -1, 0, -top)) for w in wedges]   # keep y >= top
            for cell in lower:
                twin.append(cell)   # faceted twin of the native lower band
            extra_native.append({'shape': _annular(cx, cz, radius, bore, top, high),
                                 'twin_index_range': (len(twin)-len(lower), len(twin)),
                                 'role': 'tube_native_annular_lower_band'})
        else:
            for wedge in wedges:
                add(wedge, _cell_shape(wedge), 'tube_own_facet_prism')
    # studs
    stud_radius, stud_bore = map(F, recipe.get('stud_radii', (6, 0)))
    for cx, cz in slope._stud_origins(recipe):
        if stud_bore:
            wedges = _facet_wedges(profile, F(cx), F(cz), stud_radius, stud_bore, -4, 0)
            if variant == 'native_tube':
                start = len(twin)
                twin.extend(wedges)
                extra_native.append({'shape': _annular(cx, cz, stud_radius, stud_bore, -4, 0),
                                     'twin_index_range': (start, len(twin)), 'role': 'hollow_stud_native_annular'})
            else:
                for wedge in wedges:
                    add(wedge, _cell_shape(wedge), 'hollow_stud_own_facet_prism')
        else:
            disc = _faceted_disc(profile, F(cx), F(cz), stud_radius, -4, 0)
            twin.append(disc)
            extra_native.append({'shape': _cylinder(cx, cz, stud_radius, -4, 0),
                                 'twin_index_range': (len(twin)-1, len(twin)), 'role': 'solid_stud_native_cylinder'})
    return {'cells': twin, 'shapes': shapes, 'roles': roles, 'extra_native': extra_native}


def manifest_shapes(built):
    shapes = list(built['shapes'])
    roles = list(built['roles'])
    for extra in built['extra_native']:
        shapes.append(extra['shape'])
        roles.append(extra['role'])
    return shapes, roles


# ---------------------------------------------------------------- checks
def exact_equivalence(new_cells, proved_cells):
    """Faceted twin == proved solid: disjoint, contained, equal volume."""
    for i, a in enumerate(new_cells):
        for b in new_cells[:i]:
            overlap = a.intersect(b)
            if overlap is not None and overlap.volume != 0:
                raise UnsupportedPart(f'new cells {i} overlaps another cell')
    for i, a in enumerate(new_cells):
        inside = sum((p.volume for b in proved_cells if (p := a.intersect(b)) is not None), F(0))
        if inside != a.volume:
            raise UnsupportedPart(f'new cell {i} leaves the source-proved solid')
    total_new = sum((c.volume for c in new_cells), F(0))
    total_old = sum((c.volume for c in proved_cells), F(0))
    if total_new != total_old:
        raise UnsupportedPart('new faceted volume differs from source-proved volume')
    return {'pairwise_disjoint': True, 'every_cell_inside_proved_solid': True,
            'volume_ldu3_exact': str(total_new), 'equal_to_proved_volume': True}


def facet_chord_bound(profile, radius):
    """Max radial gap between the true circle and the literal source facets."""
    radius = F(radius)
    worst = 0.
    for p, q in zip(profile, (*profile[1:], profile[0])):
        a = (float(radius*p[0]), float(radius*p[1]))
        b = (float(radius*q[0]), float(radius*q[1]))
        # distance from centre to the facet line
        edge = (b[0]-a[0], b[1]-a[1])
        apothem = abs(a[0]*edge[1]-a[1]*edge[0])/math.hypot(*edge)
        worst = max(worst, float(radius)-apothem, abs(math.hypot(*a)-float(radius)))
    area_polygon = abs(float(_area2(tuple((radius*x, radius*z) for x, z in profile))))/2
    return {'radius_ldu': float(radius), 'max_radial_gap_ldu': worst, 'max_radial_gap_mm': worst*0.4,
            'circle_minus_facet_area_ldu2': math.pi*float(radius)**2-area_polygon}


def _poly_moments(cell):
    """volume, first, second moments in LDU by tetra decomposition (floats)."""
    vs = [tuple(map(float, v)) for v in cell.vertices]
    interior = np.mean(np.array(vs), axis=0)
    volume, first, second = 0., np.zeros(3), np.zeros((3, 3))
    for face in cell.faces:
        pts = [np.array(list(map(float, p))) for p in face]
        for k in range(1, len(pts)-1):
            tet = np.vstack((interior, pts[0], pts[k], pts[k+1]))
            v = abs(np.linalg.det((tet[1:]-tet[0]).T))/6
            total = tet.sum(0)
            volume += v
            first += v*total/4
            second += v*(tet.T @ tet+np.outer(total, total))/20
    return volume, first, second


def _cylinder_moments(cx, cy_mid, cz, radius, half, bore=0.):
    """Y-axial cylinder/annulus in LDU: volume, first, second moments."""
    h = 2*half
    def solid(r):
        v = math.pi*r*r*h
        c = np.array([cx, cy_mid, cz])
        cov = np.diag([r*r/4, h*h/12, r*r/4])
        return v, v*c, v*(cov+np.outer(c, c))
    v, f, s = solid(radius)
    if bore:
        v2, f2, s2 = solid(bore)
        v, f, s = v-v2, f-f2, s-s2
    return v, f, s


def native_inertial(built, density=1050.):
    """Mass properties of the ACTUAL native representation (cylinders round)."""
    volume, first, second = 0., np.zeros(3), np.zeros((3, 3))
    covered = set()
    for extra in built['extra_native']:
        covered.update(range(*extra['twin_index_range']))
        s = extra['shape']
        cx, cz, mid = s['pose']['xyz'][0]*2500, s['pose']['xyz'][1]*2500, -s['pose']['xyz'][2]*2500
        if s['kind'] == 'cylinder':
            v, f, q = _cylinder_moments(cx, mid, cz, s['radius_m']*2500, s['half_length_m']*2500)
        else:
            v, f, q = _cylinder_moments(cx, mid, cz, s['outer_radius_m']*2500, s['half_length_m']*2500,
                                        s['inner_radius_m']*2500)
        volume, first, second = volume+v, first+f, second+q
    for i, cell in enumerate(built['cells']):
        if i in covered:
            continue
        v, f, q = _poly_moments(cell)
        volume, first, second = volume+v, first+f, second+q
    # LDraw (x,y,z) -> body (x,z,-y), metres
    T = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)*LDU_M
    volume_m = volume*LDU_M**3
    center = T @ (first/volume)
    second_m = T @ (second/volume) @ T.T
    covariance = second_m-np.outer(center, center)
    mass = density*volume_m
    tensor = mass*(np.trace(covariance)*np.eye(3)-covariance)
    from scipy.spatial.transform import Rotation
    diagonal, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return {'mass_kg': mass, 'center_of_mass_m': center.tolist(),
            'principal_axes_wxyz': Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
            'diagonal_kg_m2': diagonal.tolist(), 'tensor_kg_m2': tensor.tolist(),
            'solid_volume_m3': volume_m, 'density_kg_m3': density, 'measured': False,
            'model': 'nominal_uniform_ABS_minimal_primitives_native_cylinders_analytic'}
