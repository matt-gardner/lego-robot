"""Exact bounded convex partitions for source-proved hollow prisms.

This is geometry, not an LDraw Boolean interpreter or a material policy. All
coordinates enter as raw decimal strings/integers/Fractions. No snapping,
jitter, fitted circles or floating point topology decisions are used.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key, lru_cache
import math

from so101.rust_catalog import UnsupportedPart


def rational(value):
    if not isinstance(value, (str, int, Fraction)):
        raise UnsupportedPart("exact geometry requires raw decimal tokens, not floats")
    return Fraction(value)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def plane_key(plane):
    """Integer oriented halfspace n.p <= d; positive rescaling only."""
    values = tuple(rational(v) for v in plane)
    if len(values) != 4 or not any(values[:3]):
        raise UnsupportedPart("invalid exact plane")
    common = math.lcm(*(v.denominator for v in values))
    values = tuple(int(v*common) for v in values)
    divisor = math.gcd(*values)
    return tuple(v//divisor for v in values)


def face_plane(face):
    normal = cross(sub(face[1], face[0]), sub(face[2], face[0]))
    return plane_key((*normal, dot(normal, face[0])))


def _clean(poly):
    poly = list(dict.fromkeys(poly))
    changed = True
    while changed and len(poly) >= 3:
        changed = False
        for i in range(len(poly)):
            a, b, c = poly[i-1], poly[i], poly[(i+1) % len(poly)]
            u, v = sub(b, a), sub(c, b)
            collinear = (cross(u, v) == (0, 0, 0) if len(a) == 3 else u[0]*v[1] == u[1]*v[0])
            if collinear:
                poly.pop(i)
                changed = True
                break
    return tuple(poly) if len(poly) >= 3 else ()


def _clip_polygon(poly, signed_distance):
    """Sutherland-Hodgman, including intersections evaluated as rationals."""
    distances = tuple(signed_distance(p) for p in poly)
    if max(distances) <= 0:
        return poly
    if min(distances) >= 0:
        return ()
    output = []
    for a, b, da, db in zip(poly, (*poly[1:], poly[0]), distances, (*distances[1:],distances[0])):
        if da <= 0:
            output.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da/(da-db)
            output.append(tuple(x+t*(y-x) for x, y in zip(a, b)))
    return _clean(output)


def _ordered_cap(vertices, normal):
    """Exact cyclic order projected onto a nondegenerate coordinate plane."""
    vertices = sorted(set(vertices))
    axis = next(i for i, v in enumerate(normal) if v)
    other = [i for i in range(3) if i != axis]
    center = tuple(sum(p[i] for p in vertices)/len(vertices) for i in other)

    def compare(a, b):
        u = tuple(a[i]-c for i, c in zip(other, center))
        v = tuple(b[i]-c for i, c in zip(other, center))
        upper_u = u[1] > 0 or (u[1] == 0 and u[0] >= 0)
        upper_v = v[1] > 0 or (v[1] == 0 and v[0] >= 0)
        if upper_u != upper_v:
            return -1 if upper_u else 1
        det = u[0]*v[1]-u[1]*v[0]
        return -1 if det > 0 else (1 if det < 0 else 0)

    result = _clean(sorted(vertices, key=cmp_to_key(compare)))
    if result and dot(cross(sub(result[1], result[0]), sub(result[2], result[0])), normal) < 0:
        result = tuple(reversed(result))
    return result


@dataclass(frozen=True)
class ExactCell:
    """Closed convex polyhedron with outward oriented, exact planar faces."""
    faces: tuple

    @property
    def vertices(self):
        return tuple(sorted({p for face in self.faces for p in face}))

    @property
    def planes(self):
        return tuple(dict.fromkeys(face_plane(face) for face in self.faces))

    @property
    def volume(self):
        return sum(dot(face[0], cross(face[i], face[i+1]))/6
                   for face in self.faces for i in range(1, len(face)-1))

    def validate(self):
        vertices = self.vertices
        edges = Counter((a, b) for f in self.faces for a, b in zip(f, (*f[1:], f[0])))
        if (not self.faces or self.volume <= 0 or
                any(count != 1 or edges[(b, a)] != 1 for (a, b), count in edges.items())):
            raise UnsupportedPart("exact cell is not a positive closed oriented manifold")
        for face in self.faces:
            n = face_plane(face)
            if any(dot(n[:3], p) != n[3] for p in face):
                raise UnsupportedPart("nonplanar exact cell face")
            if any(dot(n[:3], p) > n[3] for p in vertices):
                raise UnsupportedPart("nonconvex exact cell")
        return self

    def clip(self, plane):
        """Intersect with a closed halfspace, discarding zero-volume contacts."""
        n = plane_key(plane)
        distances = [dot(n[:3], p)-n[3] for p in self.vertices]
        if min(distances) >= 0:
            return None
        if max(distances) <= 0:
            return self
        faces, cuts = [], []
        for face in self.faces:
            clipped = _clip_polygon(face, lambda p: dot(n[:3], p)-n[3])
            if clipped:
                faces.append(clipped)
                cuts.extend(p for p in clipped if dot(n[:3], p) == n[3])
        cap = _ordered_cap(cuts, n[:3])
        if not cap:
            raise UnsupportedPart("nonclosed exact clipping cut")
        return ExactCell(tuple([*faces, cap])).validate()

    def intersect(self, other):
        result = self
        for plane in other.planes:
            result = result.clip(plane)
            if result is None:
                return None
        return result

    def subtract(self, other):
        """Disjoint convex partition of self minus other, with no voxelization."""
        inside, outside = self, []
        for plane in other.planes:
            piece = inside.clip(tuple(-v for v in plane))
            if piece is not None:
                outside.append(piece)
            inside = inside.clip(plane)
            if inside is None:
                break
        return outside

    def si_shape(self):
        # LDraw -> right-handed Z-up; convert exactly once at the native edge.
        points = [[float(x/2500), float(z/2500), float(-y/2500)] for x, y, z in self.vertices]
        return {"kind": "convex_hull", "vertices_m": points,
                "pose": {"xyz": [0., 0., 0.], "quat": [1., 0., 0., 0.]}}


def convex_prism(profile, low, high, *, axis=0):
    """Extrude a strictly convex CCW rational profile along one positive axis."""
    profile = tuple(tuple(rational(v) for v in row) for row in profile)
    low, high = rational(low), rational(high)
    if axis not in (0, 1, 2) or low >= high or len(profile) < 3 or any(len(p) != 2 for p in profile):
        raise UnsupportedPart("invalid exact prism")
    for a, b, c in zip(profile, (*profile[1:], profile[0]), (*profile[2:], *profile[:2])):
        u, v = sub(b, a), sub(c, b)
        if u[0]*v[1]-u[1]*v[0] <= 0:
            raise UnsupportedPart("prism profile must be strictly convex CCW")
    other = [i for i in range(3) if i != axis]

    def vertex(p, level):
        out = [Fraction(0)]*3
        out[axis] = level
        for i, v in zip(other, p):
            out[i] = v
        return tuple(out)

    a, b = [tuple(vertex(p, level) for p in profile) for level in (low, high)]
    faces = [tuple(reversed(a)), b]
    faces += [(a[i], a[(i+1) % len(a)], b[(i+1) % len(a)], b[i]) for i in range(len(a))]
    if axis == 1:
        faces = [tuple(reversed(face)) for face in faces]
    return ExactCell(tuple(faces)).validate()


def bounded_halfspace_cell(bounds, planes=()):
    """Construct an exact bounded convex polytope, not a fitted point hull.

    The box is an explicit construction operand. Every source producer must
    independently prove all resulting material faces after applying its exact
    roof/cavity halfspaces; the whole-part bounding box is never admission.
    """
    bounds = tuple(tuple(rational(v) for v in row) for row in bounds)
    if len(bounds) != 2 or any(len(row) != 3 for row in bounds):
        raise UnsupportedPart('bounded halfspace cell requires two3D bounds')
    low,high = bounds
    if any(b <= a for a,b in zip(low,high)):
        raise UnsupportedPart('bounded halfspace cell needs positive extents')
    y,z,Y,Z = low[1],low[2],high[1],high[2]
    result = convex_prism(((y,z),(Y,z),(Y,Z),(y,Z)),low[0],high[0])
    for plane in planes:
        result = result.clip(plane)
        if result is None:
            raise UnsupportedPart('bounded halfspace intersection is empty')
    return result


def disjoint_hollow_prism(outer, cavity, supports=()):
    """Outer minus convex open cavity plus source-clipped disjoint supports.

    Supports must be inside the actual outer body, and may only touch one
    another. Their intersection with the cavity attaches at its piecewise roof.
    No material is filled across a support bore or an open cavity end.
    """
    if cavity.intersect(outer) != cavity:
        # Different face subdivisions are irrelevant: test all exact planes.
        if any(dot(p[:3], v) > p[3] for p in outer.planes for v in cavity.vertices):
            raise UnsupportedPart("prism cavity escapes outer material envelope")
    cells = outer.subtract(cavity)
    clipped = []
    for support in supports:
        if any(dot(p[:3], v) > p[3] for p in outer.planes for v in support.vertices):
            raise UnsupportedPart("support escapes outer material envelope")
        piece = support.intersect(cavity)
        if piece is None:
            raise UnsupportedPart("support has no material inside cavity")
        if any(piece.intersect(prior) is not None for prior in clipped):
            raise UnsupportedPart("source-clipped supports overlap in volume")
        clipped.append(piece)
    return [*cells, *clipped]


def disjoint_hollow_prism_voids(outer, cavities, supports=()):
    """Subtract a proved DISJOINT convex void partition, preserving reentrants.

    This is not a hull of a nonconvex cavity. A front ledge/stop remains actual
    material, while every void component and support is checked independently.
    Existing single-cavity recipes retain their original partition verbatim.
    """
    cavities = tuple(cavities)
    if len(cavities) == 1:
        return disjoint_hollow_prism(outer,cavities[0],supports)
    if not cavities:
        raise UnsupportedPart('hollow prism requires an explicit void partition')
    for i,cavity in enumerate(cavities):
        if any(dot(p[:3],v) > p[3] for p in outer.planes for v in cavity.vertices):
            raise UnsupportedPart('void partition escapes outer material envelope')
        if any(cavity.intersect(previous) is not None for previous in cavities[:i]):
            raise UnsupportedPart('void partition overlaps in positive volume')
    cells = [outer]
    for cavity in cavities:
        cells = [piece for cell in cells for piece in cell.subtract(cavity)]
    accepted = []
    for support in supports:
        remainder = [support]
        for cavity in cavities:
            remainder = [piece for cell in remainder for piece in cell.subtract(cavity)]
        if remainder:
            raise UnsupportedPart('support escapes the proved void partition')
        if any(support.intersect(previous) is not None for previous in accepted):
            raise UnsupportedPart('source-clipped supports overlap in volume')
        accepted.append(support)
    return [*cells,*accepted]


def disjoint_hollow_polyhedra(outers, cavities, supports=()):
    """Material from DISJOINT positive and void partitions, never either hull.

    This permits a real reentrant outer roof. Both partitions are checked for
    positive-volume overlap, and each void is exactly contained in the union
    of the outer components. Prior single-outer recipes retain their cells.
    """
    outers,cavities = tuple(outers),tuple(cavities)
    if len(outers) == 1:
        return disjoint_hollow_prism_voids(outers[0],cavities,supports)
    if not outers or not cavities:
        raise UnsupportedPart('explicit positive and void partitions required')
    for i,outer in enumerate(outers):
        if any(outer.intersect(prior) is not None for prior in outers[:i]):
            raise UnsupportedPart('positive outer partition overlaps in volume')
    for i,cavity in enumerate(cavities):
        if any(cavity.intersect(prior) is not None for prior in cavities[:i]):
            raise UnsupportedPart('void partition overlaps in volume')
        remainder = [cavity]
        for outer in outers:
            remainder = [piece for cell in remainder for piece in cell.subtract(outer)]
        if remainder:
            raise UnsupportedPart('void partition escapes positive outer union')
    cells = list(outers)
    for cavity in cavities:
        cells = [piece for cell in cells for piece in cell.subtract(cavity)]
    accepted = []
    for support in supports:
        remainder = [support]
        for cavity in cavities:
            remainder = [piece for cell in remainder for piece in cell.subtract(cavity)]
        if remainder:
            raise UnsupportedPart('support escapes the proved void partition')
        if any(support.intersect(prior) is not None for prior in accepted):
            raise UnsupportedPart('source-clipped supports overlap in volume')
        accepted.append(support)
    return [*cells,*accepted]


def polygon_area(poly):
    return sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(poly, (*poly[1:], poly[0])))/2


@lru_cache(maxsize=16384)
def _polygon_bounds(poly):
    return tuple((min(p[i] for p in poly),max(p[i] for p in poly)) for i in range(2))


def polygon_difference(subject, clip):
    """Exact disjoint convex 2-D difference, used for source face coverage."""
    # Most source/cell faces on a common infinite plane are spatially disjoint.
    # Rational interval separation is a proof of empty interior intersection,
    # not a weld, area tolerance, or omission of a small real overlap/gap.
    if any(hi <= low or high <= lo for (lo,hi),(low,high) in
           zip(_polygon_bounds(subject),_polygon_bounds(clip))):
        return [subject]
    if polygon_area(clip) < 0:
        clip = tuple(reversed(clip))
    inside, pieces = subject, []
    for a, b in zip(clip, (*clip[1:], clip[0])):
        direction = sub(b, a)

        def distance(p):
            delta = sub(p, a)
            return direction[1]*delta[0]-direction[0]*delta[1]

        piece = _clip_polygon(inside, lambda p: -distance(p))
        if piece:
            pieces.append(piece)
        inside = _clip_polygon(inside, distance)
        if not inside:
            break
    return pieces


def uncovered(subjects, covers):
    pieces = list(subjects)
    for cover in covers:
        pieces = [piece for poly in pieces for piece in polygon_difference(poly, cover)]
    return pieces


def planar_faces(cells):
    """External union boundary and cancelled internal faces, rational 2-D."""
    faces = {}
    for cell in cells:
        for face in cell.faces:
            plane = face_plane(face)
            axis = next(i for i, v in enumerate(plane[:3]) if v)
            other = [i for i in range(3) if i != axis]
            faces.setdefault(plane, []).append(tuple(tuple(p[i] for i in other) for p in face))
    external, internal = {}, {}
    for plane, polys in faces.items():
        opposite = faces.get(tuple(-v for v in plane), [])
        external[plane] = uncovered(polys, opposite)
        # A permitted source attachment face must be fully covered by these
        # cancelled coplanar interfaces, never by an arbitrary interior plane.
        internal[plane] = [piece for poly in polys for piece in uncovered([poly], external[plane])]
    return external, internal


def _boundary_signature(segments):
    """Cancel disjoint planar-cell edges before any float union can add cracks."""
    lines = {}
    for a,b in segments:
        d = sub(b,a)
        if not any(d):
            continue
        den = math.lcm(*(v.denominator for v in d))
        integer = tuple(int(v*den) for v in d)
        divisor = math.gcd(*integer)
        integer = tuple(v//divisor for v in integer)
        axis = next(i for i,v in enumerate(integer) if v)
        if integer[axis] < 0:
            integer = tuple(-v for v in integer)
        key = (integer,a[0]*integer[1]-a[1]*integer[0])
        low,high = sorted((a[axis],b[axis]))
        sense = 1 if a[axis] < b[axis] else -1
        events = lines.setdefault(key,Counter())
        events[low] += sense
        events[high] -= sense
    signature = []
    for key,events in sorted(lines.items()):
        active,begin = 0,None
        for point,change in sorted(events.items()):
            previous = active
            active += change
            if active not in (-1,0,1):
                raise UnsupportedPart('overlapping or multiply oriented section edges')
            if active != previous:
                if previous:
                    signature.append((key,begin,point,previous))
                begin = point if active else None
        if active:
            raise UnsupportedPart('section edge intervals do not close')
    return tuple(signature)


def _surface_section_signature(triangles, axis, height):
    other = [i for i in range(3) if i != axis]
    segments = []
    unit = tuple(Fraction(int(i == axis)) for i in range(3))
    for tri in triangles:
        points = []
        for a,b in zip(tri,(*tri[1:],tri[0])):
            da,db = a[axis]-height,b[axis]-height
            if da == 0:
                points.append(a)
            if da*db < 0:
                t = da/(da-db)
                points.append(tuple(x+t*(y-x) for x,y in zip(a,b)))
        points = list(dict.fromkeys(points))
        if len(points) < 2:
            continue
        if len(points) != 2:
            raise UnsupportedPart('sample plane is coplanar with source triangle')
        a,b = points
        n = cross(sub(tri[1],tri[0]),sub(tri[2],tri[0]))
        if dot(sub(b,a),cross(unit,n)) < 0:
            a,b = b,a
        # Permuting away Y reverses projected orientation.
        if axis == 1:
            a,b = b,a
        segments.append((tuple(a[i] for i in other),tuple(b[i] for i in other)))
    return _boundary_signature(segments)


def _cell_section_signature(cells, axis, height):
    other = [i for i in range(3) if i != axis]
    segments = []
    for cell in cells:
        # Half-open internal cell interfaces avoid counting a shared section
        # twice when a legitimate interior sample lands on a partition plane.
        if not min(p[axis] for p in cell.vertices) <= height < max(p[axis] for p in cell.vertices):
            continue
        points = []
        for face in cell.faces:
            for a,b in zip(face,(*face[1:],face[0])):
                da,db = a[axis]-height,b[axis]-height
                if da == 0:
                    points.append(a)
                if da*db < 0:
                    t = da/(da-db)
                    points.append(tuple(x+t*(y-x) for x,y in zip(a,b)))
        ordered = _ordered_cap(points,tuple(int(i == axis) for i in range(3)))
        if not ordered:
            continue
        poly = tuple(tuple(p[i] for i in other) for p in ordered)
        if polygon_area(poly) < 0:
            poly = tuple(reversed(poly))
        segments.extend(zip(poly,(*poly[1:],poly[0])))
    return _boundary_signature(segments)


def validate_exact_sections(cells, source_boundary, *, maximum_samples=43):
    """Same bounded three axes, but exact boundary identity rather than GEOS union.

    This is stricter than the legacy 110um boundary tolerance. Floating unions
    of separately intersected sloped cells can manufacture zero-width internal
    holes. Rational collinear cancellation fixes that producing arithmetic;
    it never snaps coordinates, deletes a real gap, or excuses a mismatch.
    """
    if maximum_samples < 3:
        raise ValueError('at least three section samples required')
    reports,failures = {},[]
    for label,axis,sign in [('X',0,1),('Y',2,1),('Z',1,-1)]:
        levels = sorted({p[axis] for tri in source_boundary for p in tri})
        intervals = [(a,b) for a,b in zip(levels,levels[1:]) if b-a > Fraction(1,2000)]
        excluded = [(a,b) for a,b in zip(levels,levels[1:]) if b-a <= Fraction(1,2000)]
        heights = [a+(b-a)*Fraction(f) for a,b in intervals for f in ('.2113248654','.5','.7886751346')]
        if len(heights) > maximum_samples:
            # Equivalent integer truncation to the existing bounded selector.
            heights = [heights[i*(len(heights)-1)//(maximum_samples-1)] for i in range(maximum_samples)]
        rows = []
        for height in heights:
            source = _surface_section_signature(source_boundary,axis,height)
            candidate = _cell_section_signature(cells,axis,height)
            same = source == candidate and bool(source)
            rows.append({'height_m':float(sign*height/2500),'exact_oriented_boundary_equal':same,
                'source_boundary_segments':len(source),'candidate_boundary_segments':len(candidate)})
        passed = bool(rows) and all(row['exact_oriented_boundary_equal'] for row in rows)
        if not passed:
            failures.append(label+' exact oriented material/void section boundary mismatch')
        reports[label] = {'status':'passed' if passed else 'failed','samples':rows,
            'excluded_sub_weld_intervals_m':[[float(sign*a/2500),float(sign*b/2500)] for a,b in excluded],
            'minimum_reference_interval_m':2e-7}
    points = [p for cell in cells for p in cell.vertices]
    bounds = [[float(min(p[i] for p in points)/2500) for i in (0,2)],
              [float(max(p[i] for p in points)/2500) for i in (0,2)]]
    bounds = [bounds[0]+[float(-max(p[1] for p in points)/2500)],
              bounds[1]+[float(-min(p[1] for p in points)/2500)]]
    return {'status':'passed_sampled' if not failures else 'failed','failures':failures,
        'method':'three_axis_exact_rational_oriented_material_sections',
        'acceptance':'exact_boundary_identity_no_tolerance_or_topology_waiver',
        'maximum_samples_per_axis':maximum_samples,'axes':reports,'bounds_m':bounds,
        'limitations':['Bounded sections supplement, do not replace, complete source face/closure proof',
            'No clutch, graspability, high-energy impact or hardware qualification']}


def exact_surface_closure(triangles):
    """Oriented geometric edge incidence, including exact source T-junctions.

    Collinear edges are split at every exact endpoint, not welded/rounded.
    Every nonzero segment must have one edge in each direction.
    """
    lines = {}
    for tri in triangles:
        for a,b in zip(tri,(*tri[1:],tri[0])):
            direction = sub(b,a)
            if not any(direction):
                raise UnsupportedPart('zero-length reference boundary edge')
            denominator = math.lcm(*(v.denominator for v in direction))
            integer = tuple(int(v*denominator) for v in direction)
            divisor = math.gcd(*integer)
            integer = tuple(v//divisor for v in integer)
            axis = next(i for i,v in enumerate(integer) if v)
            if integer[axis] < 0:
                integer = tuple(-v for v in integer)
            key = (integer,cross(a,integer))
            low,high = sorted((a[axis],b[axis]))
            sense = 0 if a[axis] < b[axis] else 1
            events = lines.setdefault(key,{})
            events.setdefault(low,[0,0])[sense] += 1
            events.setdefault(high,[0,0])[sense] -= 1
    count = 0
    for events in lines.values():
        active = [0,0]
        points = sorted(events)
        for index,p in enumerate(points):
            active = [a+b for a,b in zip(active,events[p])]
            if index < len(points)-1 and active != [0,0]:
                if active != [1,1]:
                    raise UnsupportedPart('reference boundary is not exactly closed oriented manifold')
                count += 1
        if active != [0,0]:
            raise UnsupportedPart('reference boundary edge events do not close')
    return {'status':'passed','exact_split_edge_segments':count,'arithmetic':'raw_decimal_rational_no_weld'}


def prove_source_faces(cells, triangles, *, attachment_planes=(), attachment_regions=None):
    """Every raw source facet explained; every external face source-covered.

    Coverage and plane identity are exact rational predicates, not near-zero
    areas. Coplanar source faces through primitive joins are allowed ONLY on
    explicitly named source attachment planes and actual cancelled interfaces.
    Source producers additionally supply their exact material footprints; an
    unrelated interior sheet on the same infinite plane is not an attachment.
    """
    external, internal = planar_faces(cells)
    allowed = {plane_key(p) for p in attachment_planes}
    allowed |= {tuple(-v for v in p) for p in allowed}
    regions = {}
    for key,polys in (attachment_regions or {}).items():
        plane = plane_key(key)
        for sense in (plane,tuple(-v for v in plane)):
            regions.setdefault(sense,[]).extend(polys)
    observed = {}
    for triangle in triangles:
        triangle = tuple(tuple(rational(v) for v in p) for p in triangle)
        plane = face_plane(triangle)
        if any(dot(plane[:3], p) != plane[3] for p in triangle):
            raise UnsupportedPart("nonplanar source facet")
        # BFC orientation is checked by the source recipe guard. Both senses
        # describe the same planar coverage here; never interpret as CSG sign.
        if plane not in external:
            plane = tuple(-v for v in plane)
        if plane not in external:
            raise UnsupportedPart("unexplained source facet plane")
        axis = next(i for i, v in enumerate(plane[:3]) if v)
        poly = tuple(tuple(p[i] for i in range(3) if i != axis) for p in triangle)
        opposite = tuple(-v for v in plane)
        extra = uncovered([poly],[*external[plane],*external.get(opposite,[])])
        if extra:
            interfaces = [*internal[plane],*internal.get(opposite,[])] if plane in allowed else []
            if (uncovered(extra,interfaces) or
                    (attachment_regions is not None and uncovered(extra,regions.get(plane,[])))):
                raise UnsupportedPart(f"source facet contains unexplained material on plane {plane}: {triangle}")
        observed.setdefault(plane, []).append(poly)
        observed.setdefault(tuple(-v for v in plane), []).append(poly)
    for plane, polys in external.items():
        if uncovered(polys, observed.get(plane, [])):
            raise UnsupportedPart("source facets leave missing material boundary")
    return {"status": "passed", "source_triangles": len(triangles),
            "external_planar_regions": sum(map(len, external.values())),
            "plane_and_coverage_arithmetic": "exact_raw_decimal_rational_no_area_tolerance",
            "unexplained_facets": 0, "missing_boundary_regions": 0,
            "exact_material_attachment_footprints_checked": attachment_regions is not None}
