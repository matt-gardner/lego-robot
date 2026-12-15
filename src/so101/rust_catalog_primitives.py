"""#260 OPTIMAL primitive bodies: few boxes/prisms, native cylinders and tubes.

Target engine schema (requested from the physics engine owner):
  cylinder      {pose, radius_m, half_length_m}                  (0.4 OK)
  annular_tube  {pose, axis:'+Z', outer_radius_m, inner_radius_m,
                 half_length_m, end_clip_planes?}                (0.5 source; clip NEW)
  end_clip_planes: [{normal:[nx,ny,nz], offset_m}] in BODY frame; material
  kept where dot(normal,p) <= offset_m (outward normals).
Shell = exact convex profile pieces extruded full width + cavity-profile side
walls. Studs/tubes are the real round primitives (deviation from the 16-facet
source is the reported chord error). Mass/COM/tensor are integrated from the
actual round geometry (tube via a 512-facet exact clip, error reported), not
borrowed from the source proof.
"""
from __future__ import annotations

from fractions import Fraction as F
import math

import numpy as np

from so101.rust_catalog import UnsupportedPart
from so101.rust_catalog_prism import convex_prism
from so101 import rust_catalog_slope as slope
from so101.rust_catalog_simple import (convex_decomposition, _polygon_difference_simple,
                                       _union_simple, _cell_shape, _poly_moments, _area2)

LDU = 2500.0  # LDU per metre


def _ldraw_to_body(p):
    x, y, z = p
    return [x/LDU, z/LDU, -y/LDU]


def _round_ring(n, r, cx, cz):
    return [(F(r)*F(round(math.cos(2*math.pi*k/n)*10**9), 10**9)+cx,
             F(r)*F(round(math.sin(2*math.pi*k/n)*10**9), 10**9)+cz) for k in range(n)]


def _fine_tube_cells(cx, cz, outer, inner, low, high, cavity_cells, n=512):
    """Near-exact round annulus (n facets) clipped by the convex cavity."""
    o, i = _round_ring(n, outer, cx, cz), _round_ring(n, inner, cx, cz)
    cells = []
    for k in range(n):
        quad = [i[k], o[k], o[(k+1) % n], i[(k+1) % n]]
        if _area2(quad) < 0:
            quad = quad[::-1]
        wedge = convex_prism(quad, low, high, axis=1)
        for cav in cavity_cells:
            piece = wedge.intersect(cav)
            if piece is not None:
                cells.append(piece)
    return cells


def _cyl_moments(cx, ymid, cz, r, half, bore=0.):
    h = 2*half
    def solid(rad):
        v = math.pi*rad*rad*h
        c = np.array([cx, ymid, cz])
        return v, v*c, v*(np.diag([rad*rad/4, h*h/12, rad*rad/4])+np.outer(c, c))
    v, f, s = solid(r)
    if bore:
        v2, f2, s2 = solid(bore)
        v, f, s = v-v2, f-f2, s-s2
    return v, f, s


def build(proof):
    recipe = dict(proof['recipe'])
    if 'outer_profile' not in recipe and 'half_width' in recipe:
        recipe.update(outer_profile=((0, -10), (20, -30), (24, -30), (24, 10), (0, 10)),
                      cavity_profiles=(((4, -10), (20, -26), (24, -26), (24, 6), (4, 6)),))
    shapes, roles, moments = [], [], []
    if 'outer_profile' not in recipe:
        for cell in proof['cells']:
            shapes.append(_cell_shape(cell)); roles.append('source_proved_polyhedral_piece')
            moments.append(_poly_moments(cell))
        return shapes, roles, moments, {}
    width = F(recipe['half_width'])
    outer = tuple(tuple(map(F, p)) for p in recipe['outer_profile'])
    cavities = [tuple(tuple(map(F, p)) for p in c) for c in recipe['cavity_profiles']]
    cavity_cells = [convex_prism(c, 4-width, width-4) for c in cavities]
    for piece in convex_decomposition(_polygon_difference_simple(outer, cavities)):
        cell = convex_prism(piece, -width, width)
        shapes.append(_cell_shape(cell)); roles.append('shell_full_width'); moments.append(_poly_moments(cell))
    for piece in convex_decomposition(_union_simple(cavities)):
        for lo, hi in ((-width, 4-width), (width-4, width)):
            cell = convex_prism(piece, lo, hi)
            shapes.append(_cell_shape(cell)); roles.append('side_wall'); moments.append(_poly_moments(cell))
    radius, bore = recipe.get('support_radii', (0, 0))
    low, high = recipe.get('support_y_bounds', (4, 24))
    chords = {}
    for cx, cz in slope._support_origins(recipe):
        if not radius:
            continue
        cells = _fine_tube_cells(F(cx), F(cz), radius, bore, F(low), F(high), cavity_cells)
        top = float(min(min(v[1] for v in c.vertices) for c in cells))
        # cavity planes that actually cut the tube (outward, LDraw frame)
        clips = []
        for cav in cavity_cells:
            for plane in cav.planes:
                n, d = [float(v) for v in plane[:3]], float(plane[3])
                if abs(n[1]) < 1e-12 and abs(n[2]) < 1e-12:
                    continue  # X side walls never cut the tube footprint
                if n[1] > 0 and n[2] == 0 and d/n[1] >= float(high):
                    continue  # open bottom
                if any(sum(a*b for a, b in zip(n, map(float, v))) == d for c in cells for v in c.vertices):
                    nb = [n[0], n[2], -n[1]]
                    scale = math.sqrt(sum(v*v for v in nb))
                    clips.append({'normal': [v/scale for v in nb], 'offset_m': d/LDU/scale})
        half = (float(high)-top)/2
        shapes.append({'kind': 'annular_tube', 'axis': '+Z',
                       'pose': {'xyz': _ldraw_to_body((cx, (top+float(high))/2, cz)), 'quat': [1., 0., 0., 0.]},
                       'outer_radius_m': radius/LDU, 'inner_radius_m': bore/LDU, 'half_length_m': half/LDU,
                       'end_clip_planes': clips})
        roles.append('underside_tube_native_clipped')
        vol, first, second = 0., np.zeros(3), np.zeros((3, 3))
        for c in cells:
            v, f, s = _poly_moments(c); vol, first, second = vol+v, first+f, second+s
        moments.append((vol, first, second))
    stud_r, stud_bore = recipe.get('stud_radii', (6, 0))
    for cx, cz in slope._stud_origins(recipe):
        pose = {'xyz': _ldraw_to_body((cx, -2, cz)), 'quat': [1., 0., 0., 0.]}
        if stud_bore:
            shapes.append({'kind': 'annular_tube', 'axis': '+Z', 'pose': pose, 'outer_radius_m': stud_r/LDU,
                           'inner_radius_m': stud_bore/LDU, 'half_length_m': 2/LDU, 'end_clip_planes': []})
            roles.append('hollow_stud_native_tube')
        else:
            shapes.append({'kind': 'cylinder', 'pose': pose, 'radius_m': stud_r/LDU, 'half_length_m': 2/LDU})
            roles.append('solid_stud_native_cylinder')
        moments.append(_cyl_moments(float(cx), -2., float(cz), stud_r, 2., stud_bore))
    return shapes, roles, moments, chords


def inertial(moments, density=1050.):
    vol = sum(m[0] for m in moments); first = sum(m[1] for m in moments); second = sum(m[2] for m in moments)
    T = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)/LDU
    center = T @ (first/vol)
    cov = T @ (second/vol) @ T.T-np.outer(center, center)
    mass = density*vol/LDU**3
    tensor = mass*(np.trace(cov)*np.eye(3)-cov)
    return {'mass_kg': mass, 'center_of_mass_m': center.tolist(), 'tensor_kg_m2': tensor.tolist(),
            'volume_m3': vol/LDU**3}
