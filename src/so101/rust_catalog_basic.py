"""#263 minimal-primitive bodies for common bricks/plates/tiles + fidelity.

Fidelity is measured against the ORIGINAL LDraw source surface (general
flattener in lego_parts_catalog.Library), by dense two-sided surface sampling:
  source->primitives: every source surface point's distance to the primitive
    union's surface (detects missing/misplaced features);
  primitives->source: every point on the primitive union's OUTER boundary
    (points inside another primitive are interior joins, excluded).
Reported as max / p99 deviation in mm. Mass/COM/tensor are analytic from the
disjoint primitive layout (boxes, cylinders, tubes; nothing overlaps).
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import cKDTree

LDU = 2500.0


def _box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = (lo+hi)/2, (hi-lo)/2
    return {'kind': 'box', 'pose': {'xyz': (c/LDU).tolist(), 'quat': [1., 0., 0., 0.]}, 'half_extents_m': (h/LDU).tolist()}


def _cyl(x, y, z0, z1, r):
    return {'kind': 'cylinder', 'pose': {'xyz': [x/LDU, y/LDU, (z0+z1)/2/LDU], 'quat': [1., 0., 0., 0.]},
            'radius_m': r/LDU, 'half_length_m': (z1-z0)/2/LDU}


def _tube(x, y, z0, z1, ro, ri):
    return {'kind': 'annular_tube', 'axis': '+Z', 'pose': {'xyz': [x/LDU, y/LDU, (z0+z1)/2/LDU], 'quat': [1., 0., 0., 0.]},
            'outer_radius_m': ro/LDU, 'inner_radius_m': ri/LDU, 'half_length_m': (z1-z0)/2/LDU, 'end_clip_planes': []}


def parse(description):
    m = re.match(r'(Brick|Plate|Tile)\s+(\d+)\s*x\s*(\d+)(\s+with Groove)?\s*$', description.strip())
    if not m:
        return None
    kind, a, b = m.group(1), int(m.group(2)), int(m.group(3))
    return kind, min(a, b), max(a, b)


def design(description):
    """Body frame (LDU here; converted to m in shapes): X along length, Y width, Z up; top at Z=0."""
    parsed = parse(description)
    if parsed is None:
        raise ValueError('not a plain Brick/Plate/Tile W x L')
    kind, w, l = parsed
    H = 24 if kind == 'Brick' else 8
    X, Y = 10*l, 10*w
    shapes, roles = [], []
    # body spans Z in [-H, 0]; top slab 4 thick; walls 4 thick
    shapes.append(_box((-X, -Y, -4), (X, Y, 0))); roles.append('top_slab')
    if kind == 'Tile':
        # bottom groove: lowest 1 LDU of the outer wall is inset by 1 LDU
        for lo_z, hi_z, inset in ((-7, -4, 0), (-H, -7, 1)):
            x, y = X-inset, Y-inset
            shapes.append(_box((-x, -y, lo_z), (x, -Y+4, hi_z))); roles.append('wall')
            shapes.append(_box((-x, Y-4, lo_z), (x, y, hi_z))); roles.append('wall')
            shapes.append(_box((-x, -Y+4, lo_z), (-X+4, Y-4, hi_z))); roles.append('wall')
            shapes.append(_box((X-4, -Y+4, lo_z), (x, Y-4, hi_z))); roles.append('wall')
    else:
        shapes.append(_box((-X, -Y, -H), (X, -Y+4, -4))); roles.append('wall')
        shapes.append(_box((-X, Y-4, -H), (X, Y, -4))); roles.append('wall')
        shapes.append(_box((-X, -Y+4, -H), (-X+4, Y-4, -4))); roles.append('wall')
        shapes.append(_box((X-4, -Y+4, -H), (X, Y-4, -4))); roles.append('wall')
    if kind != 'Tile':
        for i in range(l):
            for j in range(w):
                shapes.append(_cyl(-X+10+20*i, -Y+10+20*j, 0, 4, 6)); roles.append('stud_cylinder')
    # underside supports
    if w >= 2:
        for i in range(l-1):
            for j in range(w-1):
                shapes.append(_tube(-X+20+20*i, -Y+20+20*j, -H, -4, 8, 6)); roles.append('underside_tube')
    elif l >= 2 and kind != 'Tile':
        for i in range(l-1):
            shapes.append(_cyl(-X+20+20*i, 0, -H, -4, 4)); roles.append('underside_pin')
    return {'kind': kind, 'width': w, 'length': l, 'height_ldu': H, 'shapes': shapes, 'roles': roles}


# ------------------------------------------------------------ geometry queries
def _local(shape, p):
    c = np.asarray(shape['pose']['xyz'])
    return p-c  # all poses are axis aligned identity here


def inside(shape, p, eps=1e-9):
    q = _local(shape, p)
    k = shape['kind']
    if k == 'box':
        return np.all(np.abs(q) <= np.asarray(shape['half_extents_m'])+eps, axis=1)
    r = np.hypot(q[:, 0], q[:, 1])
    hl = shape['half_length_m']
    ok = np.abs(q[:, 2]) <= hl+eps
    if k == 'cylinder':
        return ok & (r <= shape['radius_m']+eps)
    return ok & (r <= shape['outer_radius_m']+eps) & (r >= shape['inner_radius_m']-eps)


def surface_samples(shape, density):
    """Uniform-ish samples on one primitive's surface (metres)."""
    rng = np.random.default_rng(0)
    c = np.asarray(shape['pose']['xyz'])
    k = shape['kind']
    if k == 'box':
        h = np.asarray(shape['half_extents_m'])
        pts = []
        for axis in range(3):
            o = [a for a in range(3) if a != axis]
            area = 4*h[o[0]]*h[o[1]]
            n = max(8, int(area*density))
            for sgn in (-1, 1):
                s = rng.uniform(-1, 1, (n, 3))*h
                s[:, axis] = sgn*h[axis]
                pts.append(s)
        return np.vstack(pts)+c
    hl = shape['half_length_m']
    radii = [shape['radius_m']] if k == 'cylinder' else [shape['outer_radius_m'], shape['inner_radius_m']]
    pts = []
    for r in radii:
        n = max(16, int(2*math.pi*r*2*hl*density))
        t = rng.uniform(0, 2*math.pi, n); z = rng.uniform(-hl, hl, n)
        pts.append(np.column_stack([r*np.cos(t), r*np.sin(t), z]))
    ro = radii[0]; ri = radii[1] if len(radii) > 1 else 0.
    n = max(16, int(math.pi*(ro*ro-ri*ri)*density))
    for sgn in (-1, 1):
        rr = np.sqrt(rng.uniform(ri*ri, ro*ro, n)); t = rng.uniform(0, 2*math.pi, n)
        pts.append(np.column_stack([rr*np.cos(t), rr*np.sin(t), np.full(n, sgn*hl)]))
    return np.vstack(pts)+c


def sample_triangles(tris, density):
    rng = np.random.default_rng(1)
    a = np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1)/2
    n = np.maximum(1, (a*density).astype(int))
    idx = np.repeat(np.arange(len(tris)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u+v > 1
    u[flip], v[flip] = 1-u[flip], 1-v[flip]
    t = tris[idx]
    return t[:, 0]+u[:, None]*(t[:, 1]-t[:, 0])+v[:, None]*(t[:, 2]-t[:, 0])


def fidelity(shapes, source_tris, density=4e7):
    """density: samples per m^2 (4e7 -> ~0.16 mm spacing)."""
    prim_pts, raw_pts = [], []
    for i, s in enumerate(shapes):
        pts = surface_samples(s, density)
        raw_pts.append(pts)
        keep = np.ones(len(pts), bool)
        for j, o in enumerate(shapes):
            if j != i:
                # inside or ON another primitive => interior join face
                keep &= ~inside(o, pts, eps=1e-9)
        prim_pts.append(pts[keep])
    prim = np.vstack(prim_pts)
    src = sample_triangles(source_tris, density)
    # LDraw draws hidden faces on joins (e.g. full top quad under studs), so
    # source points are measured to ANY primitive face, joins included.
    d_src = cKDTree(np.vstack(raw_pts)).query(src)[0]
    d_prim = cKDTree(src).query(prim)[0]
    spacing = 1/math.sqrt(density)
    return {'source_to_primitive_max_mm': float(d_src.max()*1000), 'source_to_primitive_p99_mm': float(np.percentile(d_src, 99)*1000),
            'primitive_to_source_max_mm': float(d_prim.max()*1000), 'primitive_to_source_p99_mm': float(np.percentile(d_prim, 99)*1000),
            'sampling_spacing_mm': spacing*1000, 'source_samples': int(len(src)), 'primitive_samples': int(len(prim))}


def fit_missing_boxes(shapes, roles, source_tris, tol=3e-4, density=1e8):
    """Add one axis-aligned box per connected group of source faces that no
    primitive face explains (internal ribs etc.). Refuses non-axis groups."""
    raw = cKDTree(np.vstack([surface_samples(s, density) for s in shapes]))
    bad = [i for i, t in enumerate(source_tris)
           if raw.query(sample_triangles(t[None], density))[0].max() > tol]
    if not bad:
        return shapes, roles, []
    key = lambda v: tuple(np.round(v*1e7).astype(int))
    parent = {i: i for i in bad}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    owner = {}
    for i in bad:
        for v in source_tris[i]:
            k = key(v)
            if k in owner:
                parent[find(i)] = find(owner[k])
            else:
                owner[k] = i
    groups = {}
    for i in bad:
        groups.setdefault(find(i), []).append(i)
    added, refused = [], []
    for members in groups.values():
        t = source_tris[members]
        n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        if not np.all(np.isclose(np.abs(n).max(1), 1, atol=1e-6)):
            refused.append(len(members)); continue
        p = t.reshape(-1, 3)
        lo, hi = p.min(0)*LDU, p.max(0)*LDU
        if np.any(hi-lo <= 1e-6):
            refused.append(len(members)); continue
        shapes = shapes+[_box(lo, hi)]; roles = roles+['source_fitted_box']
        added.append([lo.round(3).tolist(), hi.round(3).tolist()])
    return shapes, roles, {'added_boxes_ldu': added, 'refused_groups': refused}


def inertial(shapes, density=1050.):
    vol, first, second = 0., np.zeros(3), np.zeros((3, 3))
    for s in shapes:
        c = np.asarray(s['pose']['xyz'])
        if s['kind'] == 'box':
            h = np.asarray(s['half_extents_m']); v = 8*np.prod(h); cov = np.diag(h*h/3)
            parts = [(v, cov)]
        else:
            hl = s['half_length_m']
            rs = [(s['radius_m'], 1)] if s['kind'] == 'cylinder' else [(s['outer_radius_m'], 1), (s['inner_radius_m'], -1)]
            parts = [(sg*math.pi*r*r*2*hl, np.diag([r*r/4, r*r/4, hl*hl/3])) for r, sg in rs]
        for v, cov in parts:
            vol += v; first += v*c; second += v*(cov+np.outer(c, c))
    com = first/vol
    cov = second/vol-np.outer(com, com)
    mass = density*vol
    return {'mass_kg': mass, 'center_of_mass_m': com.tolist(), 'tensor_kg_m2': (mass*(np.trace(cov)*np.eye(3)-cov)).tolist(), 'volume_m3': vol}
