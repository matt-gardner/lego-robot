"""General catalog converter: native round primitives + few convex body pieces.

1. Flatten the LDraw source. Known stud/tube/pin primitives are intercepted
   and become native shapes when their transform is a rigid rotation with
   equal radial scales (any axial scale); otherwise their triangles are kept.
2. The remaining source surface is the body. CoACD (approximate convex
   decomposition) splits it into a capped number of convex hulls; hulls that
   are axis-aligned boxes become boxes.
3. Fidelity: dense two-sided surface sampling against the FULL source surface
   (source->shapes uses every shape face, shapes->source only the union's
   outer boundary). Mass/COM/tensor: uniform-grid integration of the union
   (overlaps counted once), grid spacing reported.
Run with the private venv (.venv-geo: numpy, scipy, trimesh, coacd).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

LDU = 2500.0
FRAME = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])   # LDraw -> body (Z up)

# local primitive geometry, all spanning local y in [-4, 0]; (outer, inner)
PRIMS = {'stud.dat': (6, 0), 'stud3.dat': (4, 0), 'stud3a.dat': (4, 0),
         'stud2.dat': (6, 4), 'stud2a.dat': (6, 4), 'stud4.dat': (8, 6), 'stud4a.dat': (8, 6)}


class Source:
    def __init__(self, ldraw_root):
        self.root = Path(ldraw_root)
        self.files = {str(p.relative_to(self.root)).lower(): p for p in self.root.rglob('*.dat')}

    def resolve(self, name):
        name = name.replace('\\', '/').lower()
        for c in ('parts/'+name, 'p/'+name, name):
            if c in self.files:
                return c
        raise ValueError(f'missing LDraw file {name}')

    def flatten(self, part_id, intercept=True):
        tris, prims, deps = [], [], set()

        def visit(key, M, t, inverted, stack):
            if key in stack:
                raise ValueError('cyclic LDraw reference')
            deps.add(key)
            cw, invert_next = False, False
            for line in self.files[key].read_text(errors='replace').splitlines():
                f = line.split()
                if not f:
                    continue
                if f[0] == '0':
                    if f[1:3] == ['BFC', 'INVERTNEXT']:
                        invert_next = True
                    elif f[1:2] == ['BFC']:
                        cw = 'CW' in f or (cw and 'CCW' not in f)
                    continue
                if f[0] == '1' and len(f) >= 15:
                    v = np.array([float(x) for x in f[2:14]])
                    m = v[3:].reshape(3, 3)
                    child = self.resolve(' '.join(f[14:]))
                    M2, t2 = M @ m, t+M @ v[:3]
                    base = child.split('/')[-1]
                    if intercept and child.startswith('p/') and base in PRIMS:
                        shape = _native(base, M2, t2)
                        if shape is not None:
                            prims.append(shape); deps.add(child); invert_next = False
                            continue
                    visit(child, M2, t2, inverted ^ invert_next ^ (np.linalg.det(m) < 0), stack+(key,))
                    invert_next = False
                elif f[0] in ('3', '4'):
                    n = int(f[0])
                    p = np.array([float(x) for x in f[2:2+3*n]]).reshape(n, 3) @ M.T+t
                    for idx in ((0, 1, 2),) if n == 3 else ((0, 1, 2), (0, 2, 3)):
                        tri = p[list(idx)]
                        tris.append(tri[[0, 2, 1]] if cw ^ inverted else tri)
        visit(self.resolve(part_id+'.dat'), np.eye(3), np.zeros(3), False, ())
        tris = np.asarray(tris).reshape(-1, 3, 3) @ FRAME.T/LDU
        if len(tris):
            area = np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1)
            tris = tris[area > 1e-14]
        return tris, prims, sorted(deps)


def _native(name, M, t):
    """Primitive -> native shape in BODY frame, or None if not a clean cylinder."""
    outer, inner = PRIMS[name]
    ex, ey, ez = M[:, 0], M[:, 1], M[:, 2]
    rx, rz, h = np.linalg.norm(ex), np.linalg.norm(ez), np.linalg.norm(ey)
    if not (abs(rx-rz) < 1e-6*max(rx, 1) and abs(ex @ ez) < 1e-6 and abs(ex @ ey) < 1e-6 and abs(ey @ ez) < 1e-6) or h == 0:
        return None
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    axis = FRAME @ (-ey/h)               # local -y is "up" for these primitives
    centre = FRAME @ (t+M @ np.array([0, -2., 0]))/LDU
    # quaternion rotating +Z onto axis
    z = np.array([0, 0, 1.])
    c = float(np.clip(z @ axis, -1, 1))
    if c > 1-1e-12:
        q = [1., 0, 0, 0]
    elif c < -1+1e-12:
        q = [0., 1, 0, 0]
    else:
        a = np.cross(z, axis); a /= np.linalg.norm(a); th = math.acos(c)
        q = [math.cos(th/2), *(math.sin(th/2)*a)]
    pose = {'xyz': centre.tolist(), 'quat': [float(v) for v in q]}
    half = 2*h/LDU
    if inner:
        return {'kind': 'annular_tube', 'axis': '+Z', 'pose': pose, 'outer_radius_m': outer*rx/LDU,
                'inner_radius_m': inner*rx/LDU, 'half_length_m': half, 'end_clip_planes': [], 'source_primitive': name}
    return {'kind': 'cylinder', 'pose': pose, 'radius_m': outer*rx/LDU, 'half_length_m': half, 'source_primitive': name}


# ------------------------------------------------------------- body pieces
def winding(tris, pts, chunk=4096):
    """Generalized winding number of points w.r.t. a triangle soup."""
    out = np.zeros(len(pts))
    for s in range(0, len(pts), chunk):
        p = pts[s:s+chunk][:, None, :]
        a, b, c = tris[None, :, 0]-p, tris[None, :, 1]-p, tris[None, :, 2]-p
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        det = np.einsum('ijk,ijk->ij', a, np.cross(b, c))
        den = la*lb*lc+np.einsum('ijk,ijk->ij', a, b)*lc+np.einsum('ijk,ijk->ij', b, c)*la+np.einsum('ijk,ijk->ij', c, a)*lb
        out[s:s+chunk] = (2*np.arctan2(det, den)).sum(1)/(4*np.pi)
    return out


def axis_aligned(tris, tol=1e-9):
    n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    return bool(np.all(np.abs(n).max(1) > 1-tol))


def grid_boxes(tris, solid_tris, max_boxes=64):
    """Exact rectilinear body: cells between the source's own coordinate planes,
    classified by winding number, merged greedily into maximal boxes."""
    coords = [np.unique(np.round(tris[:, :, k].ravel(), 10)) for k in range(3)]
    if any(len(c) > 80 for c in coords):
        return None
    cx, cy, cz = [(c[:-1]+c[1:])/2 for c in coords]
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing='ij')
    centres = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    occ = (winding(solid_tris, centres) > 0.5).reshape(X.shape)
    boxes = []
    used = np.zeros_like(occ)
    for idx in zip(*np.nonzero(occ)):
        if used[idx]:
            continue
        i, j, k = idx
        i2 = i
        while i2+1 < occ.shape[0] and occ[i2+1, j, k] and not used[i2+1, j, k]:
            i2 += 1
        j2 = j
        while j2+1 < occ.shape[1] and occ[i:i2+1, j2+1, k].all() and not used[i:i2+1, j2+1, k].any():
            j2 += 1
        k2 = k
        while k2+1 < occ.shape[2] and occ[i:i2+1, j:j2+1, k2+1].all() and not used[i:i2+1, j:j2+1, k2+1].any():
            k2 += 1
        used[i:i2+1, j:j2+1, k:k2+1] = True
        lo = np.array([coords[0][i], coords[1][j], coords[2][k]])
        hi = np.array([coords[0][i2+1], coords[1][j2+1], coords[2][k2+1]])
        boxes.append({'kind': 'box', 'pose': {'xyz': ((lo+hi)/2).tolist(), 'quat': [1., 0, 0, 0]},
                      'half_extents_m': ((hi-lo)/2).tolist()})
        if len(boxes) > max_boxes:
            return None
    return boxes
def body_hulls(tris, threshold=0.05, max_hulls=16):
    import coacd, trimesh
    if len(tris) == 0:
        return []
    mesh = trimesh.Trimesh(vertices=tris.reshape(-1, 3), faces=np.arange(len(tris)*3).reshape(-1, 3), process=True)
    mesh.merge_vertices(digits_vertex=9)
    coacd.set_log_level('error')
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=threshold,
                            max_convex_hull=max_hulls, preprocess_mode='auto', resolution=2000, seed=0)
    shapes = []
    for v, _ in parts:
        v = np.asarray(v)
        lo, hi = v.min(0), v.max(0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        hull = ConvexHull(v)
        if abs(hull.volume-np.prod(hi-lo)) <= 1e-3*np.prod(hi-lo):
            shapes.append({'kind': 'box', 'pose': {'xyz': ((lo+hi)/2).tolist(), 'quat': [1., 0, 0, 0]},
                           'half_extents_m': ((hi-lo)/2).tolist()})
        else:
            shapes.append({'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]},
                           'vertices_m': v[hull.vertices].tolist()})
    return shapes


# ------------------------------------------------------------- queries
def _rot(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _hull_eq(shape):
    if '_eq' not in shape:
        shape['_eq'] = ConvexHull(np.asarray(shape['vertices_m'])).equations
    return shape['_eq']


def inside(shape, p, eps=1e-9):
    R, c = _rot(shape['pose']['quat']), np.asarray(shape['pose']['xyz'])
    q = (p-c) @ R
    k = shape['kind']
    if k == 'box':
        return np.all(np.abs(q) <= np.asarray(shape['half_extents_m'])+eps, axis=1)
    if k == 'convex_hull':
        eq = _hull_eq(shape)
        return np.all(q @ eq[:, :3].T+eq[:, 3] <= eps, axis=1)
    r = np.hypot(q[:, 0], q[:, 1]); ok = np.abs(q[:, 2]) <= shape['half_length_m']+eps
    if k == 'cylinder':
        return ok & (r <= shape['radius_m']+eps)
    return ok & (r <= shape['outer_radius_m']+eps) & (r >= shape['inner_radius_m']-eps)


def _sample_tris(tris, density, rng):
    a = np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1)/2
    n = rng.poisson(a*density)+(a > 0)
    idx = np.repeat(np.arange(len(tris)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    f = u+v > 1; u[f], v[f] = 1-u[f], 1-v[f]
    t = tris[idx]
    return t[:, 0]+u[:, None]*(t[:, 1]-t[:, 0])+v[:, None]*(t[:, 2]-t[:, 0])


def surface(shape, density, rng):
    R, c = _rot(shape['pose']['quat']), np.asarray(shape['pose']['xyz'])
    k = shape['kind']
    if k in ('box', 'convex_hull'):
        if k == 'box':
            h = np.asarray(shape['half_extents_m'])
            v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h
        else:
            v = np.asarray(shape['vertices_m'])-c @ R
            v = np.asarray(shape['vertices_m'])
            R, c = np.eye(3), np.zeros(3)
        hull = ConvexHull(v)
        return _sample_tris(v[hull.simplices], density, rng) @ R.T+c
    hl = shape['half_length_m']
    radii = [shape['radius_m']] if k == 'cylinder' else [shape['outer_radius_m'], shape['inner_radius_m']]
    pts = []
    for r in radii:
        n = max(16, int(2*math.pi*r*2*hl*density))
        a = rng.uniform(0, 2*math.pi, n); z = rng.uniform(-hl, hl, n)
        pts.append(np.column_stack([r*np.cos(a), r*np.sin(a), z]))
    ro, ri = radii[0], (radii[1] if len(radii) > 1 else 0.)
    n = max(16, int(math.pi*(ro*ro-ri*ri)*density))
    for s in (-1, 1):
        rr = np.sqrt(rng.uniform(ri*ri, ro*ro, n)); a = rng.uniform(0, 2*math.pi, n)
        pts.append(np.column_stack([rr*np.cos(a), rr*np.sin(a), np.full(n, s*hl)]))
    return np.vstack(pts) @ R.T+c


def fidelity(shapes, source_tris, density=5e7):
    rng = np.random.default_rng(0)
    raw, outer = [], []
    for i, s in enumerate(shapes):
        p = surface(s, density, rng); raw.append(p)
        keep = np.ones(len(p), bool)
        for j, o in enumerate(shapes):
            if j != i:
                keep &= ~inside(o, p, eps=1e-9)
        outer.append(p[keep])
    src = _sample_tris(source_tris, density, rng)
    d1 = cKDTree(np.vstack(raw)).query(src)[0]
    out = np.vstack(outer)
    d2 = cKDTree(src).query(out)[0] if len(out) else np.zeros(1)
    return {'source_to_shapes_max_mm': float(d1.max()*1e3), 'source_to_shapes_p99_mm': float(np.percentile(d1, 99)*1e3),
            'shapes_to_source_max_mm': float(d2.max()*1e3), 'shapes_to_source_p99_mm': float(np.percentile(d2, 99)*1e3),
            'sampling_spacing_mm': 1e3/math.sqrt(density)}


def inertial(shapes, spacing=1e-4, density=1050.):
    lo = np.full(3, np.inf); hi = -lo
    rng = np.random.default_rng(1)
    for s in shapes:
        p = surface(s, 2e6, rng); lo = np.minimum(lo, p.min(0)); hi = np.maximum(hi, p.max(0))
    axes = [np.arange(a+spacing/2, b, spacing) for a, b in zip(lo, hi)]
    total, first, second = 0, np.zeros(3), np.zeros((3, 3))
    X, Y = np.meshgrid(axes[0], axes[1], indexing='ij')
    for z in axes[2]:
        p = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
        mask = np.zeros(len(p), bool)
        for s in shapes:
            mask |= inside(s, p, eps=0)
        q = p[mask]
        total += len(q); first += q.sum(0); second += q.T @ q
    vol = total*spacing**3
    com = first/total
    cov = second/total-np.outer(com, com)+np.eye(3)*spacing**2/12
    mass = density*vol
    return {'mass_kg': mass, 'center_of_mass_m': com.tolist(), 'tensor_kg_m2': (mass*(np.trace(cov)*np.eye(3)-cov)).tolist(),
            'volume_m3': vol, 'method': f'grid integration of shape union, {spacing*1e3:.2f} mm spacing'}


def convert(source, part_id, threshold=0.05, max_hulls=16):
    tris, prims, deps = source.flatten(part_id)
    full, _, _ = source.flatten(part_id, intercept=False)
    body, method = None, 'coacd'
    if len(tris) and axis_aligned(tris):
        body = grid_boxes(tris, tris)
        method = 'exact_rectilinear_grid_boxes' if body is not None else 'coacd'
    if body is None:
        body = body_hulls(tris, threshold, max_hulls)
    shapes = body+prims
    return {'part_id': part_id, 'shapes': shapes, 'native_primitives': len(prims), 'body_pieces': len(body),
            'body_method': method, 'fidelity': fidelity(shapes, full), 'dependencies': deps}
