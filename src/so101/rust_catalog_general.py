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
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

LDU = 2500.0
FRAME = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])   # LDraw -> body (Z up)

# local primitive geometry, all spanning local y in [-4, 0]; (outer, inner)
PRIMS = {'stud.dat': (6, 0), 'stud3.dat': (4, 0), 'stud3a.dat': (4, 0),
         'stud2.dat': (6, 4), 'stud2a.dat': (6, 4), 'stud4.dat': (8, 6), 'stud4a.dat': (8, 6)}


def _merge_coaxial(shapes):
    """Join touching coaxial cylinders/tubes of identical radii into one."""
    shapes = list(shapes)
    def info(s):
        R = _rot(s['pose']['quat']); ax = R[:, 2]; c = np.asarray(s['pose']['xyz'])
        radii = (s.get('radius_m'), 0.) if s['kind'] == 'cylinder' else (s['outer_radius_m'], s['inner_radius_m'])
        return ax, c, radii
    changed = True
    while changed:
        changed = False
        for i in range(len(shapes)):
            for j in range(i+1, len(shapes)):
                a, b = shapes[i], shapes[j]
                if a['kind'] != b['kind'] or a['kind'] not in ('cylinder', 'annular_tube'):
                    continue
                axa, ca, ra = info(a); axb, cb, rb = info(b)
                if abs(abs(axa @ axb)-1) > 1e-9 or np.linalg.norm(np.cross(cb-ca, axa)) > 1e-9 or \
                        any(abs(x-y) > 1e-12 for x, y in zip(ra, rb)):
                    continue
                ha, hb = a['half_length_m'], b['half_length_m']
                sa, sb = 0., (cb-ca) @ axa
                lo_a, hi_a, lo_b, hi_b = -ha, ha, sb-hb, sb+hb
                if abs(hi_a-lo_b) > 1e-9 and abs(hi_b-lo_a) > 1e-9:
                    continue
                lo, hi = min(lo_a, lo_b), max(hi_a, hi_b)
                m = dict(a)
                m['pose'] = {'xyz': (ca+axa*(lo+hi)/2).tolist(), 'quat': a['pose']['quat']}
                m['half_length_m'] = (hi-lo)/2
                if a['kind'] == 'annular_tube':
                    # a clip that would cut the other segment is the junction
                    # face between them (e.g. raw tube top meeting a native
                    # hollow stud), not a real cut of the merged tube
                    def rim(s, ax_, c_, r_):
                        e1 = np.cross(ax_, [1, 0, 0] if abs(ax_[0]) < .9 else [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax_, e1)
                        return np.array([c_+ax_*z*s['half_length_m']+r_*(math.cos(t)*e1+math.sin(t)*e2)
                                         for z in (-1, 1) for t in np.linspace(0, 2*math.pi, 16, endpoint=False)])
                    keep = []
                    for own, other, (axo, co, ro_) in ((a, b, (axb, cb, rb)), (b, a, (axa, ca, ra))):
                        pts_o = rim(other, axo, co, ro_[0])
                        for cl in own.get('end_clip_planes', []):
                            if np.all(pts_o @ np.asarray(cl['normal']) <= cl['offset_m']+1e-7):
                                keep.append(cl)
                    m['end_clip_planes'] = keep
                m['source_primitive'] = f"{a.get('source_primitive')}+{b.get('source_primitive')}"
                m['_stud'] = False   # a merged column's +Z end is not necessarily a stud tip
                shapes = [s for k, s in enumerate(shapes) if k not in (i, j)]+[m]
                changed = True
                break
            if changed:
                break
    return shapes


def inside_w(tris, points):
    return winding(tris, np.asarray(points))


CYL_FAMILY = {'4-4cyli.dat', '4-4cylo.dat', '4-4cylc.dat', '4-4disc.dat',
              *(f'4-4ring{n}.dat' for n in range(1, 100))}
import re as _re
PARTIAL_CYL = _re.compile(r'^(\d+)-(\d+)cyl(?:i|o|c|s|s2|i2)?\.dat$')


def _tube_shape(mid, axis, ro, ri, half):
    z = np.array([0, 0, 1.]); axis = np.asarray(axis)/np.linalg.norm(axis)
    c = float(np.clip(z @ axis, -1, 1))
    if c > 1-1e-12:
        q = [1., 0, 0, 0]
    elif c < -1+1e-12:
        q = [0., 1, 0, 0]
    else:
        a = np.cross(z, axis); a /= np.linalg.norm(a); th = math.acos(c)
        q = [math.cos(th/2), *(math.sin(th/2)*a)]
    pose = {'xyz': np.asarray(mid).tolist(), 'quat': [float(v) for v in q]}
    if ri:
        return {'kind': 'annular_tube', 'axis': '+Z', 'pose': pose, 'outer_radius_m': ro, 'inner_radius_m': ri,
                'half_length_m': half, 'end_clip_planes': [], 'source_primitive': 'raw_cylinder_pair'}
    return {'kind': 'cylinder', 'pose': pose, 'radius_m': ro, 'half_length_m': half, 'source_primitive': 'raw_cylinder'}


def _junction_centre(pts, s, c, ax):
    """Fan centre that keeps every cap triangle planar for a junction loop lying
    on at most two of the native's bounding planes (flat end + clip planes):
    a point on both planes' intersection line, nearest the axis. None if the
    loop is not on one or two such planes."""
    planes = [(ax, ax @ (c+ax*s['half_length_m'])), (-ax, -ax @ (c-ax*s['half_length_m']))]
    planes += [(np.asarray(cl['normal'], float), cl['offset_m']) for cl in s.get('end_clip_planes', [])]
    uniq = []
    for n, d in planes:
        if not any(np.allclose(n, m, atol=1e-7) and abs(d-e) < 1e-9 for m, e in uniq):
            uniq.append((n, d))
    planes = uniq
    on = [np.abs(pts @ n-d) < 1e-7 for n, d in planes]
    used = [i for i, m in enumerate(on) if m.any()]
    if not np.all(np.any(on, axis=0)):
        return None
    used = [i for i in used if on[i].sum() >= 2]
    if len(used) == 1:
        n, d = planes[used[0]]
        return pts.mean(0) if np.all(on[used[0]]) else None
    if len(used) != 2:
        return None
    (n1, d1), (n2, d2) = planes[used[0]], planes[used[1]]
    u = np.cross(n1, n2)
    if np.linalg.norm(u) < 1e-9:
        return None
    # point on both planes nearest to the axis point at the loop's mean height
    A = np.vstack([n1, n2, u]); b = np.array([d1, d2, u @ c])
    p = np.linalg.solve(A, b)
    # slide along the line to the point nearest the axis
    u /= np.linalg.norm(u); w = np.cross(ax, u)
    if np.linalg.norm(w) > 1e-9:
        rel = p-c; t = -(rel-np.outer([rel @ ax], ax)[0]) @ (u-ax*(u @ ax))/max(1e-12, np.linalg.norm(u-ax*(u @ ax))**2)
        p = p+u*t
    return p


def _reduce_clips(shape, clips, tris, n=4000):
    """Drop clip planes whose cut-away part of the shape lies entirely inside the
    source body (overlap with body material is harmless in a union). Returns
    the smallest such subset with <= MAX_CLIPS planes, or None."""
    from itertools import combinations
    rng = np.random.default_rng(7)
    R, c = _rot(shape['pose']['quat']), np.asarray(shape['pose']['xyz'])
    ro = shape.get('outer_radius_m', shape.get('radius_m')); ri = shape.get('inner_radius_m', 0.)
    hl = shape['half_length_m']
    rr = np.sqrt(rng.uniform(ri*ri, ro*ro, n)); a = rng.uniform(0, 2*math.pi, n); z = rng.uniform(-hl, hl, n)
    P = np.column_stack([rr*np.cos(a), rr*np.sin(a), z]) @ R.T+c
    W = winding(tris, P) > 0.5
    for k in range(MAX_CLIPS, 0, -1):
        for keep in combinations(range(len(clips)), k):
            kept = [clips[i] for i in keep]
            inside_kept = np.all([P @ np.asarray(cl['normal']) <= cl['offset_m']+1e-12 for cl in kept], axis=0)
            inside_all = np.all([P @ np.asarray(cl['normal']) <= cl['offset_m']+1e-12 for cl in clips], axis=0)
            extra = inside_kept & ~inside_all
            if extra.any() and W[extra].mean() > 0.999:
                return kept
    return None


def _close_openings(tris, natives, tol=1e-9):
    """Cap boundary loops that lie on the attached end face of a removed native."""
    from collections import defaultdict
    key = lambda v: tuple(np.round(v*1e9).astype(np.int64))
    edges = defaultdict(int); point = {}
    for t in tris:
        for i in range(3):
            a, b = key(t[i]), key(t[(i+1) % 3])
            point[a], point[b] = t[i], t[(i+1) % 3]
            edges[(a, b)] += 1
    boundary = {(a, b) for (a, b), n in edges.items() if edges.get((b, a), 0) == 0}
    if not boundary:
        return tris
    nxt = defaultdict(list)
    for a, b in boundary:
        nxt[b].append(a)          # walk reversed edges -> correctly oriented cap
    added = []
    seen = set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [start], start
        while True:
            seen.add(cur)
            if not nxt[cur]:
                loop = None; break
            cur = nxt[cur][0]
            if cur == start:
                break
            if cur in seen:
                loop = None; break
            loop.append(cur)
        if not loop or len(loop) < 3:
            continue
        pts = np.array([point[k] for k in loop])
        ok = False; centre_override = None
        for s in natives:
            R = _rot(s['pose']['quat']); c = np.asarray(s['pose']['xyz']); ax = R[:, 2]
            r = s.get('radius_m', s.get('outer_radius_m'))
            for end in (c+ax*s['half_length_m'], c-ax*s['half_length_m']):
                rel = pts-end
                if np.all(np.abs(rel @ ax) < 1e-7) and np.all(np.linalg.norm(rel-np.outer(rel @ ax, ax), axis=1) <= r*1.001):
                    ok = True
            # clipped junction: loop lies on the native's own lateral surface
            # (outer or inner radius) within its axial extent, e.g. an underside
            # tube meeting a sloped roof (3039)
            if not ok and s.get('end_clip_planes'):
                rel = pts-c; h = rel @ ax; rad = np.linalg.norm(rel-np.outer(h, ax), axis=1)
                for rr in (r, s.get('inner_radius_m', 0.)):
                    if rr > 0 and np.all(np.abs(rad-rr) < 1e-6) and np.all(np.abs(h) <= s['half_length_m']+1e-7):
                        ok = _junction_centre(pts, s, c, ax)
                        if ok is not None:
                            centre_override = ok; ok = True
                        else:
                            ok = False
        if ok:
            centre = centre_override if centre_override is not None else pts.mean(0)
            for i in range(len(pts)):
                added.append([centre, pts[i], pts[(i+1) % len(pts)]])
    if added:
        tris = np.vstack([tris, np.asarray(added)])
    return tris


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

    def flatten(self, part_id, intercept=True, groups=None):
        tris, prims, deps = [], [], set()
        tagged = []   # (kind, M, t, first, last) for cylinder-family primitive surfaces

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
                    first = len(tris)
                    visit(child, M2, t2, inverted ^ invert_next ^ (np.linalg.det(m) < 0), stack+(key,))
                    if groups is not None and child.startswith('p/') and (base in CYL_FAMILY or PARTIAL_CYL.match(base)):
                        tagged.append((base, M2, t2, first, len(tris)))
                    invert_next = False
                elif f[0] in ('3', '4'):
                    n = int(f[0])
                    p = np.array([float(x) for x in f[2:2+3*n]]).reshape(n, 3) @ M.T+t
                    for idx in ((0, 1, 2),) if n == 3 else ((0, 1, 2), (0, 2, 3)):
                        tri = p[list(idx)]
                        tris.append(tri[[0, 2, 1]] if cw ^ inverted else tri)
        visit(self.resolve(part_id+'.dat'), np.eye(3), np.zeros(3), False, ())
        tris = np.asarray(tris).reshape(-1, 3, 3) @ FRAME.T/LDU
        if groups is not None:
            groups.extend(tagged)
            return tris, prims, sorted(deps)
        if len(tris):
            area = np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1)
            tris = tris[area > 1e-14]
        return tris, prims, sorted(deps)

    def flatten_with_cylinders(self, part_id):
        """Flatten, then turn full-circle solid pins / annular tubes made of
        raw cylinder primitives into native shapes (classified by winding)."""
        groups = []
        tris, prims, deps = self.flatten(part_id, groups=groups)
        if len(tris) == 0:
            return tris, prims, deps
        cyl, caps = [], []
        for name, M, t, a, b in groups:
            ex, ey, ez = M[:, 0], M[:, 1], M[:, 2]
            rx, rz, h = np.linalg.norm(ex), np.linalg.norm(ez), np.linalg.norm(ey)
            if h == 0 or abs(rx-rz) > 1e-3*max(rx, 1) or abs(ex @ ey) > 1e-3*rx*h or abs(ez @ ey) > 1e-3*rz*h or abs(ex @ ez) > 1e-3*rx*rz:
                continue
            axis = FRAME @ (ey/h)
            p0 = FRAME @ t/LDU
            m = PARTIAL_CYL.match(name)
            if m:
                cyl.append({'frac': int(m.group(1))/int(m.group(2)), 'axis': axis, 'p0': p0, 'r': rx/LDU, 'range': (a, b)})
            elif name in ('4-4disc.dat',) or name.startswith('4-4ring'):
                inner, outer = (0., 1.) if name == '4-4disc.dat' else (float(name[7:-4]), float(name[7:-4])+1)
                caps.append({'axis': axis, 'p0': p0, 'ri': inner*rx/LDU, 'ro': outer*rx/LDU, 'range': (a, b)})
        remove, natives = set(), []

        def coaxial(c, d):
            return abs(abs(c['axis'] @ d['axis'])-1) < 1e-6 and np.linalg.norm(np.cross(d['p0']-c['p0'], c['axis'])) < 1e-9

        # clusters: coaxial cylinder surfaces of one radius with full angular coverage
        clusters = []
        for c in cyl:
            for cl in clusters:
                if coaxial(cl[0], c) and abs(cl[0]['r']-c['r']) < 1e-9:
                    cl.append(c); break
            else:
                clusters.append([c])
        full = []
        for cl in clusters:
            # angular coverage per axial band; require >= 360 deg somewhere
            idx = [i for c in cl for i in range(*c['range'])]
            if not idx:
                continue
            ax = cl[0]['axis']; base = cl[0]['p0']
            v = tris[idx].reshape(-1, 3)
            rel = v-base; h = rel @ ax
            perp = rel-np.outer(h, ax)
            e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < .9 else [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
            ang = np.arctan2(perp @ e2, perp @ e1)
            bins = np.unique(np.round((ang+np.pi)/(2*np.pi)*16).astype(int) % 16)
            if len(bins) < 16:
                # partial coverage is fine when the cluster continues a native
                # tube/pin of the same radius on the same axis (e.g. the part of an
                # underside tube between stud4a's top and a valley roof, 3046)
                cont_native = False
                for s in prims:
                    if s['kind'] not in ('annular_tube', 'cylinder'):
                        continue
                    radii = (s.get('radius_m'),) if s['kind'] == 'cylinder' else (s['outer_radius_m'], s['inner_radius_m'])
                    R_ = _rot(s['pose']['quat']); c_ = np.asarray(s['pose']['xyz'])
                    if any(rr is not None and abs(rr-cl[0]['r']) < 1e-9 for rr in radii) and abs(abs(R_[:, 2] @ ax)-1) < 1e-6 \
                            and np.linalg.norm(np.cross(c_-base, ax)) < 1e-9:
                        cont_native = True
                if not cont_native:
                    continue
            full.append({'r': cl[0]['r'], 'axis': ax, 'base': base, 'idx': idx, 'hmin': h.min(), 'hmax': h.max(),
                         'verts': v, 'h': h})
        used = set()
        if os.environ.get('DEBUG_CYL'):
            print('clusters', [(len(cl), round(cl[0]['r']*2500, 2)) for cl in clusters],
                  'full', [(round(f_['r']*2500, 2), round(f_['hmin']*2500, 1), round(f_['hmax']*2500, 1)) for f_ in full])

        def end_caps(ax, base, ends, ri, ro):
            hit = []
            for k, cap in enumerate(caps):
                if abs(abs(cap['axis'] @ ax)-1) < 1e-6 and np.linalg.norm(np.cross(cap['p0']-base, ax)) < 1e-9 \
                        and any(abs((cap['p0']-base) @ ax-e) < 1e-9 for e in ends) \
                        and cap['ri'] >= ri-1e-9 and cap['ro'] <= ro+1e-9:
                    hit.append(k)
            return hit

        def clip_planes(fc, material_ends):
            """Body faces through a slanted cylinder end -> outward clip planes."""
            planes = []
            rest_idx = np.setdiff1d(np.arange(len(tris)), np.array(sorted(remove | set(fc['idx'])), int))
            cand = tris[rest_idx]
            n = np.cross(cand[:, 1]-cand[:, 0], cand[:, 2]-cand[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
            d = np.einsum('ij,ij->i', n, cand[:, 0])
            uniq = {tuple(np.round(np.append(a, b), 9)) for a, b in zip(n, d)}
            midh = (fc['hmin']+fc['hmax'])/2
            for which, e in material_ends:
                end_v = fc['verts'][fc['h'] > midh] if which == 'max' else fc['verts'][fc['h'] < midh]
                if np.allclose((end_v-fc['base']) @ fc['axis'], e, atol=1e-9):
                    continue  # flat end: the axial extent already bounds it
                for k in uniq:
                    nn, dd = np.array(k[:3]), k[3]
                    if abs(nn @ fc['axis']) < 1e-6:
                        continue
                    on = np.abs(end_v @ nn-dd) < 1e-7
                    if on.sum() >= 3:
                        # outward = the side with no cylinder surface beyond it (a
                        # real cut bounds the whole cluster); if surface lies on
                        # both sides it is an intermediate ring, not a cut. (Probe
                        # points flipped 3039's slope clip; 3665's axis ends are
                        # equidistant from its cut.)
                        sv = fc['verts'] @ nn-dd
                        npos, nneg = int((sv > 1e-7).sum()), int((sv < -1e-7).sum())
                        if min(npos, nneg) > 0.1*len(sv):
                            if os.environ.get('DEBUG_CYL'):
                                print('clip rejected (surface both sides)', nn.round(3), dd, 'sv range mm', round(sv.min()*1e3, 3), round(sv.max()*1e3, 3), 'n+', npos, 'n-', nneg)
                            continue
                        # a few stray vertices beyond the cut (LDraw seam slivers)
                        # are tolerated here; the fidelity gate bounds any error
                        out = nn if npos <= nneg else -nn
                        off = float(out @ end_v[on][0])
                        planes.append({'normal': out.tolist(), 'offset_m': off})
            # dedupe
            seen, res = set(), []
            for p in planes:
                key = tuple(np.round(p['normal'] + [p['offset_m']], 9))
                if key not in seen:
                    seen.add(key); res.append(p)
            return res

        for i, fc in enumerate(full):
            if i in used:
                continue
            ax = fc['axis']
            mid = fc['base']+ax*(fc['hmin']+fc['hmax'])/2
            e1 = np.cross(ax, [1, 0, 0] if abs(ax[0]) < .9 else [0, 1, 0]); e1 /= np.linalg.norm(e1)
            partner = None
            for j, d in enumerate(full):
                if j != i and j not in used and abs(abs(d['axis'] @ ax)-1) < 1e-6 and \
                        np.linalg.norm(np.cross(d['base']-fc['base'], ax)) < 1e-9 and abs(d['r']-fc['r']) > 1e-9:
                    partner = j; break
            if partner is not None:
                d = full[partner]
                ro, ri = max(fc['r'], d['r']), min(fc['r'], d['r'])
                lo, hi = min(fc['hmin'], d['hmin']), max(fc['hmax'], d['hmax'])
                mid = fc['base']+ax*(lo+hi)/2
                probes = []
                for fr in (0.1, 0.3, 0.5, 0.7, 0.9):
                    m_ = fc['base']+ax*(lo+(hi-lo)*fr)
                    probes += [m_+e1*(ro+ri)/2, m_]
                w = inside_w(tris, probes).reshape(-1, 2)
                continues_native = False
                for s in prims:
                    if s['kind'] != 'annular_tube' or abs(s['outer_radius_m']-ro) > 1e-9 or abs(s['inner_radius_m']-ri) > 1e-9:
                        continue
                    R_ = _rot(s['pose']['quat']); c_ = np.asarray(s['pose']['xyz'])
                    if abs(abs(R_[:, 2] @ ax)-1) > 1e-6 or np.linalg.norm(np.cross(c_-fc['base'], ax)) > 1e-9:
                        continue
                    sc = (c_-fc['base']) @ ax
                    if min(abs(sc+s['half_length_m']-lo), abs(sc-s['half_length_m']-hi),
                           abs(sc+s['half_length_m']-hi), abs(sc-s['half_length_m']-lo)) < 1e-9:
                        continues_native = True
                if continues_native or np.any((w[:, 0] > 0.9) & (w[:, 1] < 0.1)):
                    outer_fc = fc if fc['r'] > d['r'] else d
                    shape = _tube_shape(mid, ax, ro, ri, (hi-lo)/2)
                    clips = clip_planes(outer_fc, [('max', outer_fc['hmax']), ('min', outer_fc['hmin'])])
                    if len(clips) > MAX_CLIPS:
                        clips = _reduce_clips(shape, clips, tris)
                    if clips is None or len(clips) > MAX_CLIPS:
                        if os.environ.get('DEBUG_CYL'):
                            print('tube rejected: clips', clips)
                        # more planes than the engine supports and none can be
                        # dropped -> keep the raw faces instead of a bogus native
                        continue
                    used.update((i, partner)); remove.update(fc['idx']); remove.update(d['idx'])
                    for k in end_caps(ax, fc['base'], (lo, hi), ri, ro):
                        remove.update(range(*caps[k]['range']))
                    shape['end_clip_planes'] = clips
                    natives.append(shape)
                continue
            e2 = np.cross(ax, e1)
            w = inside_w(tris, [mid]+[mid+d*fc['r']*1.1 for d in (e1, -e1, e2, -e2)])
            if os.environ.get('DEBUG_CYL'):
                print('solid probe r', round(fc['r']*2500, 2), np.round(w, 2))
            w = [w[0], min(w[1:])]
            cont = False
            for s in prims:
                if s['kind'] != 'cylinder' or abs(s['radius_m']-fc['r']) > 1e-9:
                    continue
                R_ = _rot(s['pose']['quat']); c_ = np.asarray(s['pose']['xyz'])
                if abs(abs(R_[:, 2] @ ax)-1) > 1e-6 or np.linalg.norm(np.cross(c_-fc['base'], ax)) > 1e-9:
                    continue
                sc = (c_-fc['base']) @ ax
                if min(abs(sc+s['half_length_m']-fc['hmin']), abs(sc-s['half_length_m']-fc['hmax']),
                       abs(sc+s['half_length_m']-fc['hmax']), abs(sc-s['half_length_m']-fc['hmin'])) < 1e-9:
                    cont = True
            if cont or (w[0] > 0.9 and w[1] < 0.1):
                clips = clip_planes(fc, [('max', fc['hmax']), ('min', fc['hmin'])])
                if len(clips) > MAX_CLIPS:
                    clips = _reduce_clips(_tube_shape(mid, ax, fc['r'], 0., (fc['hmax']-fc['hmin'])/2), clips, tris)
                    if clips is None:
                        continue
                if clips:
                    shape = _tube_shape(mid, ax, fc['r'], 0., (fc['hmax']-fc['hmin'])/2)
                    shape['end_clip_planes'] = clips
                    used.add(i); remove.update(fc['idx'])
                    for k in end_caps(ax, fc['base'], (fc['hmin'], fc['hmax']), 0, fc['r']):
                        remove.update(range(*caps[k]['range']))
                    natives.append(shape)
                    continue
                shape = _tube_shape(mid, ax, fc['r'], 0., (fc['hmax']-fc['hmin'])/2)
                used.add(i); remove.update(fc['idx'])
                for k in end_caps(ax, fc['base'], (fc['hmin'], fc['hmax']), 0, fc['r']):
                    remove.update(range(*caps[k]['range']))
                natives.append(shape)
        if remove:
            keep = np.ones(len(tris), bool); keep[list(remove)] = False
            rest = tris[keep]
            # close the body where a removed pin/tube was attached through an opening
            rest = _close_openings(rest, natives)
            tris = rest
        if len(tris):
            area = np.linalg.norm(np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]), axis=1)
            tris = tris[area > 1e-14]
        return tris, _merge_coaxial(prims+natives), deps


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
                'inner_radius_m': inner*rx/LDU, 'half_length_m': half, 'end_clip_planes': [], 'source_primitive': name,
                # unscaled hollow top stud (stud2/stud2a): +Z end is the stud tip
                '_stud': bool(name in ('stud2.dat', 'stud2a.dat') and abs(rx-1) < 1e-9 and abs(h-1) < 1e-9)}
    return {'kind': 'cylinder', 'pose': pose, 'radius_m': outer*rx/LDU, 'half_length_m': half, 'source_primitive': name,
            # unscaled p/stud.dat: its local +Z end is the stud tip (axis = primitive -y)
            '_stud': bool(name == 'stud.dat' and abs(rx-1) < 1e-9 and abs(h-1) < 1e-9)}


# ------------------------------------------------------------- prism bodies
def prism_axis(tris, tol=1e-7):
    """Axis A such that every face is either perpendicular to A (cap) or has a
    normal perpendicular to A (wall). Then the body is piecewise a prism."""
    n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    for a in range(3):
        c = np.abs(n[:, a])
        if np.all((c < tol) | (c > 1-tol)):
            return a
    return None


def _section(tris, axis, level):
    """2D material region of the body at coordinate `level` along axis."""
    import shapely
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
    o = [i for i in range(3) if i != axis]
    segs = []
    for t in tris:
        d = t[:, axis]-level
        if d.min() >= 0 or d.max() <= 0:
            continue
        pts = []
        for i in range(3):
            a, b = t[i], t[(i+1) % 3]
            da, db = d[i], d[(i+1) % 3]
            if (da < 0) != (db < 0):
                p = a+(b-a)*(da/(da-db))
                pts.append((round(p[o[0]], 12), round(p[o[1]], 12)))
        if len(pts) == 2 and pts[0] != pts[1]:
            segs.append(LineString(pts))
    if not segs:
        return None
    faces = list(polygonize(unary_union(segs)))
    if not faces:
        return None
    # classify each planar face of the arrangement by winding at an interior point
    keep = []
    for f in faces:
        p = f.representative_point()
        q = np.zeros(3); q[axis] = level; q[o[0]], q[o[1]] = p.x, p.y
        if winding(tris, q[None])[0] > 0.5:
            keep.append(f)
    return unary_union(keep) if keep else None


def _circle(p, q, r):
    ax, ay = p; bx, by = q; cx, cy = r
    d = 2*(ax*(by-cy)+bx*(cy-ay)+cx*(ay-by))
    if abs(d) < 1e-18:
        return None
    ux = ((ax*ax+ay*ay)*(by-cy)+(bx*bx+by*by)*(cy-ay)+(cx*cx+cy*cy)*(ay-by))/d
    uy = ((ax*ax+ay*ay)*(cx-bx)+(bx*bx+by*by)*(ax-cx)+(cx*cx+cy*cy)*(bx-ax))/d
    return np.array([ux, uy]), math.hypot(ax-ux, ay-uy)


def extract_arcs(poly, min_pts=5, tol=2e-7):
    """Replace runs of >=min_pts consecutive CONVEX co-circular vertices of a CCW
    ring by their chord. Returns (new ring, [(centre, radius, a, b)])."""
    pts = [np.asarray(p, float) for p in poly]
    # drop collinear T-junction vertices (LDraw facets split by neighbours)
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i-1], pts[i], pts[(i+1) % len(pts)]
            cr = (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])
            if abs(cr) <= 1e-9*np.linalg.norm(c-a)**2:
                del pts[i]; changed = True; break
    poly = [tuple(p) for p in pts]
    n = len(pts)
    if n < min_pts+2:
        return poly, []
    def convex_at(i):
        a, b, c = pts[i-1], pts[i], pts[(i+1) % n]
        return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]) > 0
    on = [False]*n
    arcs = []
    used = [False]*n
    start = 0
    # rotate so we start at a non-arc vertex if possible
    for i in range(n):
        if not convex_at(i):
            start = i; break
    i = 0
    order = [(start+k) % n for k in range(n)]
    k = 0
    while k < n:
        best = None
        for L in range(n-1, min_pts-1, -1):
            if k+L > n:
                continue
            idx = order[k:k+L]
            c = _circle(pts[idx[0]], pts[idx[L//2]], pts[idx[-1]])
            if c is None or c[1] > 1:
                continue
            ctr, r = c
            if all(abs(np.linalg.norm(pts[j]-ctr)-r) < tol*max(1, r*1e3) for j in idx) and all(convex_at(j) for j in idx[1:-1]):
                # equal chord lengths -> regular facets of one source circle
                seg = [np.linalg.norm(pts[idx[t+1]]-pts[idx[t]]) for t in range(L-1)]
                if max(seg)-min(seg) < 2e-3*max(seg):
                    best = (L, ctr, r); break
        if best:
            L, ctr, r = best
            idx = order[k:k+L]
            arcs.append((ctr, r, pts[idx[0]], pts[idx[-1]], pts[idx[L//2]]))
            for j in idx[1:-1]:
                used[j] = True
            k += L-1
        else:
            k += 1
    ring = [tuple(pts[j]) for j in range(n) if not used[j]]
    return ring, arcs


def find_arcs(ring, min_pts=4, tol=2e-7):
    """Runs of consecutive co-circular, equally spaced, convex vertices of a
    CCW ring -> [(centre, radius, [vertices...])]. Collinear T-junctions are
    removed first."""
    pts = [np.asarray(p, float) for p in ring]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i-1], pts[i], pts[(i+1) % len(pts)]
            if abs((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])) <= 1e-9*np.linalg.norm(c-a)**2:
                del pts[i]; changed = True; break
    n = len(pts)
    def convex_at(i):
        a, b, c = pts[i-1], pts[i], pts[(i+1) % n]
        return (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]) > 0
    start = next((i for i in range(n) if not convex_at(i)), 0)
    order = [(start+k) % n for k in range(n)]
    arcs, k = [], 0
    while k < n:
        best = None
        for L in range(n-2, min_pts-1, -1):
            if k+L > n:
                continue
            idx = order[k:k+L]
            c = _circle(pts[idx[0]], pts[idx[L//2]], pts[idx[-1]])
            if c is None:
                continue
            ctr, r = c
            if r > 1 or not all(abs(np.linalg.norm(pts[j]-ctr)-r) < tol*max(1, r*1e3) for j in idx):
                continue
            if not all(convex_at(j) for j in idx[1:-1]):
                continue
            seg = [np.linalg.norm(pts[idx[t+1]]-pts[idx[t]]) for t in range(L-1)]
            if max(seg)-min(seg) < 2e-3*max(seg):
                best = (ctr, r, [pts[j] for j in idx]); break
        if best:
            arcs.append(best); k += len(best[2])-1
        else:
            k += 1
    return arcs


def _arc_angle(ctr, p):
    return math.atan2(p[1]-ctr[1], p[0]-ctr[0])


MAX_CLIPS = int(os.environ.get('MAX_CLIPS', '2'))   # engine limit per shape (#282 raises to 4)


def _full_circle(ring, tol=2e-7):
    pts = [np.asarray(p, float) for p in ring]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i-1], pts[i], pts[(i+1) % len(pts)]
            if abs((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])) <= 1e-9*np.linalg.norm(c-a)**2:
                del pts[i]; changed = True; break
    if len(pts) < 8:
        return None
    ctr = np.mean(pts, axis=0)
    r = np.array([np.linalg.norm(p-ctr) for p in pts])
    if r.max()-r.min() > max(tol, 2e-3*r.mean()):
        return None
    return ctr, float(r.mean())


def arch_primitives(pg, axis, lo, hi, o, haus_tol=3e-4):
    """Section = convex polygon H minus one disc (an arch / concave arc cut into
    a convex outline) -> one annular tube, inner radius = arc radius, clipped
    by H's edges (needs MAX_CLIPS >= edges). Returns (shapes, covers)."""
    from shapely.geometry import Polygon, Point
    if MAX_CLIPS < 3 or pg.interiors:
        return [], []
    ext = list(pg.exterior.coords)[:-1]
    if not Polygon(ext).exterior.is_ccw:
        ext = ext[::-1]
    arcs = [a for a in find_arcs(ext[::-1]) if len(a[2]) >= 4]
    if len(arcs) != 1:
        return [], []
    ctr, r, _vs = arcs[0][0], arcs[0][1], arcs[0][2]
    H = pg.convex_hull
    hv = np.asarray(H.exterior.coords)[:-1]
    keep = [hv[i] for i in range(len(hv)) if abs((hv[i][0]-hv[i-1][0])*(hv[(i+1) % len(hv)][1]-hv[i-1][1]) -
                                                  (hv[i][1]-hv[i-1][1])*(hv[(i+1) % len(hv)][0]-hv[i-1][0])) > 1e-14]
    hv = np.asarray(keep)
    if len(hv) > MAX_CLIPS:
        return [], []
    if not Polygon(hv).exterior.is_ccw:
        hv = hv[::-1]
    model = Polygon(hv).difference(Point(ctr).buffer(r, 256))
    if model.is_empty or model.symmetric_difference(pg).area > 0.02*pg.area or \
            model.hausdorff_distance(pg) > haus_tol:
        return [], []
    outer = max(np.linalg.norm(v-ctr) for v in hv)*1.0001
    c3 = np.zeros(3); c3[axis] = (lo+hi)/2; c3[o[0]], c3[o[1]] = ctr
    ax3 = np.zeros(3); ax3[axis] = 1.
    tube = _tube_shape(c3, ax3, outer, r, (hi-lo)/2)
    clips = []
    for a, b in zip(hv, np.roll(hv, -1, axis=0)):
        d = b-a; n2 = np.array([d[1], -d[0]]); n2 /= np.linalg.norm(n2)
        n3 = np.zeros(3); n3[o[0]], n3[o[1]] = n2
        p3 = np.zeros(3); p3[o[0]], p3[o[1]] = a
        clips.append({'normal': n3.tolist(), 'offset_m': float(n3 @ p3)})
    tube['end_clip_planes'] = clips; tube['source_primitive'] = 'arch_cell'
    return [tube], [pg]


def holed_wall_primitives(pg, axis, lo, hi, o):
    """Section polygon with round through-holes -> one clipped annular tube per
    hole cell (needs MAX_CLIPS >= edges of the cell). Returns (shapes, covers)."""
    from shapely.geometry import Polygon, LineString, box as sbox
    from shapely.ops import split
    if MAX_CLIPS < 3 or not pg.interiors:
        return [], []
    holes = []
    for h in pg.interiors:
        c = _full_circle(list(h.coords)[:-1])
        if c is None:
            return [], []
        holes.append(c)
    ext = Polygon(pg.exterior)
    if abs(ext.convex_hull.area-ext.area) > 1e-12*ext.area:
        return [], []
    # cut the exterior into one cell per hole along the longer bbox axis
    minx, miny, maxx, maxy = ext.bounds
    k = 0 if (maxx-minx) >= (maxy-miny) else 1
    holes.sort(key=lambda c: c[0][k])
    cells, prev = [], (minx if k == 0 else miny)
    for i, (ctr, r) in enumerate(holes):
        nxt = ((holes[i+1][0][k]+ctr[k])/2) if i+1 < len(holes) else (maxx if k == 0 else maxy)
        cut = sbox(prev, miny-1, nxt, maxy+1) if k == 0 else sbox(minx-1, prev, maxx+1, nxt)
        cell = ext.intersection(cut)
        prev = nxt
        if cell.geom_type != 'Polygon':
            return [], []
        cell = cell.simplify(1e-9)
        cv = np.asarray(cell.exterior.coords)[:-1]
        # drop collinear vertices (shapely may keep them at tolerance 0)
        keep = []
        for i in range(len(cv)):
            a, b, c_ = cv[i-1], cv[i], cv[(i+1) % len(cv)]
            if abs((b[0]-a[0])*(c_[1]-a[1])-(b[1]-a[1])*(c_[0]-a[0])) > 1e-14:
                keep.append(b)
        cv = np.asarray(keep)
        disc = Polygon([(ctr[0]+r*math.cos(t), ctr[1]+r*math.sin(t)) for t in np.linspace(0, 2*math.pi, 64, endpoint=False)])
        if len(cv) > MAX_CLIPS or not Polygon(cv).buffer(1e-9).contains(disc):
            return [], []   # cell too complex or hole not inside its own cell
        if not Polygon(cv).exterior.is_ccw:
            cv = cv[::-1]
        outer = max(np.linalg.norm(v-ctr) for v in cv)*1.0001
        c3 = np.zeros(3); c3[axis] = (lo+hi)/2; c3[o[0]], c3[o[1]] = ctr
        ax3 = np.zeros(3); ax3[axis] = 1.
        tube = _tube_shape(c3, ax3, outer, r, (hi-lo)/2)
        clips = []
        for a, b in zip(cv, np.roll(cv, -1, axis=0)):
            d = b-a; n2 = np.array([d[1], -d[0]]); n2 /= np.linalg.norm(n2)   # outward for CCW
            n3 = np.zeros(3); n3[o[0]], n3[o[1]] = n2
            p3 = np.zeros(3); p3[o[0]], p3[o[1]] = a
            clips.append({'normal': n3.tolist(), 'offset_m': float(n3 @ p3)})
        tube['end_clip_planes'] = clips; tube['source_primitive'] = 'holed_wall_cell'
        cells.append(tube)
    return cells, [pg]   # the cells exactly tile the holed polygon


def section_round_primitives(pg, axis, lo, hi, o):
    """Round primitives inside one section polygon (exact source vertices).
    Returns (shapes, polygons they cover)."""
    from shapely.geometry import Polygon
    shapes, covers = [], []
    ext = list(pg.exterior.coords)[:-1]
    if not Polygon(ext).exterior.is_ccw:
        ext = ext[::-1]
    outer = find_arcs(ext)
    holes = []
    for h in pg.interiors:
        hr = list(h.coords)[:-1]
        if not Polygon(hr).exterior.is_ccw:
            hr = hr[::-1]
        holes += find_arcs(hr)
    used_h = set()
    def place(ctr):
        c3 = np.zeros(3); c3[axis] = (lo+hi)/2; c3[o[0]], c3[o[1]] = ctr
        ax3 = np.zeros(3); ax3[axis] = 1.
        return c3, ax3
    def plane_through(p, q, keep_side_pt):
        d = q-p; n2 = np.array([d[1], -d[0]]); n2 /= np.linalg.norm(n2)
        if n2 @ (keep_side_pt-p) > 0:
            n2 = -n2
        n3 = np.zeros(3); n3[o[0]], n3[o[1]] = n2
        p3 = np.zeros(3); p3[o[0]], p3[o[1]] = p
        return {'normal': n3.tolist(), 'offset_m': float(n3 @ p3)}
    for ctr, r, vs in outer:
        span = (_arc_angle(ctr, vs[-1])-_arc_angle(ctr, vs[0])) % (2*math.pi)
        # concentric inner arc on a hole -> annular sector (<= 180 deg)
        partner = None
        for j, (c2, r2, v2) in enumerate(holes):
            if j not in used_h and np.linalg.norm(c2-ctr) < 1e-7 and r2 < r:
                partner = j; break
        mid = vs[len(vs)//2]
        if partner is not None and span <= math.pi+1e-6:
            c2, r2, v2 = holes[partner]
            # keep the outer arc's angular range only
            a0, a1 = _arc_angle(ctr, vs[0]), _arc_angle(ctr, vs[-1])
            inner = [p for p in v2 if (( _arc_angle(ctr, p)-a0) % (2*math.pi)) <= span+1e-6]
            if len(inner) >= 2:
                used_h.add(partner)
                c3, ax3 = place(ctr)
                tube = _tube_shape(c3, ax3, r, r2, (hi-lo)/2)
                clips = []
                for edge in (vs[0], vs[-1]):
                    clips.append(plane_through(ctr, edge, mid))
                if span >= math.pi-1e-6:
                    clips = [plane_through(vs[0], vs[-1], mid)]
                tube['end_clip_planes'] = clips; tube['source_primitive'] = 'section_annular_sector'
                shapes.append(tube)
                inner_sorted = sorted(inner, key=lambda p: (_arc_angle(ctr, p)-a0) % (2*math.pi))
                covers.append(Polygon([tuple(p) for p in vs]+[tuple(p) for p in reversed(inner_sorted)]))
                continue
        c3, ax3 = place(ctr)
        cyl = _tube_shape(c3, ax3, r, 0., (hi-lo)/2)
        cyl['end_clip_planes'] = [plane_through(vs[0], vs[-1], mid)]
        cyl['source_primitive'] = 'section_arc_segment'
        shapes.append(cyl)
        covers.append(Polygon([tuple(p) for p in vs]))
    return shapes, covers


def _convex_pieces_rays(region, tol=1e-12, depth=0):
    """Convex decomposition by extending an edge at each reflex vertex until it
    hits the boundary. Cuts follow the polygon's own edge lines, so neighbouring
    slabs with similar sections get identical pieces (which then merge in 3D).
    Returns a list of CCW vertex lists, or None if it fails."""
    from shapely.geometry import Polygon, LineString
    from shapely.ops import split
    if depth > 40:
        return None
    polys = list(region.geoms) if hasattr(region, 'geoms') else [region]
    out = []
    for pg in polys:
        pg = pg.buffer(0)
        if pg.is_empty or pg.area < 1e-14:
            continue
        if pg.interiors:
            return None
        v = list(pg.exterior.coords)[:-1]
        if not Polygon(v).exterior.is_ccw:
            v = v[::-1]
        n = len(v)
        reflex = None
        for i in range(n):
            a, b, c = np.array(v[i-1]), np.array(v[i]), np.array(v[(i+1) % n])
            cr = (b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])
            if cr < -1e-9*np.linalg.norm(b-a)*np.linalg.norm(c-b):
                reflex = (a, b, c); break
        if reflex is None:
            out.append(v); continue
        a, b, c = reflex
        d = (b-a)/np.linalg.norm(b-a)
        L = 4*max(pg.bounds[2]-pg.bounds[0], pg.bounds[3]-pg.bounds[1])
        cut = LineString([tuple(b-d*1e-12), tuple(b+d*L)])
        try:
            parts = split(pg, cut)
        except Exception:
            return None
        parts = [p for p in parts.geoms if p.area > 1e-16]
        if len(parts) < 2:
            # try the other edge
            d = (b-c)/np.linalg.norm(b-c)
            parts = [p for p in split(pg, LineString([tuple(b-d*1e-12), tuple(b+d*L)])).geoms if p.area > 1e-16]
            if len(parts) < 2:
                return None
        for p in parts:
            sub = _convex_pieces_rays(p, tol, depth+1)
            if sub is None:
                return None
            out += sub
    return out


def _convex_pieces_2d(region, tol=1e-12):
    import shapely
    from shapely.geometry import Polygon
    tri = shapely.constrained_delaunay_triangles(region)
    pieces = [list(Polygon(t).exterior.coords)[:-1] for t in tri.geoms]
    pieces = [p if Polygon(p).exterior.is_ccw else p[::-1] for p in pieces]

    def cross(o, a, b):
        return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])

    def clean(p):
        p = list(p); ch = True
        while ch and len(p) > 3:
            ch = False
            for i in range(len(p)):
                if abs(cross(p[i-1], p[i], p[(i+1) % len(p)])) <= tol:
                    del p[i]; ch = True; break
        return p

    def convex(p):
        return all(cross(p[i-1], p[i], p[(i+1) % len(p)]) > -tol for i in range(len(p)))

    def merge(p, q):
        for i in range(len(p)):
            a, b = p[i], p[(i+1) % len(p)]
            for j in range(len(q)):
                if q[j] == b and q[(j+1) % len(q)] == a:
                    path = [p[(i+1+k) % len(p)] for k in range(len(p))]
                    path += [q[(j+1+k) % len(q)] for k in range(1, len(q)-1)]
                    m = clean(path)
                    return m if convex(m) else None
        return None
    while True:
        best = None
        for i in range(len(pieces)):
            for j in range(i+1, len(pieces)):
                m = merge(pieces[i], pieces[j])
                if m is not None:
                    area = Polygon(m).area
                    if best is None or area > best[0]:
                        best = (area, i, j, m)
        if best is None:
            return pieces
        _, i, j, m = best
        pieces = [p for k, p in enumerate(pieces) if k not in (i, j)]+[m]


ARCS_ENABLED = True


def _seg_area(arc):
    ctr, r, a, b, mid = arc
    chord = np.linalg.norm(b-a)
    th = 2*math.asin(min(1., chord/(2*r)))
    # major arc if the arc midpoint is on the far side of the centre
    m2 = (a+b)/2
    if np.dot(mid-m2, ctr-m2) > 0:
        th = 2*math.pi-th
    return 0.5*r*r*(th-math.sin(th))


def prism_bodies(tris, axis, max_pieces=64, min_thickness=3e-4):
    """Exact piecewise-prism decomposition along `axis` (no extended cuts)."""
    from shapely.geometry import Polygon
    levels = np.unique(np.round(tris[:, :, axis].ravel(), 10))
    if len(levels) > 120:
        levels = _feature_coords(tris, axis)
    if len(levels) > 120:
        return None
    o = [i for i in range(3) if i != axis]
    slabs = []
    for lo, hi in zip(levels[:-1], levels[1:]):
        sec = _section(tris, axis, (lo+hi)/2)
        slabs.append([lo, hi, sec])
    # merge consecutive slabs with identical sections
    merged = []
    for lo, hi, sec in slabs:
        if merged and ((sec is None and merged[-1][2] is None) or
                       (sec is not None and merged[-1][2] is not None and sec.symmetric_difference(merged[-1][2]).area < 1e-14)):
            merged[-1][1] = hi
        else:
            merged.append([lo, hi, sec])
    shapes = []
    global LAST_DROPPED
    LAST_DROPPED = 0
    for lo, hi, sec in merged:
        if sec is None or sec.is_empty:
            continue
        if hi-lo < min_thickness:
            LAST_DROPPED += 1
            continue
        if ARCS_ENABLED:
            from shapely.ops import unary_union
            polys = list(sec.geoms) if hasattr(sec, 'geoms') else [sec]
            rest = []
            for pg in polys:
                prim, covers = holed_wall_primitives(pg, axis, lo, hi, o)
                if not prim:
                    prim, covers = arch_primitives(pg, axis, lo, hi, o)
                if not prim:
                    prim, covers = section_round_primitives(pg, axis, lo, hi, o)
                remainder = pg
                ok = True
                for cv in covers:
                    if not cv.is_valid or cv.area <= 0 or cv.difference(pg.buffer(1e-9)).area > 1e-12*max(1, cv.area):
                        ok = False; break
                    remainder = remainder.difference(cv)
                if not ok:
                    rest.append(pg); continue
                shapes.extend(prim)
                remainder = remainder.buffer(0)
                if not remainder.is_empty and remainder.area > 1e-14:
                    rest.append(remainder)
            sec = unary_union(rest) if rest else None
            if sec is None or sec.is_empty:
                continue
        for poly in _convex_pieces_2d(sec):
            pts2 = np.asarray(poly)
            if Polygon(poly).area < 1e-14:
                continue
            # 2D min width
            w = min((np.abs((pts2-pts2[i]) @ np.array([-(pts2[(i+1) % len(pts2)]-pts2[i])[1], (pts2[(i+1) % len(pts2)]-pts2[i])[0]]))
                     .max()/np.linalg.norm(pts2[(i+1) % len(pts2)]-pts2[i])) for i in range(len(pts2)))
            if w < min_thickness:
                LAST_DROPPED += 1
                continue
            v = []
            for lev in (lo, hi):
                for x, y in poly:
                    q = np.zeros(3); q[axis] = lev; q[o[0]], q[o[1]] = x, y
                    v.append(q)
            v = np.asarray(v)
            bl, bh = v.min(0), v.max(0)
            if len(poly) == 4 and np.allclose(np.sort(np.unique(np.round(pts2, 12), axis=0), axis=0).shape, (4, 2)) and \
                    all(np.isclose(abs(pts2[(i+1) % 4]-pts2[i]).min(), 0, atol=1e-12) for i in range(4)):
                shapes.append({'kind': 'box', 'pose': {'xyz': ((bl+bh)/2).tolist(), 'quat': [1., 0, 0, 0]},
                               'half_extents_m': ((bh-bl)/2).tolist()})
            else:
                shapes.append({'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]},
                               'vertices_m': v.tolist()})
            if len(shapes) > max_pieces:
                return None
    return shapes


def approximate_body(tris, max_hulls=16, min_thickness=3e-4, threshold=0.03):
    """APPROXIMATE tier: CoACD convex hulls (<=max_hulls), sliver-guarded."""
    hulls = body_hulls(tris, threshold=threshold, max_hulls=max_hulls)
    kept = []
    for s in hulls:
        if s['kind'] == 'box':
            t = 2*min(s['half_extents_m'])
        else:
            v = np.asarray(s['vertices_m']); eq = ConvexHull(v).equations
            t = min((v @ e[:3]).max()-(v @ e[:3]).min() for e in eq)
        if t >= min_thickness:
            kept.append(s)
    return kept, len(hulls)-len(kept)


# ------------------------------------------------------------- body pieces
def _clip_convex(V, nn, dd, tol=1e-12):
    """Keep the part of convex polytope V (vertices) with n·p <= d. None if empty."""
    s = V @ nn-dd
    if s.max() <= tol:
        return V
    if s.min() >= -tol:
        return None
    hull = ConvexHull(V)
    edges = {tuple(sorted((simp[i], simp[(i+1) % 3]))) for simp in hull.simplices for i in range(3)}
    cut = [V[i]+s[i]/(s[i]-s[j])*(V[j]-V[i]) for i, j in edges
           if (s[i] < -tol and s[j] > tol) or (s[j] < -tol and s[i] > tol)]
    W = np.vstack([V[s <= tol]]+([np.array(cut)] if cut else []))
    return W if len(W) >= 4 else None


def two_prism_bodies(tris, max_regions=8):
    """Bodies whose sloped faces are each invariant along x or along y (corner,
    double, hip/valley slopes): split the footprint by the vertical planes
    through hip/valley edges; inside each region the body is an exact prism
    along x or y. Each region = prism pieces of that axis's section (taken
    inside the region) clipped by the region's vertical planes. Returns hull
    shapes (already clipped) or None. Exactness is left to the fidelity gate."""
    from shapely.geometry import Polygon
    t = np.asarray(tris, float)
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); a = np.linalg.norm(n, axis=1)
    ok = a > 1e-14; t, n = t[ok], n[ok]/a[ok][:, None]
    horiz = np.hypot(n[:, 0], n[:, 1]) > 1e-6
    xinv = horiz & (np.abs(n[:, 0]) < 1e-6)      # normal has no x: invariant along x
    yinv = horiz & (np.abs(n[:, 1]) < 1e-6)
    other = horiz & ~xinv & ~yinv
    slanted_x = xinv & (np.abs(n[:, 2]) > 1e-6); slanted_y = yinv & (np.abs(n[:, 2]) > 1e-6)
    if not (slanted_x.any() and slanted_y.any()):
        return None
    # vertical-but-oblique faces (e.g. hip edges of walls) are allowed only if
    # they lie on a split plane; collect split planes from hip/valley edges
    key = lambda v: tuple(np.round(v*1e9).astype(np.int64))
    owner = {}
    for i in np.nonzero(slanted_x | slanted_y)[0]:
        for k in range(3):
            e = tuple(sorted((key(t[i][k]), key(t[i][(k+1) % 3]))))
            owner.setdefault(e, []).append(i)
    planes = []
    for e, idx in owner.items():
        if len(idx) < 2 or not (slanted_x[idx].any() and slanted_y[idx].any()):
            continue
        p0, p1 = np.array(e[0])/1e9, np.array(e[1])/1e9
        dvec = p1-p0; dh = np.array([dvec[0], dvec[1], 0.])
        if np.linalg.norm(dh) < 1e-9:
            continue
        nn = np.cross(dh, [0, 0, 1.]); nn /= np.linalg.norm(nn)
        if (nn[0], nn[1]) < (0, 0):
            nn = -nn
        pl = (nn, float(nn @ p0))
        if not any(np.allclose(nn, q[0], atol=1e-7) and abs(pl[1]-q[1]) < 1e-9 for q in planes):
            planes.append(pl)
    if not planes:
        return None
    if os.environ.get('DEBUG_TP'):
        print('split planes', [(q[0].round(3), round(q[1]*1e3, 3)) for q in planes])
    # oblique vertical faces must lie on one of the split planes
    for i in np.nonzero(other)[0]:
        if abs(n[i, 2]) > 1e-6 or not any(abs(abs(n[i] @ q[0])-1) < 1e-7 and abs(abs(t[i][0] @ q[0])-abs(q[1])) < 1e-9 for q in planes):
            return None
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    pad = 1e-6
    box = np.array([[x, y, z] for x in (lo[0]-pad, hi[0]+pad) for y in (lo[1]-pad, hi[1]+pad) for z in (lo[2]-pad, hi[2]+pad)])
    regions = [(box, [])]
    for nn, dd in planes:
        nxt = []
        for V, hs in regions:
            for sgn in (1, -1):
                W = _clip_convex(V, sgn*nn, sgn*dd)
                if W is not None and ConvexHull(W).volume > 1e-15:
                    nxt.append((W, hs+[(sgn*nn, sgn*dd)]))
        regions = nxt
        if len(regions) > max_regions:
            return None
    def inside_region(Q, hs):
        return np.all([Q @ nn <= dd+1e-12 for nn, dd in hs], axis=0) if hs else np.ones(len(Q), bool)

    def cover(Q, pieces):
        cov = np.zeros(len(Q), bool)
        for W in pieces:
            eq = ConvexHull(W).equations
            cov |= np.all(Q @ eq[:, :3].T+eq[:, 3] <= 1e-9, axis=1)
        return cov

    levels_all = {ax_: np.unique(np.round(t[:, :, ax_].ravel(), 10)) for ax_ in (0, 1)}
    shapes = []
    for V, hs in regions:
        best = None
        for axis in (0, 1):
            o = [i for i in range(3) if i != axis]
            lv = levels_all[axis]
            vmin, vmax = V[:, axis].min(), V[:, axis].max()
            lv = np.unique(np.concatenate([[max(vmin, lo[axis])], lv[(lv > vmin) & (lv < vmax)], [min(vmax, hi[axis])]]))
            pieces, ok, slabs = [], True, []
            for l, h in zip(lv[:-1], lv[1:]):
                if h-l < 1e-9:
                    continue
                slab_best = None
                # section at either slab end (just inside): the end deeper in the
                # region sees the region's invariant body for every cross point
                for level in (l+min(2e-6, (h-l)/4), h-min(2e-6, (h-l)/4)):
                    sec = _section(t, axis, level)
                    sp = []
                    if sec is not None and not sec.is_empty:
                        for poly in _convex_pieces_2d(sec):
                            if Polygon(poly).area < 1e-14:
                                continue
                            pts = []
                            for v in np.asarray(poly):
                                for e in (l, h):
                                    q = np.zeros(3); q[axis] = e; q[o[0]], q[o[1]] = v
                                    pts.append(q)
                            W = np.array(pts)
                            for nn, dd in hs:
                                W = _clip_convex(W, nn, dd) if W is not None else None
                            if W is not None and ConvexHull(W).volume > 1e-15:
                                sp.append(W)
                    rng = np.random.default_rng(int(level*1e7) & 0xffff)
                    Q = rng.uniform(np.where(np.arange(3) == axis, l, V.min(0)), np.where(np.arange(3) == axis, h, V.max(0)), (1500, 3))
                    Q = Q[inside_region(Q, hs)]
                    if not len(Q):
                        slab_best = (0., sp, sec); break
                    err = float(np.mean((winding(t, Q) > 0.5) != cover(Q, sp)))
                    if slab_best is None or err < slab_best[0]:
                        slab_best = (err, sp, sec)
                if slab_best[0] > 0.003:
                    ok = False; break
                slabs.append([l, h, slab_best[2]])
            if ok:
                # merge consecutive slabs with identical sections, then extrude+clip
                merged = []
                for l, h, sec in slabs:
                    if merged and ((sec is None and merged[-1][2] is None) or (sec is not None and merged[-1][2] is not None and
                                   sec.symmetric_difference(merged[-1][2]).area < 1e-14)):
                        merged[-1][1] = h
                    else:
                        merged.append([l, h, sec])
                # overlapping maximal extrusions: each convex piece of a slab's
                # section is extended over neighbouring slabs whose section still
                # contains it; redundant candidates are then dropped (union kept)
                from shapely.geometry import Polygon as _P
                cands = []
                for k, (l, h, sec) in enumerate(merged):
                    if sec is None or sec.is_empty:
                        continue
                    for poly in (_convex_pieces_rays(sec) or _convex_pieces_2d(sec)):
                        P = _P(poly)
                        if P.area < 1e-14:
                            continue
                        a_, b_ = k, k
                        while a_ > 0 and merged[a_-1][2] is not None and merged[a_-1][2].buffer(1e-10).contains(P):
                            a_ -= 1
                        while b_ < len(merged)-1 and merged[b_+1][2] is not None and merged[b_+1][2].buffer(1e-10).contains(P):
                            b_ += 1
                        key = (tuple(np.round(np.asarray(poly).ravel(), 9)), a_, b_)
                        if any(c[3] == key for c in cands):
                            continue
                        cands.append((np.asarray(poly), merged[a_][0], merged[b_][1], key, P))
                # drop candidates contained (2D and in range) in another
                keep_c = []
                for i, (poly, l, h, key, P) in enumerate(cands):
                    if os.environ.get('TP_DEDUPE') and any(j != i and cands[j][1] <= l+1e-12 and cands[j][2] >= h-1e-12 and cands[j][4].buffer(1e-10).contains(P)
                           and (cands[j][4].area > P.area or cands[j][2]-cands[j][1] > h-l or j < i) for j in range(len(cands))):
                        continue
                    keep_c.append((poly, l, h))
                for poly, l, h in keep_c:
                        pts = []
                        for v in poly:
                            for e in (l, h):
                                q = np.zeros(3); q[axis] = e; q[o[0]], q[o[1]] = v
                                pts.append(q)
                        W = np.array(pts)
                        for nn, dd in hs:
                            W = _clip_convex(W, nn, dd) if W is not None else None
                        if W is not None and ConvexHull(W).volume > 1e-15:
                            eqw = ConvexHull(W).equations
                            if min((W @ e[:3]).max()-(W @ e[:3]).min() for e in eqw) < 1e-5:
                                continue   # numerical sliver along a split plane
                            pieces.append(W)
                # greedy redundancy removal (sampled): drop pieces covered by the rest
                if len(pieces) > 1 and not os.environ.get('TP_NO_REDUCE'):
                    rng_ = np.random.default_rng(11)
                    order = sorted(range(len(pieces)), key=lambda i: ConvexHull(pieces[i]).volume)
                    alive = set(range(len(pieces)))
                    eqs = [ConvexHull(W).equations for W in pieces]
                    for i in order:
                        W = pieces[i]; hW = ConvexHull(W)
                        # sample inside W by random convex combos of vertices + near-face points
                        lam = rng_.dirichlet(np.ones(len(W))*0.3, 3000); Q = lam @ W
                        cov = np.zeros(len(Q), bool)
                        for j in alive:
                            if j != i:
                                cov |= np.all(Q @ eqs[j][:, :3].T+eqs[j][:, 3] <= 1e-9, axis=1)
                        if cov.all():
                            alive.discard(i)
                    reduced = [pieces[i] for i in sorted(alive)]
                    Qr = np.random.default_rng(5).uniform(V.min(0), V.max(0), (20000, 3))
                    Qr = Qr[inside_region(Qr, hs)]
                    wr_ = winding(t, Qr) > 0.5
                    if np.mean(cover(Qr, reduced) != wr_) <= np.mean(cover(Qr, pieces) != wr_):
                        pieces = reduced
            if ok and (best is None or len(pieces) < len(best)):
                best = pieces
        if os.environ.get('DEBUG_TP'):
            print('region', V.min(0).round(4), V.max(0).round(4), 'pieces', None if best is None else len(best))
        if best is None:
            return None
        for W in best:
            h_ = ConvexHull(W)
            shapes.append({'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]}, 'vertices_m': W[h_.vertices].tolist()})
    return shapes


def bsp_bodies(tris, max_leaves=400, min_vol=1e-13, plane_tol=1e-9):
    """Exact polyhedral decomposition of a closed (possibly non-prismatic)
    triangle body by a solid BSP on its own face planes: every leaf cell is a
    convex polytope entirely inside or outside, classified by winding. The
    inside leaves tile the body exactly (faceted LDraw curves included) and are
    then merged by merge_convex. Returns hull shapes or None if too complex."""
    t = np.asarray(tris, float)
    n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); a = np.linalg.norm(n, axis=1)
    ok = a > 1e-14; t, n = t[ok], n[ok]/a[ok][:, None]
    d = np.einsum('ij,ij->i', n, t[:, 0])
    # canonical planes (normal sign-fixed) with the triangles lying on them
    keys = {}
    pid = np.empty(len(t), int)
    for i, (nn, dd) in enumerate(zip(n, d)):
        s = 1. if (nn[0], nn[1], nn[2]) > (0, 0, 0) else -1.
        k = tuple(np.round(np.append(nn*s, dd*s), 7))
        pid[i] = keys.setdefault(k, len(keys))
    planes = np.array([list(k) for k in keys])           # (P,4): n, d
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    leaves = []

    def split(V, nn, dd):
        """Split convex polytope (vertices V) by plane -> (back, front) vertex sets."""
        s = V @ nn-dd
        if s.max() <= plane_tol:
            return V, None
        if s.min() >= -plane_tol:
            return None, V
        hull = ConvexHull(V)
        edges = set()
        for simp in hull.simplices:
            for i in range(3):
                e = tuple(sorted((simp[i], simp[(i+1) % 3])))
                edges.add(e)
        cut = []
        for i, j in edges:
            if (s[i] < -plane_tol and s[j] > plane_tol) or (s[j] < -plane_tol and s[i] > plane_tol):
                u = s[i]/(s[i]-s[j]); cut.append(V[i]+u*(V[j]-V[i]))
        cut = np.array(cut) if cut else np.zeros((0, 3))
        on = V[np.abs(s) <= plane_tol]
        back = np.vstack([V[s < -plane_tol], on, cut]); front = np.vstack([V[s > plane_tol], on, cut])
        return back, front

    def vol(V):
        try:
            return ConvexHull(V).volume
        except Exception:
            return 0.

    # iterative BSP: (cell vertices, indices of triangles whose plane still cuts it)
    stack = [(box, np.arange(len(t)))]
    while stack:
        V, idx = stack.pop()
        if vol(V) < min_vol:
            continue
        # keep only triangles that actually intersect this cell's plane span
        cand = None
        if len(idx):
            # choose the plane cutting the cell that has the most triangles
            pl, cnt = np.unique(pid[idx], return_counts=True)
            for p_ in pl[np.argsort(-cnt)]:
                nn, dd = planes[p_, :3], planes[p_, 3]
                s = V @ nn-dd
                if s.max() > plane_tol and s.min() < -plane_tol:
                    cand = p_; break
        if cand is None:
            c = V.mean(0)
            if winding(t, c[None])[0] > 0.5:
                leaves.append(V)
                if len(leaves) > max_leaves:
                    return None
            continue
        nn, dd = planes[cand, :3], planes[cand, 3]
        back, front = split(V, nn, dd)
        rest = idx[pid[idx] != cand]
        for W in (back, front):
            if W is None or len(W) < 4:
                continue
            # triangles relevant to W: any vertex strictly on W's side of the plane
            side = (t[rest] @ nn-dd)
            keep = rest[np.any(side > plane_tol, axis=1)] if W is front else rest[np.any(side < -plane_tol, axis=1)]
            stack.append((W, keep))
        if len(stack) > 20*max_leaves:
            return None
    shapes = []
    for V in leaves:
        try:
            h = ConvexHull(V); v = V[h.vertices]
        except Exception:
            continue
        shapes.append({'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]}, 'vertices_m': v.tolist()})
    return shapes


def sliver_pieces(shapes, min_thick=5e-4, min_frac=0.02):
    """Indices of polyhedral pieces thinner than min_thick (smallest width) or
    smaller than min_frac of the total polyhedral volume."""
    polys = [(i, s) for i, s in enumerate(shapes) if s['kind'] in ('box', 'convex_hull')]
    info = []
    for i, s in polys:
        if s['kind'] == 'box':
            th = 2*min(s['half_extents_m']); vol = 8*float(np.prod(s['half_extents_m']))
        else:
            V = np.asarray(s['vertices_m'])
            try:
                h = ConvexHull(V); eq = h.equations; vol = h.volume
                th = min((V @ e[:3]).max()-(V @ e[:3]).min() for e in eq)
            except Exception:
                th, vol = 0., 0.
        info.append((i, th, vol))
    tot = sum(v for _, _, v in info) or 1.
    return [{'index': i, 'thickness_mm': round(th*1e3, 3), 'volume_frac': round(v/tot, 4)}
            for i, th, v in info if th < min_thick or v/tot < min_frac]


def absorb_slivers(shapes, source_tris, tol_mm=0.35, **kw):
    """Try to absorb each sliver into a neighbouring polyhedral piece (convex hull
    of both), accepting only if two-sided fidelity stays within tol_mm."""
    shapes = list(shapes)
    def verts(s):
        if s['kind'] == 'box':
            h = np.asarray(s['half_extents_m']); R = _rot(s['pose']['quat']); c = np.asarray(s['pose']['xyz'])
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h @ R.T+c
        return np.asarray(s['vertices_m'])
    changed = True
    while changed:
        changed = False
        for sv in sliver_pieces(shapes, **kw):
            i = sv['index']; Vi = verts(shapes[i]); best = None
            for j, s in enumerate(shapes):
                if j == i or s['kind'] not in ('box', 'convex_hull'):
                    continue
                Vj = verts(s)
                if np.any(np.maximum(Vi.min(0), Vj.min(0)) > np.minimum(Vi.max(0), Vj.max(0))+1e-7):
                    continue
                V = np.vstack([Vi, Vj]); V = V[ConvexHull(V).vertices]
                cand = [x for k, x in enumerate(shapes) if k not in (i, j)]+[
                    {'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]}, 'vertices_m': V.tolist()}]
                f = fidelity(cand, source_tris)
                dev = max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm'])
                if dev < tol_mm and (best is None or dev < best[0]):
                    best = (dev, cand)
            # also consider dropping the sliver outright (if neighbours already cover it within tolerance)
            cand = [x for k, x in enumerate(shapes) if k != i]
            f = fidelity(cand, source_tris)
            dev = max(f['source_to_shapes_max_mm'], f['shapes_to_source_max_mm'])
            if dev < tol_mm and (best is None or dev < best[0]):
                best = (dev, cand)
            if best:
                shapes = best[1]; changed = True
                break
    return shapes


def merge_within_body(pieces, tris, n_face=400, shrink=2e-5, max_iter=200):
    """Greedy pairwise replacement of two polyhedral pieces by the convex hull
    of both, when that hull lies inside the source body (overlaps allowed, the
    union stays exact). Containment is tested by winding on hull-surface samples
    pulled `shrink` metres toward the hull centroid. Returns new list."""
    from scipy.spatial import ConvexHull as _CH
    t = np.asarray(tris)
    def verts(s):
        if s['kind'] == 'box':
            h = np.asarray(s['half_extents_m']); R = _rot(s['pose']['quat']); c = np.asarray(s['pose']['xyz'])
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h @ R.T+c
        return np.asarray(s['vertices_m'])
    poly = [verts(s) for s in pieces if s['kind'] in ('box', 'convex_hull')]
    other = [s for s in pieces if s['kind'] not in ('box', 'convex_hull')]
    rng = np.random.default_rng(3)

    def inside_body(V):
        h = _CH(V); c = V[h.vertices].mean(0)
        tr = V[h.simplices]
        a = np.linalg.norm(np.cross(tr[:, 1]-tr[:, 0], tr[:, 2]-tr[:, 0]), axis=1); p = a/a.sum()
        idx = rng.choice(len(tr), n_face, p=p); u, v = rng.random(n_face), rng.random(n_face)
        f = u+v > 1; u[f], v[f] = 1-u[f], 1-v[f]
        P = tr[idx, 0]+u[:, None]*(tr[idx, 1]-tr[idx, 0])+v[:, None]*(tr[idx, 2]-tr[idx, 0])
        P = np.vstack([P, V[h.vertices]])
        d = c-P; nd = np.linalg.norm(d, axis=1, keepdims=True); P = P+d/np.maximum(nd, 1e-12)*np.minimum(shrink, nd*0.5)
        return bool(np.all(winding(t, P) > 0.5))

    for _ in range(max_iter):
        best = None
        for i in range(len(poly)):
            for j in range(i+1, len(poly)):
                lo = np.maximum(poly[i].min(0), poly[j].min(0)); hi = np.minimum(poly[i].max(0), poly[j].max(0))
                if np.any(lo > hi+1e-7):
                    continue   # not touching
                V = np.vstack([poly[i], poly[j]])
                try:
                    vol = _CH(V).volume
                except Exception:
                    continue
                if best is not None and vol <= best[0]:
                    continue
                if inside_body(V):
                    best = (vol, i, j, V[_CH(V).vertices])
        if best is None:
            break
        _, i, j, V = best
        poly = [p for k, p in enumerate(poly) if k not in (i, j)]+[V]
        # drop pieces now fully inside another hull
        hv = _CH(V).equations
        poly = [p for p in poly if p is V or not np.all(p @ hv[:, :3].T+hv[:, 3] <= 1e-9)]
    out = [{'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]}, 'vertices_m': p.tolist()} for p in poly]
    return out+other


def merge_convex(shapes, rel=1e-9):
    """Greedily merge pairs of polyhedral pieces whose union is itself convex
    (hull volume == sum of volumes, i.e. no gap, no overlap). Exact union kept."""
    def verts(s):
        if s['kind'] == 'box':
            h = np.asarray(s['half_extents_m']); R = _rot(s['pose']['quat']); c = np.asarray(s['pose']['xyz'])
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h @ R.T+c
        return np.asarray(s['vertices_m'])
    poly = [s for s in shapes if s['kind'] in ('box', 'convex_hull')]
    other = [s for s in shapes if s['kind'] not in ('box', 'convex_hull')]
    items = [(verts(s), ConvexHull(verts(s)).volume) for s in poly]
    changed = True
    while changed:
        changed = False
        n = len(items)
        best = None
        for i in range(n):
            vi, ai = items[i]; lo_i, hi_i = vi.min(0), vi.max(0)
            for j in range(i+1, n):
                vj, aj = items[j]
                lo_j, hi_j = vj.min(0), vj.max(0)
                if np.any(lo_i > hi_j+1e-9) or np.any(lo_j > hi_i+1e-9):
                    continue
                pts = np.vstack([vi, vj])
                try:
                    h = ConvexHull(pts)
                except Exception:
                    continue
                if abs(h.volume-(ai+aj)) <= rel*max(h.volume, 1e-18)+1e-21:
                    cand = (h.volume, i, j, pts[h.vertices])
                    if best is None or cand[0] > best[0]:
                        best = cand
        if best:
            _, i, j, v = best
            items = [it for k, it in enumerate(items) if k not in (i, j)]+[(v, ConvexHull(v).volume)]
            changed = True
    out = []
    for v, vol in items:
        lo, hi = v.min(0), v.max(0)
        if abs(np.prod(hi-lo)-vol) <= 1e-9*vol:
            out.append({'kind': 'box', 'pose': {'xyz': ((lo+hi)/2).tolist(), 'quat': [1., 0, 0, 0]},
                        'half_extents_m': ((hi-lo)/2).tolist()})
        else:
            out.append({'kind': 'convex_hull', 'pose': {'xyz': [0., 0, 0], 'quat': [1., 0, 0, 0]}, 'vertices_m': v.tolist()})
    return out+other


def winding(tris, pts, chunk=None):
    """Generalized winding number of points w.r.t. a triangle soup."""
    chunk = chunk or max(1, int(4e5//max(1, len(tris))))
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


def grid_boxes(tris, solid_tris, max_boxes=64, min_thickness=3e-4):
    best = None
    for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)):
        boxes = _grid_boxes(tris, solid_tris, max_boxes, order)
        if boxes is None:
            continue
        thin = sum(2*min(b['half_extents_m']) < min_thickness for b in boxes)
        key = (thin, len(boxes))
        if best is None or key < best[0]:
            best = (key, boxes)
    if best is None:
        return None
    # pieces thinner than min_thickness are dropped; the caller's fidelity
    # check decides whether the part still passes without them.
    global LAST_DROPPED
    kept = [b for b in best[1] if 2*min(b['half_extents_m']) >= min_thickness]
    LAST_DROPPED = len(best[1])-len(kept)
    return kept


def _feature_coords(tris, axis):
    """Coordinates where the solid can change: vertices on non-coplanar
    (feature) edges. Printed patterns subdivide flat faces into many coplanar
    triangles; their interior vertices are not features and are ignored."""
    from collections import defaultdict
    key = lambda v: tuple(np.round(v*1e9).astype(np.int64))
    n = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
    d = np.einsum('ij,ij->i', n, tris[:, 0])
    plane = [tuple(np.round(np.append(a, b*1e6), 6)) for a, b in zip(n, d)]
    edges = defaultdict(set)
    for i, t in enumerate(tris):
        for j in range(3):
            a, b = key(t[j]), key(t[(j+1) % 3])
            edges[(min(a, b), max(a, b))].add(plane[i])
    coords = set()
    for (a, b), planes in edges.items():
        if len(planes) != 1:
            coords.add(round(a[axis]*1e-9, 10)); coords.add(round(b[axis]*1e-9, 10))
    # include bounding extents always
    coords.add(round(float(tris[:, :, axis].min()), 10)); coords.add(round(float(tris[:, :, axis].max()), 10))
    return np.unique(np.array(sorted(coords)))


def _grid_boxes(tris, solid_tris, max_boxes, order):
    """Exact rectilinear body: cells between the source's own coordinate planes,
    classified by winding number, merged greedily into maximal boxes."""
    coords = [np.unique(np.round(tris[:, :, k].ravel(), 10)) for k in range(3)]
    if any(len(c) > 80 for c in coords):
        coords = [_feature_coords(tris, k) for k in range(3)]
    if any(len(c) > 80 for c in coords):
        return None
    cx, cy, cz = [(c[:-1]+c[1:])/2 for c in coords]
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing='ij')
    centres = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    occ = (winding(solid_tris, centres) > 0.5).reshape(X.shape)
    # greedy growth along the requested axis order, via transposition
    perm = list(order)
    occ_t = np.transpose(occ, perm)
    coords_t = [coords[a] for a in perm]
    boxes = []
    used = np.zeros_like(occ_t)
    occ = occ_t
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
        lo_t = np.array([coords_t[0][i], coords_t[1][j], coords_t[2][k]])
        hi_t = np.array([coords_t[0][i2+1], coords_t[1][j2+1], coords_t[2][k2+1]])
        lo, hi = np.empty(3), np.empty(3)
        lo[perm], hi[perm] = lo_t, hi_t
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
    if not isinstance(shape.get('_eq'), np.ndarray):   # absent, or a JSON-round-tripped list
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
    for c in shape.get('end_clip_planes', []):
        ok &= p @ np.asarray(c['normal']) <= c['offset_m']+eps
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
    pts = np.vstack(pts) @ R.T+c
    for cl in shape.get('end_clip_planes', []):
        n = np.asarray(cl['normal']); keep = pts @ n <= cl['offset_m']
        pts = pts[keep]
        # sample the clip face itself: the plane's intersection with the
        # (otherwise clipped) annulus, by rejection over a square on the plane
        e1 = np.cross(n, [1, 0, 0] if abs(n[0]) < .9 else [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        p0 = c+n*(cl['offset_m']-c @ n)
        L = ro+hl
        m = max(64, int((2*L)**2*density))
        uv = rng.uniform(-L, L, (m, 2))
        cand = p0+np.outer(uv[:, 0], e1)+np.outer(uv[:, 1], e2)
        loc = (cand-c) @ R
        rad = np.hypot(loc[:, 0], loc[:, 1])
        ok = (np.abs(loc[:, 2]) <= hl) & (rad <= ro) & (rad >= ri)
        for other in shape.get('end_clip_planes', []):
            if other is not cl:
                ok &= cand @ np.asarray(other['normal']) <= other['offset_m']+1e-12
        pts = np.vstack([pts, cand[ok]])
    return pts


def fidelity(shapes, source_tris, density=5e7, tol=3.5e-4, detail=0):
    rng = np.random.default_rng(0)
    raw, outer = [], []
    for i, s in enumerate(shapes):
        p = surface(s, density, rng); raw.append(p)
        keep = np.ones(len(p), bool)
        for j, o in enumerate(shapes):
            if j != i:
                keep &= ~inside(o, p, eps=1e-5)   # 10 um: coincident faces / numerical slivers are interior
        outer.append(p[keep])
    a = np.linalg.norm(np.cross(source_tris[:, 1]-source_tris[:, 0], source_tris[:, 2]-source_tris[:, 0]), axis=1)/2
    n = rng.poisson(a*density)+(a > 0)
    idx = np.repeat(np.arange(len(source_tris)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx)); f = u+v > 1; u[f], v[f] = 1-u[f], 1-v[f]
    t = source_tris[idx]
    src = t[:, 0]+u[:, None]*(t[:, 1]-t[:, 0])+v[:, None]*(t[:, 2]-t[:, 0])
    nrm = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    d1 = cKDTree(np.vstack(raw)).query(src)[0]
    # LDraw often draws faces INSIDE material (primitive sheets through a wall).
    # A source face is a real boundary only if the source solid changes across it.
    far = np.nonzero(d1 > tol)[0]
    internal = 0
    if len(far):
        far = far[:20000]
        w_plus = winding(source_tris, src[far]+nrm[far]*2e-5)
        w_minus = winding(source_tris, src[far]-nrm[far]*2e-5)
        fake = (w_plus > 0.5) == (w_minus > 0.5)
        d1[far[fake]] = 0
        internal = int(fake.sum())
    out = np.vstack(outer)
    d2 = cKDTree(src).query(out)[0] if len(out) else np.zeros(1)
    if detail:
        o1 = np.argsort(-d1)[:detail]; o2 = np.argsort(-d2)[:detail]
        return {'source_far': [(src[i]*1e3).round(2).tolist()+[round(d1[i]*1e3, 2)] for i in o1],
                'shapes_far': [(out[i]*1e3).round(2).tolist()+[round(d2[i]*1e3, 2)] for i in o2] if len(out) else []}
    return {'source_to_shapes_max_mm': float(d1.max()*1e3), 'source_to_shapes_p99_mm': float(np.percentile(d1, 99)*1e3),
            'source_to_shapes_p95_mm': float(np.percentile(d1, 95)*1e3),
            'shapes_to_source_p95_mm': float(np.percentile(d2, 95)*1e3),
            'shapes_to_source_max_mm': float(d2.max()*1e3), 'shapes_to_source_p99_mm': float(np.percentile(d2, 99)*1e3),
            'internal_source_face_samples_ignored': internal, 'sampling_spacing_mm': 1e3/math.sqrt(density)}


def _shape_bbox(s):
    p = surface(s, 4e6, np.random.default_rng(3))
    return p.min(0), p.max(0)


def _grid_moments(pred, lo, hi, spacing):
    axes = [np.arange(a+spacing/2, b, spacing) for a, b in zip(lo, hi)]
    if any(len(a) == 0 for a in axes):
        return 0., np.zeros(3), np.zeros((3, 3))
    X, Y = np.meshgrid(axes[0], axes[1], indexing='ij')
    n, f, s2 = 0, np.zeros(3), np.zeros((3, 3))
    for z in axes[2]:
        p = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])
        q = p[pred(p)]
        n += len(q); f += q.sum(0); s2 += q.T @ q
    dv = spacing**3
    return n*dv, f*dv, s2*dv


def _clipped_round_moments(s, nr=24, nth=2880):
    """Moments of a clipped cylinder/annular tube: Gauss-Legendre in r, midpoint
    in theta, and the axial extent per (r, theta) computed exactly from the
    clip planes (each plane is linear in z), integrated in z in closed form."""
    R, c = _rot(s['pose']['quat']), np.asarray(s['pose']['xyz'])
    hl = s['half_length_m']
    ro = s.get('radius_m', s.get('outer_radius_m')); ri = s.get('inner_radius_m', 0.) if s['kind'] != 'cylinder' else 0.
    x, w = np.polynomial.legendre.leggauss(nr)
    r = (ro-ri)/2*x+(ro+ri)/2; wr = w*(ro-ri)/2
    th = (np.arange(nth)+0.5)*2*math.pi/nth; wth = 2*math.pi/nth
    RR, TT = np.meshgrid(r, th, indexing='ij'); W = (wr[:, None]*wth)*RR
    X, Y = RR*np.cos(TT), RR*np.sin(TT)
    zlo = np.full(X.shape, -hl); zhi = np.full(X.shape, hl)
    for cl in s['end_clip_planes']:
        n = R.T @ np.asarray(cl['normal'], float)          # plane in local frame
        d = cl['offset_m']-np.asarray(cl['normal']) @ c
        a = n[2]; b = d-n[0]*X-n[1]*Y                      # a*z <= b
        if abs(a) < 1e-15:
            bad = b < 0
            zhi = np.where(bad, zlo, zhi)
        elif a > 0:
            zhi = np.minimum(zhi, b/a)
        else:
            zlo = np.maximum(zlo, b/a)
    L = np.clip(zhi-zlo, 0, None)
    zm1 = np.where(L > 0, (zhi**2-zlo**2)/2, 0.); zm2 = np.where(L > 0, (zhi**3-zlo**3)/3, 0.)
    v = float(np.sum(W*L))
    # local first and second moments
    f = np.array([np.sum(W*L*X), np.sum(W*L*Y), np.sum(W*zm1)])
    S = np.zeros((3, 3))
    S[0, 0] = np.sum(W*L*X*X); S[1, 1] = np.sum(W*L*Y*Y); S[2, 2] = np.sum(W*zm2)
    S[0, 1] = S[1, 0] = np.sum(W*L*X*Y); S[0, 2] = S[2, 0] = np.sum(W*X*zm1); S[1, 2] = S[2, 1] = np.sum(W*Y*zm1)
    # to world: p = R q + c
    fw = R @ f+v*c
    s2 = R @ S @ R.T+np.outer(R @ f, c)+np.outer(c, R @ f)+v*np.outer(c, c)
    return v, fw, s2


def _safe_vol(V):
    try:
        return ConvexHull(V).volume
    except Exception:
        return 0.


def _poly_union_moments(polys):
    """Exact volume/first/second moments of a union of convex polytopes."""
    done, pieces = [], []
    for P in polys:
        frags = [P]
        for Q in done:
            eq = ConvexHull(Q).equations   # n.x + d <= 0 inside
            nxt = []
            for F in frags:
                rest = F
                for e in eq:
                    if rest is None:
                        break
                    try:
                        outside = _clip_convex(rest, -e[:3], e[3])        # n.x + d >= 0
                    except Exception:
                        outside = None
                    try:
                        rest = _clip_convex(rest, e[:3], -e[3])          # n.x + d <= 0
                    except Exception:
                        rest = None   # degenerate sliver: negligible volume
                    if outside is not None and _safe_vol(outside) > 1e-18:
                        nxt.append(outside)
                # 'rest' is inside Q: dropped
            frags = nxt
            if not frags:
                break
        pieces += frags
        done.append(P)
    v, f, s2 = 0., np.zeros(3), np.zeros((3, 3))
    for V in pieces:
        try:
            hull = ConvexHull(V)
        except Exception:
            continue
        o = V[hull.vertices].mean(0)
        for face in hull.simplices:
            t = np.vstack((o, V[face])); dv = abs(np.linalg.det((t[1:]-t[0]).T))/6; tot = t.sum(0)
            v += dv; f += dv*tot/4; s2 += dv*(t.T @ t+np.outer(tot, tot))/20
    return v, f, s2


def shape_moments(s):
    """Volume, first and second moments (world frame) of one shape."""
    R, c = _rot(s['pose']['quat']), np.asarray(s['pose']['xyz'])
    k = s['kind']
    if k == 'box':
        h = np.asarray(s['half_extents_m']); v = 8*np.prod(h)
        cov = R @ np.diag(h*h/3) @ R.T
        return v, v*c, v*(cov+np.outer(c, c))
    if k == 'convex_hull':
        pts = np.asarray(s['vertices_m']) @ R.T+c
        hull = ConvexHull(pts); o = pts.mean(0)
        v, f, s2 = 0., np.zeros(3), np.zeros((3, 3))
        for face in hull.simplices:
            t = np.vstack((o, pts[face])); dv = abs(np.linalg.det((t[1:]-t[0]).T))/6; tot = t.sum(0)
            v += dv; f += dv*tot/4; s2 += dv*(t.T @ t+np.outer(tot, tot))/20
        return v, f, s2
    if s.get('end_clip_planes'):
        return _clipped_round_moments(s)
    hl = s['half_length_m']
    radii = [(s['radius_m'], 1)] if k == 'cylinder' else [(s['outer_radius_m'], 1), (s['inner_radius_m'], -1)]
    v, f, s2 = 0., np.zeros(3), np.zeros((3, 3))
    for r, sg in radii:
        dv = sg*math.pi*r*r*2*hl
        cov = R @ np.diag([r*r/4, r*r/4, hl*hl/3]) @ R.T
        v += dv; f += dv*c; s2 += dv*(cov+np.outer(c, c))
    return v, f, s2


def inertial(shapes, spacing=None, density=1050.):
    """Union mass properties. Polyhedral pieces (boxes, hulls): exact union via a
    disjoint convex decomposition. Round pieces: exact per-shape moments; their
    overlaps with anything are grid-measured, each point owned by the lowest
    index shape containing it (exact inclusion-exclusion up to grid error)."""
    def pverts(s):
        if s['kind'] == 'box':
            h = np.asarray(s['half_extents_m']); R = _rot(s['pose']['quat']); c = np.asarray(s['pose']['xyz'])
            return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])*h @ R.T+c
        return np.asarray(s['vertices_m'])
    shapes = [s for s in shapes if s['kind'] in ('box', 'convex_hull')]+[s for s in shapes if s['kind'] not in ('box', 'convex_hull')]
    npoly = sum(s['kind'] in ('box', 'convex_hull') for s in shapes)
    vol, first, second = _poly_union_moments([pverts(s) for s in shapes[:npoly]]) if npoly else (0., np.zeros(3), np.zeros((3, 3)))
    boxes = []
    for k, s in enumerate(shapes):
        if k >= npoly:
            v, f, s2 = shape_moments(s)
            vol += v; first += f; second += s2
        boxes.append(_shape_bbox(s))
    for i in range(len(shapes)):
        for j in range(max(i+1, npoly), len(shapes)):
            lo = np.maximum(boxes[i][0], boxes[j][0]); hi = np.minimum(boxes[i][1], boxes[j][1])
            if np.any(hi-lo <= 1e-9):
                continue
            sp = max(2e-5, float(np.min(hi-lo))/40)
            if np.prod((hi-lo)/sp) > 4e6:
                sp = float(np.prod(hi-lo)/4e6)**(1/3)
            a, b = shapes[i], shapes[j]
            # count a point only for the lowest-index shape containing it: the
            # pairs then remove exactly (k-1) copies of a k-fold overlap
            earlier = [shapes[l] for l in range(i) if not np.any(np.minimum(boxes[l][1], hi)-np.maximum(boxes[l][0], lo) <= 0)]

            def pred(p, a=a, b=b, earlier=earlier):
                m = inside(a, p, eps=0) & inside(b, p, eps=0)
                for e in earlier:
                    if m.any():
                        m &= ~inside(e, p, eps=0)
                return m
            v, f, s2 = _grid_moments(pred, lo, hi, sp)
            vol -= v; first -= f; second -= s2
    if vol <= 0:
        raise ValueError('non-positive union volume')
    com = first/vol
    cov = second/vol-np.outer(com, com)
    mass = density*vol
    return {'mass_kg': mass, 'center_of_mass_m': com.tolist(), 'tensor_kg_m2': (mass*(np.trace(cov)*np.eye(3)-cov)).tolist(),
            'volume_m3': vol, 'method': 'analytic per-shape moments minus grid-measured pairwise overlaps'}


def inertial_grid(shapes, spacing=1e-4, density=1050.):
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
