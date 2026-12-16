"""Convert legophys catalog shapes to Rapier oracle colliders with bounded geometric deviation.

Rules (never add material outside the exact legophys surface):
- box, convex_hull, unclipped cylinder: exact (Rapier cylinder is an implicit exact primitive).
- clipped cylinder: convex hull of points ON the exact surface (polygon vertices on the circle,
  so chords lie inside) restricted to the clip half-spaces n.x <= offset (body frame), including the
  exact clip/cylinder intersection curve -> inscribed.
- annular tube: N convex sectors; outer vertices on the outer circle (inscribed chords), inner
  vertices at ri/cos(pi/N) so the inner chord is tangent to the hole and never fills it.
N is chosen so the max deviation (outer sag ro(1-cos(pi/N)), inner ri(1/cos(pi/N)-1)) <= TOL.
Returns (oracle_shapes, max_deviation_m).
"""
from __future__ import annotations

import math
import os

import numpy as np

TOL = float(os.environ.get("FASTTESTS_GEOM_TOL", "5e-6"))  # /4 -> ~2x segments, /16 -> ~4x


def _quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def segments_for(r_out, r_in=0.0, tol=TOL):
    n = 8
    while max(r_out * (1 - math.cos(math.pi / n)), r_in * (1 / math.cos(math.pi / n) - 1)) > tol and n < 1024:
        n += 4
    return n, max(r_out * (1 - math.cos(math.pi / n)), r_in * (1 / math.cos(math.pi / n) - 1))


def _clip(points, clips):
    if not clips:
        return points
    keep = np.ones(len(points), bool)
    for c in clips:
        keep &= points @ np.asarray(c["normal"]) <= c["offset_m"] + 1e-12
    return points[keep]


def _clip_curve(r_fn_angles, zlim, clips, R, t):
    """Points where clip planes cut the side wall (body frame), for every sample angle."""
    out = []
    for c in clips:
        nb = np.asarray(c["normal"], float)
        for (x, y) in r_fn_angles:
            # body point p = t + R @ [x, y, z]; solve nb.p = offset for z
            a = nb @ R[:, 2]
            if abs(a) < 1e-12:
                continue
            z = (c["offset_m"] - nb @ (t + R @ np.array([x, y, 0.0]))) / a
            if -zlim - 1e-12 <= z <= zlim + 1e-12:
                out.append(t + R @ np.array([x, y, z]))
    return np.array(out).reshape(-1, 3)


def _ring_points(radius, n, zs, R, t, offset_angle=0.0):
    ang = offset_angle + np.arange(n) * 2 * math.pi / n
    xy = np.stack([radius * np.cos(ang), radius * np.sin(ang)], 1)
    pts = [t + (R @ np.array([x, y, z])) for z in zs for (x, y) in xy]
    return np.array(pts), [tuple(p) for p in xy]


def convert(shapes):
    out, worst = [], 0.0
    for s in shapes:
        k = s["kind"]
        clips = s.get("end_clip_planes") or []
        if k in ("box", "convex_hull", "sphere", "capsule") or (k == "cylinder" and not clips):
            out.append(s)
            continue
        R = _quat_rot(s["pose"]["quat"])
        t = np.asarray(s["pose"]["xyz"], float)
        h = s["half_length_m"]
        zs = np.linspace(-h, h, 9)
        if k == "cylinder":
            n, dev = segments_for(s["radius_m"])
            pts, xy = _ring_points(s["radius_m"], n, zs, R, t)
            pts = np.vstack([_clip(pts, clips), _clip(_clip_curve(xy, h, clips, R, t), clips)])
            out.append({"kind": "convex_hull", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                        "vertices_m": pts.tolist()})
            worst = max(worst, dev)
        elif k == "annular_tube" and not clips and os.environ.get("FASTTESTS_ANNULUS", "segments") == "trimesh":
            # closed oriented surface mesh: no internal faces (outer verts on circle = inscribed;
            # inner verts at ri/cos(pi/n) = hole never filled). Volume-free: deep penetration can tunnel.
            ro, ri = s["outer_radius_m"], s["inner_radius_m"]
            n, dev = segments_for(ro, ri)
            worst = max(worst, dev)
            rin = ri / math.cos(math.pi / n)
            V, F = [], []
            for rr in (ro, rin):
                for z in (-h, h):
                    for j in range(n):
                        a = j * 2 * math.pi / n
                        V.append((t + R @ np.array([rr * math.cos(a), rr * math.sin(a), z])).tolist())
            O0, O1, I0, I1 = 0, n, 2 * n, 3 * n
            for j in range(n):
                j2 = (j + 1) % n
                F += [[O0 + j, O0 + j2, O1 + j2], [O0 + j, O1 + j2, O1 + j]]      # outer wall, outward
                F += [[I0 + j, I1 + j2, I0 + j2], [I0 + j, I1 + j, I1 + j2]]      # inner wall, into hole
                F += [[O1 + j, O1 + j2, I1 + j2], [O1 + j, I1 + j2, I1 + j]]      # top cap
                F += [[O0 + j, I0 + j2, O0 + j2], [O0 + j, I0 + j, I0 + j2]]      # bottom cap
            out.append({"kind": "trimesh", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                        "vertices_m": V, "indices": F})
        elif k == "annular_tube":
            ro, ri = s["outer_radius_m"], s["inner_radius_m"]
            n, dev = segments_for(ro, ri)
            worst = max(worst, dev)
            rin = ri / math.cos(math.pi / n)
            for j in range(n):
                a0, a1 = j * 2 * math.pi / n, (j + 1) * 2 * math.pi / n
                xy = [(ro * math.cos(a), ro * math.sin(a)) for a in (a0, a1)] + \
                     [(rin * math.cos(a), rin * math.sin(a)) for a in (a0, a1)]
                pts = np.array([t + R @ np.array([x, y, z]) for z in (-h, h) for (x, y) in xy])
                pts = np.vstack([_clip(pts, clips), _clip(_clip_curve(xy, h, clips, R, t), clips)])
                if len(pts) >= 4 and np.linalg.matrix_rank(pts - pts.mean(0), tol=1e-9) == 3:
                    out.append({"kind": "convex_hull", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                                "vertices_m": pts.tolist()})
        else:
            raise ValueError(k)
    return out, worst
