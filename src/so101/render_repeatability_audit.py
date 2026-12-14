"""Independent CPU geometry/metric helpers for prospective RGB qualification.

No production acceptance gate. Never steps dynamics or loads stored RGB. Exact
local model inputs feed an80-digit FK reference; triangle intersections use
explicit float64 elementwise arithmetic (no NumPy/BLAS matmul/dot/einsum).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from so101.camera_geometry_audit import GeometryAudit

EXPERIMENTAL_CEILINGS = dict(max_abs_uint8=1, changed_channel_fraction=1e-4, normalized_mse=1e-9)


def image_metrics(reference, candidate, roi=None):
    if reference.shape != candidate.shape or reference.dtype != np.uint8 or candidate.dtype != np.uint8:
        raise ValueError("Equal-shape uint8 RGB inputs required")
    if reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("RGB image required")
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= reference.shape[1] and 0 <= y0 < y1 <= reference.shape[0]):
            raise ValueError("Nonempty predeclared target ROI required")
        reference, candidate = reference[y0:y1, x0:x1], candidate[y0:y1, x0:x1]
    delta = candidate.astype(np.int16) - reference.astype(np.int16)
    changed = int(np.count_nonzero(delta))
    count = int(delta.size)
    metrics = dict(channels=count, changed_channels=changed, changed_channel_fraction=changed/count,
                   max_abs_uint8=int(np.abs(delta).max()), normalized_mse=float(np.mean((delta.astype(np.float64)/255.)**2)),
                   exact_bytes=reference.tobytes() == candidate.tobytes())
    metrics["within_experimental_ceiling"] = all(metrics[key] <= bound for key, bound in EXPERIMENTAL_CEILINGS.items())
    return metrics


def apply_points(position, rotation, local):
    local = np.asarray(local, dtype=np.float64)
    return np.stack([float(position[i]) + sum(local[:, j]*float(rotation[i][j]) for j in range(3)) for i in range(3)], axis=1)


def local_vertices(model, geom):
    kind = int(model.geom_type[geom])
    if kind == 6:  # Box has eight exact local corners.
        return np.array([np.asarray(signs)*model.geom_size[geom] for signs in itertools.product((-1, 1), repeat=3)], dtype=np.float64)
    if kind == 7:
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        return np.asarray(model.mesh_vert[start:start+count], dtype=np.float64)
    raise ValueError("Target projection requires actual box/mesh vertices; no proxy")


def target_roi(model, independent, target_body, camera_id, reference):
    points = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) != target_body or int(model.geom_group[geom]) > 2:
            continue
        for vertex in local_vertices(model, geom):
            world = reference.point(independent["geoms"][geom], reference.numbers(vertex))
            points.append(reference.project(independent["cameras"][camera_id], world, fovy_deg=model.cam_fovy[camera_id]))
    if not points:
        raise ValueError("No actual target geometry")
    minimum = [min(float(p[i]) for p in points) for i in (0, 1)]
    maximum = [max(float(p[i]) for p in points) for i in (0, 1)]
    # Two-pixel guard is frozen before rendering, not fit to an observed mask.
    roi = [max(0, math.floor(minimum[0])-2), max(0, math.floor(minimum[1])-2),
           min(320, math.ceil(maximum[0])+2), min(240, math.ceil(maximum[1])+2)]
    if not roi[0] < roi[2] or not roi[1] < roi[3]:
        raise ValueError("Target outside image; this proposed ROI qualification is unresolved")
    return dict(xyxy=roi, unoccluded_vertex_bbox=minimum+maximum, projected_vertices=len(points), guard_pixels=2)


def primary_pixels(roi):
    grid = [(x+.371, y+.619) for y in (30, 120, 210) for x in (40, 160, 280)]
    x0, y0, x1, y1 = roi
    target = [(x0+(x1-x0)*x, y0+(y1-y0)*y) for y in (.213, .517, .823) for x in (.271, .613, .829)]
    return grid + target


def pinhole_ray(reference, camera, pixel, fovy):
    focal = reference.mp.mpf(240)/(2*reference.mp.tan(reference.mp.mpf(float(fovy))*reference.mp.pi/360))
    local = reference.unit(((reference.mp.mpf(pixel[0])-160)/focal, -(reference.mp.mpf(pixel[1])-120)/focal, reference.mp.mpf(-1)))
    return np.array([float(v) for v in camera.position]), np.array([float(v) for v in reference.rotate(camera.quaternion, local)])


class ReferenceScene:
    def __init__(self, model, independent, profile, reference):
        triangles, ids = [], []
        self.primitives = []
        self.body_ids = {g: int(model.geom_bodyid[g]) for g in range(model.ngeom)}
        self.body_ids[-2] = -2  # Area light rectangle is also real scene geometry.
        for geom in range(model.ngeom):
            if int(model.geom_group[geom]) > 2 or model.geom_rgba[geom, 3] <= 0:
                continue
            pose = independent["geoms"][geom]
            position = np.array([float(v) for v in pose.position])
            rotation = np.array(reference.matrix(pose), dtype=np.float64)
            kind = int(model.geom_type[geom])
            if kind == 7:
                mesh = int(model.geom_dataid[geom])
                start, count = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
                world = apply_points(position, rotation, local_vertices(model, geom))
                values = world[model.mesh_face[start:start+count]]
                triangles.append(values)
                ids.append(np.full(len(values), geom, dtype=np.int32))
            elif kind in (0, 2, 5, 6):  # Same analytic primitive operators, no tessellation approximation.
                self.primitives.append((geom, kind, position, rotation, np.array(model.geom_size[geom])))
            else:
                raise ValueError(f"Unsupported visible geometry{geom}/type{kind}; do not silently omit")
        self.triangles = np.concatenate(triangles) if triangles else np.empty((0, 3, 3))
        self.ids = np.concatenate(ids) if ids else np.empty(0, dtype=np.int32)
        origin = np.asarray(profile["key_origin"], dtype=np.float64)
        forward = np.array([.22, 0, -.003])-origin
        forward /= math.sqrt(float(np.sum(forward*forward)))
        right = np.cross([0, 1, 0], forward)
        right /= math.sqrt(float(np.sum(right*right)))
        up = np.cross(forward, right)
        self.primitives.append((-2, 0, origin, np.stack((right, up, forward), axis=1),
                                np.array([profile["key_half_size"]]*2+[0.])))

    def intersect(self, origin, direction, near, far):
        best, label, bary_margin = float(far), -1, None
        if len(self.triangles):
            v0 = self.triangles[:, 0]
            e1, e2 = self.triangles[:, 1]-v0, self.triangles[:, 2]-v0
            h = np.cross(direction, e2)
            determinant = np.sum(e1*h, axis=1)
            valid = np.flatnonzero(determinant != 0)
            if len(valid):
                inverse = 1./determinant[valid]
                s = origin-v0[valid]
                u = inverse*np.sum(s*h[valid], axis=1)
                q = np.cross(s, e1[valid])
                v = inverse*np.sum(direction*q, axis=1)
                t = inverse*np.sum(e2[valid]*q, axis=1)
                admitted = (u >= 0) & (v >= 0) & (u+v <= 1) & (t >= near) & (t <= best)
                choices = np.flatnonzero(admitted)
                if len(choices):
                    local = choices[int(np.argmin(t[choices]))]
                    best, label = float(t[local]), int(self.ids[valid[local]])
                    bary_margin = float(min(u[local], v[local], 1-u[local]-v[local]))
        for geom, kind, position, rotation, size in self.primitives:
            difference = origin-position
            o = np.array([sum(difference[j]*rotation[j, i] for j in range(3)) for i in range(3)])
            d = np.array([sum(direction[j]*rotation[j, i] for j in range(3)) for i in range(3)])
            values = []
            if kind == 0:
                if d[2] != 0:
                    t = -o[2]/d[2]
                    p = o+t*d
                    extent = size[:2] if geom == -2 else [2., 2.]
                    if abs(p[0]) <= extent[0] and abs(p[1]) <= extent[1]:
                        values.append(t)
            elif kind == 6:
                lower, upper = -float("inf"), float("inf")
                for i in range(3):
                    if d[i] == 0:
                        if abs(o[i]) > size[i]:
                            lower, upper = float("inf"), -float("inf")
                            break
                    else:
                        a, b = (-size[i]-o[i])/d[i], (size[i]-o[i])/d[i]
                        lower, upper = max(lower, min(a, b)), min(upper, max(a, b))
                if lower <= upper:
                    values.extend((lower, upper))
            else:
                a = sum(d[i]*d[i] for i in range(3 if kind == 2 else 2))
                b = 2*sum(o[i]*d[i] for i in range(3 if kind == 2 else 2))
                c = sum(o[i]*o[i] for i in range(3 if kind == 2 else 2))-size[0]**2
                discriminant = b*b-4*a*c
                if a and discriminant >= 0:
                    for t in ((-b-math.sqrt(discriminant))/(2*a), (-b+math.sqrt(discriminant))/(2*a)):
                        if kind == 2 or abs(o[2]+t*d[2]) <= size[1]:
                            values.append(t)
                if kind == 5 and d[2] != 0:
                    for side in (-1, 1):
                        t = (side*size[1]-o[2])/d[2]
                        p = o+t*d
                        if p[0]*p[0]+p[1]*p[1] <= size[0]**2:
                            values.append(t)
            for t in values:
                if near <= t < best:
                    best, label, bary_margin = float(t), geom, None
        return dict(geom_id=label, body_id=self.body_ids[label] if label != -1 else -1,
                    distance_m=best if label != -1 else None,
                    world_hit=(origin+best*direction).tolist() if label != -1 else None,
                    triangle_barycentric_margin=bary_margin)
