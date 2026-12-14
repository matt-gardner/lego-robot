"""Independent80-digit frustum-clipped target ROI for DIAGNOSTICS only.

Never fills an unresolved production sensor bbox or claims visibility. Exact
source triangles/box faces are clipped in camera space before projection; no
replacement/proxy geometry or foreign FK operands. No NumPy BLAS is used.
"""
from __future__ import annotations

import itertools
import math


BOX_FACES = ((0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
             (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3))


def _clip(polygon, depth_plane, keep_greater):
    if not polygon:
        return []
    output = []
    previous = polygon[-1]
    previous_depth = -previous[2]
    previous_inside = previous_depth >= depth_plane if keep_greater else previous_depth <= depth_plane
    for current in polygon:
        current_depth = -current[2]
        current_inside = current_depth >= depth_plane if keep_greater else current_depth <= depth_plane
        if current_inside != previous_inside:
            # Opposite plane classifications guarantee a nonzero denominator.
            fraction = (depth_plane-previous_depth)/(current_depth-previous_depth)
            output.append(tuple(a+fraction*(b-a) for a, b in zip(previous, current)))
        if current_inside:
            output.append(current)
        previous, previous_depth, previous_inside = current, current_depth, current_inside
    return output


def clipped_target_roi(model, independent, target_body, camera_id, reference, near, far, guard=2):
    if not 0 < near < far or guard < 0:
        raise ValueError("Explicit valid diagnostic clipping/guard required")
    camera = independent["cameras"][camera_id]
    q = camera.quaternion
    conjugate = (q[0], -q[1], -q[2], -q[3])
    focal = reference.mp.mpf(240)/(2*reference.mp.tan(reference.mp.mpf(float(model.cam_fovy[camera_id]))*reference.mp.pi/360))
    projected, triangles, clipped_polygons = [], 0, 0
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) != target_body or int(model.geom_group[geom]) > 2:
            continue
        kind = int(model.geom_type[geom])
        if kind == 6:
            size = model.geom_size[geom].tolist()
            local = [tuple(reference.mp.mpf(size[i])*signs[i] for i in range(3)) for signs in itertools.product((-1, 1), repeat=3)]
            faces = BOX_FACES
        elif kind == 7:
            mesh = int(model.geom_dataid[geom])
            start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            local = [reference.numbers(v) for v in model.mesh_vert[start:start+count]]
            start, count = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            faces = model.mesh_face[start:start+count].tolist()
        else:
            raise ValueError("Unsupported target primitive: no ROI proxy is permitted")
        camera_points = []
        for vertex in local:
            world = reference.point(independent["geoms"][geom], vertex)
            difference = tuple(a-b for a, b in zip(world, camera.position))
            camera_points.append(reference.rotate(conjugate, difference))
        for face in faces:
            triangles += 1
            polygon = [camera_points[i] for i in face]
            polygon = _clip(polygon, reference.mp.mpf(float(near)), True)
            polygon = _clip(polygon, reference.mp.mpf(float(far)), False)
            if polygon:
                clipped_polygons += 1
            for x, y, z in polygon:
                projected.append((160+focal*x/(-z), 120-focal*y/(-z)))
    if not projected:
        return dict(xyxy=None, status="target_geometry_outside_depth_frustum_unqualified_ROI", triangles=triangles,
                    surviving_polygons=0, guard_pixels=guard, visibility="not_established")
    low = [float(min(v[i] for v in projected)) for i in (0, 1)]
    high = [float(max(v[i] for v in projected)) for i in (0, 1)]
    roi = [max(0, math.floor(low[0])-guard), max(0, math.floor(low[1])-guard),
           min(320, math.ceil(high[0])+guard), min(240, math.ceil(high[1])+guard)]
    if roi[0] >= roi[2] or roi[1] >= roi[3]:
        roi = None
    return dict(xyxy=roi, status="independent_frustum_clipped_UNOCCLUDED_diagnostic_bound" if roi else "target_geometry_outside_image_unqualified_ROI",
                unclipped_image_bbox=low+high, triangles=triangles, surviving_polygons=clipped_polygons,
                guard_pixels=guard, visibility="not_established; no occluder segmentation here")
