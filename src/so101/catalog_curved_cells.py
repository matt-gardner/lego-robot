"""Curved catalog cells for NATIVE-CONTACT scenes (appearance/FK geometry only).

The native Rust engine owns contact for typed catalog parts, so every geom this
module emits is contype=conaffinity=0. The pinned 0.4 path stays in
rust_demonstrations.py, which this module reuses but never modifies.

  box / convex_hull          -> exactly as rust_demonstrations (only contact roles differ)
  cylinder (no clips)        -> exact MuJoCo cylinder geom
  annular_tube (no clips)    -> closed CURVED_SEGMENTS-segment mesh (appearance only)
  cylinder / annular_tube with end_clip_planes
                             -> union of convex wedge pieces, each clipped by the planes
                                (appearance only)

Clip-plane convention (confirmed for shipped legophys 0.6.2): each plane is
{normal, offset_m} in the PART (body) frame, metres; material is kept where
normal . x <= offset_m. Normals must be unit vectors (|n|^2-1 <= 1e-8, the
loader's tolerance); at most two planes; the bore stays empty. Planes are mapped
to the shape-local frame as n_local = R^T n, d_local = d - n . t. Mesh vertices are
emitted in the shape-local frame; MuJoCo applies the shape pose.
Max chordal error: radius*(1-cos(pi/CURVED_SEGMENTS)), about 3.9 um at 3.2 mm.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from so101.rust_demonstrations import catalog_cell_vertices

CURVED_SEGMENTS = 64
CURVED_KINDS = ("cylinder", "annular_tube")


def _numbers(values):
    return " ".join(format(float(value), ".17g") for value in values)


def _rotation(quat):
    w, x, y, z = np.asarray(quat, dtype=float)/np.linalg.norm(quat)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def curved_dimensions(shape: dict):
    """Validated (outer radius, inner radius or 0, half length) of a +Z curved cell."""
    if shape["kind"] == "cylinder":
        outer, inner, half = float(shape["radius_m"]), 0.0, float(shape["half_length_m"])
        if shape.get("axis", "+Z") != "+Z":
            raise ValueError("unsupported cylinder axis")
    elif shape["kind"] == "annular_tube":
        if shape.get("axis") != "+Z":
            raise ValueError("unsupported annular_tube axis")
        outer, inner, half = (float(shape[k]) for k in ("outer_radius_m", "inner_radius_m", "half_length_m"))
        if not 0 < inner < outer:
            raise ValueError("invalid annular_tube radii")
    else:
        raise ValueError(f"not a curved catalog cell: {shape['kind']}")
    if not all(math.isfinite(v) for v in (outer, inner, half)) or outer <= 0 or half <= 0:
        raise ValueError("invalid curved catalog cell dimensions")
    return outer, inner, half


def local_clip_planes(shape: dict):
    """Part-frame clip planes rewritten in the shape-local frame as (n, d): keep n.y <= d."""
    planes = []
    rotation = _rotation(shape["pose"]["quat"])
    translation = np.asarray(shape["pose"]["xyz"], dtype=float)
    clips = shape.get("end_clip_planes") or []
    if len(clips) > 2:
        raise ValueError("at most two clip planes (legophys 0.6.2 contract)")
    for plane in clips:
        normal = np.asarray(plane["normal"], dtype=float)
        offset = float(plane["offset_m"])
        if normal.shape != (3,) or not np.isfinite(normal).all() or not math.isfinite(offset):
            raise ValueError("invalid clip plane")
        # Same acceptance as the 0.6.2 loader: unit normals only, never renormalised.
        if abs(float(normal @ normal)-1.0) > 1e-8:
            raise ValueError("clip plane normal must be a unit vector")
        planes.append((rotation.T @ normal, offset-normal @ translation))
    return planes


def support_vertices(shape: dict):
    """Conservative local support vertices for any supported cell (bounds, not geometry).

    box/convex_hull: exactly rust_demonstrations.catalog_cell_vertices. Curved cells:
    circumscribed CURVED_SEGMENTS-gon prism at the outer radius, so derived bounds
    always contain the true (possibly clipped) solid.
    """
    if shape["kind"] not in CURVED_KINDS:
        return catalog_cell_vertices(shape)
    outer, _, half = curved_dimensions(shape)
    angles = np.linspace(0, 2*np.pi, CURVED_SEGMENTS, endpoint=False)
    ring = outer/np.cos(np.pi/CURVED_SEGMENTS)*np.stack([np.cos(angles), np.sin(angles)], 1)
    return np.concatenate([np.c_[ring, np.full(len(ring), z)] for z in (-half, half)])


def unclipped_tube_mesh(shape: dict):
    """Closed, outward-oriented tube mesh (vertices, faces) in the shape-local frame."""
    outer, inner, half = curved_dimensions(shape)
    n = CURVED_SEGMENTS
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    vertices = np.concatenate([np.stack([r*np.cos(angles), r*np.sin(angles), np.full(n, z)], 1)
                               for r, z in ((outer, -half), (outer, half), (inner, -half), (inner, half))])
    o0, o1, i0, i1 = 0, n, 2*n, 3*n
    faces = []
    for i in range(n):
        j = (i+1) % n
        faces += [(o0+i, o0+j, o1+j), (o0+i, o1+j, o1+i),   # outer wall
                  (i0+i, i1+j, i0+j), (i0+i, i1+i, i1+j),   # bore wall
                  (o1+i, o1+j, i1+j), (o1+i, i1+j, i1+i),   # top annulus
                  (o0+i, i0+j, o0+j), (o0+i, i0+i, i0+j)]   # bottom annulus
    return vertices, np.asarray(faces, dtype=int)


def _convex_piece(points, planes):
    """Convex hull of points intersected with half-spaces n.y <= d; None if empty."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    hull = ConvexHull(points)
    halfspaces = [equation for equation in hull.equations]          # a.y + b <= 0
    halfspaces += [np.append(normal, -offset) for normal, offset in planes]
    halfspaces = np.asarray(halfspaces)
    norms = np.linalg.norm(halfspaces[:, :3], axis=1)
    # Chebyshev centre: a strictly interior point, or report an empty/degenerate piece.
    result = linprog([0, 0, 0, -1], A_ub=np.column_stack([halfspaces[:, :3], norms]),
                     b_ub=-halfspaces[:, 3], bounds=[(None, None)]*3+[(0, None)])
    if not result.success or result.x[3] <= 1e-10:
        return None
    vertices = HalfspaceIntersection(halfspaces, result.x[:3]).intersections
    piece = ConvexHull(vertices)
    faces = []
    centre = vertices.mean(0)
    for simplex in piece.simplices:
        a, b, c = vertices[simplex]
        if np.cross(b-a, c-a) @ (a-centre) < 0:
            simplex = simplex[[0, 2, 1]]
        faces.append(simplex)
    return vertices, np.asarray(faces, dtype=int)


def clipped_curved_mesh(shape: dict):
    """Union of convex clipped wedges (vertices, faces) in the shape-local frame.

    Each of CURVED_SEGMENTS angular wedges (annulus sector or pie sector) is a convex
    prism intersected with every clip half-space; pieces are concatenated into one
    appearance mesh whose shared internal faces are never visible from outside.
    """
    outer, inner, half = curved_dimensions(shape)
    planes = local_clip_planes(shape)
    angles = np.linspace(0, 2*np.pi, CURVED_SEGMENTS+1)
    all_vertices, all_faces, offset = [], [], 0
    for a0, a1 in zip(angles[:-1], angles[1:]):
        ring = [(outer*math.cos(a0), outer*math.sin(a0)), (outer*math.cos(a1), outer*math.sin(a1))]
        ring += [(inner*math.cos(a1), inner*math.sin(a1)), (inner*math.cos(a0), inner*math.sin(a0))] if inner else [(0., 0.)]
        points = np.array([(x, y, z) for z in (-half, half) for x, y in ring])
        piece = _convex_piece(points, planes)
        if piece is None:
            continue
        vertices, faces = piece
        all_vertices.append(vertices); all_faces.append(faces+offset); offset += len(vertices)
    if not all_vertices:
        raise ValueError("clip planes remove the whole curved cell")
    return np.concatenate(all_vertices), np.concatenate(all_faces)


def mesh_volume(vertices, faces):
    v = np.asarray(vertices)[np.asarray(faces)]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()/6)


def _hull_mesh(points):
    """Outward-oriented triangle faces of the convex hull of points."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points); centre = points.mean(0); faces = []
    for simplex in hull.simplices:
        a, b, c = points[simplex]
        faces.append(simplex if np.cross(b-a, c-a) @ (a-centre) >= 0 else simplex[[0, 2, 1]])
    return points, np.asarray(faces, dtype=int)


def merged_cell_mesh(part: dict):
    """All non-cylinder cells of a part as ONE flat-shaded triangle mesh in the part frame.

    Returns (vertices[3T,3], normals[3T,3]) with unshared vertices and explicit face
    normals, or None if the part has no such cells. Unclipped cylinders are excluded
    (kept as exact MuJoCo cylinder geoms). Same cell geometry as the per-cell path:
    box/convex_hull hulls, 64-segment tubes, clipped wedge unions.
    """
    tris = []
    for shape in part["shapes"]:
        kind = shape["kind"]
        if kind == "cylinder" and not shape.get("end_clip_planes"):
            continue
        if kind in ("box", "convex_hull"):
            v, f = _hull_mesh(catalog_cell_vertices(shape))
        elif kind in CURVED_KINDS:
            curved_dimensions(shape)
            v, f = clipped_curved_mesh(shape) if shape.get("end_clip_planes") else unclipped_tube_mesh(shape)
        else:
            raise ValueError(f"unsupported explicit catalog cell: {kind}")
        v = v @ _rotation(shape["pose"]["quat"]).T + np.asarray(shape["pose"]["xyz"], float)
        tris.append(v[f])
    if not tris:
        return None
    tri = np.concatenate(tris)
    normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    keep = np.linalg.norm(normal, axis=1) > 1e-14
    tri, normal = tri[keep], normal[keep]/np.linalg.norm(normal[keep], axis=1, keepdims=True)
    return tri.reshape(-1, 3), np.repeat(normal, 3, 0)


def _smooth_cylinder(shape):
    """Closed CURVED_SEGMENTS-segment cylinder with RADIAL side normals (smooth shading,
    like Mitsuba's analytic cylinder) and flat caps. Returns (tri[T,3,3], nrm[T,3,3])."""
    outer, _, half = curved_dimensions(shape)
    n = CURVED_SEGMENTS
    a = np.linspace(0, 2*np.pi, n, endpoint=False); c, s = np.cos(a), np.sin(a)
    tris, nrms = [], []
    for i in range(n):
        j = (i+1) % n
        p = lambda k, z: np.array([outer*c[k], outer*s[k], z]); r = lambda k: np.array([c[k], s[k], 0.])
        tris += [[p(i, -half), p(j, -half), p(j, half)], [p(i, -half), p(j, half), p(i, half)]]
        nrms += [[r(i), r(j), r(j)], [r(i), r(j), r(i)]]
        up, dn = np.array([0, 0, 1.]), np.array([0, 0, -1.])
        tris += [[np.array([0, 0, half]), p(i, half), p(j, half)], [np.array([0, 0, -half]), p(j, -half), p(i, -half)]]
        nrms += [[up]*3, [dn]*3]
    return np.asarray(tris), np.asarray(nrms)


def merged_part_mesh(part: dict):
    """EVERY cell of a part (cylinders included) as ONE triangle mesh in the part frame.

    Cylinders: 64-segment with radial side normals (smooth, approximating the analytic
    cylinder); all other cells flat-shaded as in merged_cell_mesh. Returns
    (vertices[3T,3], normals[3T,3])."""
    v_flat = merged_cell_mesh(part)
    tri_all, nrm_all = [], []
    if v_flat is not None:
        tri_all.append(v_flat[0].reshape(-1, 3, 3)); nrm_all.append(v_flat[1].reshape(-1, 3, 3))
    for shape in part["shapes"]:
        if shape["kind"] == "cylinder" and not shape.get("end_clip_planes"):
            t, nm = _smooth_cylinder(shape)
            R = _rotation(shape["pose"]["quat"]); tvec = np.asarray(shape["pose"]["xyz"], float)
            tri_all.append(t @ R.T + tvec); nrm_all.append(nm @ R.T)
    return np.concatenate(tri_all).reshape(-1, 3), np.concatenate(nrm_all).reshape(-1, 3)


def append_native_catalog_body(worldbody, asset, name: str, part: dict, xyz, wxyz, *, merge_cells=False) -> None:
    """Native-contact counterpart of rust_demonstrations.append_catalog_body.

    Identical element structure for box/convex_hull except contype=conaffinity=0;
    adds exact cylinders and appearance-only tube / clipped meshes.

    merge_cells=True (renderer performance): all non-cylinder cells become ONE
    flat-shaded appearance mesh per part, so a renderer updates one mesh per moving
    part instead of one per cell; unclipped cylinders stay exact cylinder geoms.
    """
    if not (type(merge_cells) is bool or merge_cells == "all"):
        raise ValueError("merge_cells must be False, True or 'all'")
    if merge_cells:
        body = ET.SubElement(worldbody, "body", name=name, pos=_numbers(xyz), quat=_numbers(wxyz))
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        inertial = part["inertial"]
        ET.SubElement(body, "inertial", pos=_numbers(inertial["center_of_mass_m"]),
                      quat=_numbers(inertial["principal_axes_wxyz"]), mass=str(inertial["mass_kg"]),
                      diaginertia=_numbers(inertial["diagonal_kg_m2"]))
        common = dict(contype="0", conaffinity="0", friction=f"{part['material']['friction']} .005 .0001",
                      rgba=".92 .35 .06 1", group="2")
        merged = merged_part_mesh(part) if merge_cells == "all" else merged_cell_mesh(part)
        if merged is not None:
            vertices, normals = merged
            ET.SubElement(asset, "mesh", name=f"{name}__cells", vertex=_numbers(vertices.ravel()),
                          normal=_numbers(normals.ravel()), face=" ".join(str(i) for i in range(len(vertices))))
            ET.SubElement(body, "geom", name=f"{name}__cells", type="mesh", mesh=f"{name}__cells", **common)
        for index, shape in enumerate(part["shapes"]):
            if merge_cells != "all" and shape["kind"] == "cylinder" and not shape.get("end_clip_planes"):
                outer, _, half = curved_dimensions(shape)
                ET.SubElement(body, "geom", name=f"{name}__solid_{index}", type="cylinder",
                              size=_numbers((outer, half)), pos=_numbers(shape["pose"]["xyz"]),
                              quat=_numbers(shape["pose"]["quat"]), **common)
        return
    body = ET.SubElement(worldbody, "body", name=name, pos=_numbers(xyz), quat=_numbers(wxyz))
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    inertial = part["inertial"]
    ET.SubElement(body, "inertial", pos=_numbers(inertial["center_of_mass_m"]),
                  quat=_numbers(inertial["principal_axes_wxyz"]), mass=str(inertial["mass_kg"]),
                  diaginertia=_numbers(inertial["diagonal_kg_m2"]))
    for index, shape in enumerate(part["shapes"]):
        geom_name = f"{name}__solid_{index}"
        attributes = dict(name=geom_name, pos=_numbers(shape["pose"]["xyz"]),
            quat=_numbers(shape["pose"]["quat"]), contype="0", conaffinity="0",
            friction=f"{part['material']['friction']} .005 .0001", rgba=".92 .35 .06 1", group="2")
        kind = shape["kind"]
        if kind == "box":
            catalog_cell_vertices(shape)
            attributes.update(type="box", size=_numbers(shape["half_extents_m"]))
        elif kind == "convex_hull":
            vertices = catalog_cell_vertices(shape)
            ET.SubElement(asset, "mesh", name=geom_name, vertex=_numbers(vertices.ravel()))
            attributes.update(type="mesh", mesh=geom_name)
        elif kind in CURVED_KINDS:
            outer, inner, half = curved_dimensions(shape)
            if kind == "cylinder" and not shape.get("end_clip_planes"):
                attributes.update(type="cylinder", size=_numbers((outer, half)))
            else:
                vertices, faces = (unclipped_tube_mesh(shape) if not shape.get("end_clip_planes")
                                   else clipped_curved_mesh(shape))
                ET.SubElement(asset, "mesh", name=geom_name, vertex=_numbers(vertices.ravel()),
                              face=" ".join(str(int(i)) for i in faces.ravel()))
                attributes.update(type="mesh", mesh=geom_name)
        else:
            raise ValueError(f"unsupported explicit catalog cell: {kind}")
        ET.SubElement(body, "geom", **attributes)
