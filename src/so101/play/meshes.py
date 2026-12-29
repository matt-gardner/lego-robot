"""Meshes for the play page, packed into one binary message: pieces from their collision shapes, the robot from its CAD files.

A message is the length of its JSON head (uint32), the head, and the arrays it names by offset. Lengths are metres.
"""
import json
import math
import struct

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from so101.arm_planner import rotation

SIDES = 28


def pack(head, arrays):
    """``head`` plus named arrays; the page reads them back as typed arrays, so each begins at a multiple of four."""
    table, chunks, offset = {}, [], 0
    for name, array in arrays.items():
        raw = np.ascontiguousarray(array).tobytes()
        table[name] = dict(offset=offset, length=int(np.size(array)), kind=str(array.dtype))
        raw += b'\0' * (-len(raw) % 4)
        chunks.append(raw)
        offset += len(raw)
    text = json.dumps(dict(head, arrays=table), separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    return struct.pack('<I', len(text)) + text + b''.join(chunks)


def _box(half):
    corners, normals = [], []
    for axis in range(3):
        for sign in (-1., 1.):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            square = np.zeros((4, 3))
            square[:, axis] = sign
            square[:, u], square[:, v] = (-1, 1, 1, -1), (-1, -1, 1, 1)
            order = (0, 1, 2, 0, 2, 3) if sign > 0 else (0, 2, 1, 0, 3, 2)
            corners.append(square[list(order)] * half)
            normal = np.zeros(3)
            normal[axis] = sign
            normals.append(np.tile(normal, (6, 1)))
    return np.vstack(corners), np.vstack(normals)


def _tube(outer, inner, half):
    """A cylinder, or a tube if ``inner`` is not zero."""
    angle = np.linspace(0, 2 * math.pi, SIDES + 1)
    ring = np.c_[np.cos(angle), np.sin(angle)]
    a, b = ring[:-1], ring[1:]
    level = lambda flat, z: np.c_[flat, np.full(len(flat), z)]
    points, normals = [], []

    def quads(p, q, r, s, n_p, n_q):
        points.append(np.stack([p, q, r, p, r, s], 1).reshape(-1, 3))
        normals.append(np.stack([n_p, n_q, n_q, n_p, n_q, n_p], 1).reshape(-1, 3))

    quads(level(a * outer, -half), level(b * outer, -half), level(b * outer, half), level(a * outer, half), level(a, 0), level(b, 0))
    if inner:
        quads(level(b * inner, -half), level(a * inner, -half), level(a * inner, half), level(b * inner, half), level(-b, 0), level(-a, 0))
    for sign in (-1, 1):
        up = np.tile([0., 0., sign], (SIDES, 1))
        first, second = (a, b) if sign > 0 else (b, a)
        quads(level(first * inner, sign * half), level(first * outer, sign * half), level(second * outer, sign * half), level(second * inner, sign * half), up, up)
    return np.vstack(points), np.vstack(normals)


def _hull(corners):
    try:
        hull = ConvexHull(corners)
    except QhullError:
        return np.zeros((0, 3)), np.zeros((0, 3))
    faces, outward = corners[hull.simplices], hull.equations[:, :3]
    turned = np.einsum('ij,ij->i', np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), outward) < 0
    faces[turned] = faces[turned][:, ::-1]
    return faces.reshape(-1, 3), np.repeat(outward, 3, 0)


def part_mesh(raw):
    """Triangle corners and their normals for one catalog part, in the part's frame."""
    points, normals = [], []
    for shape in json.loads(raw)['shapes']:
        kind, turn = shape['kind'], rotation(shape['pose']['quat'])
        if kind == 'box':
            corner, normal = _box(np.asarray(shape['half_extents_m'], float))
        elif kind == 'cylinder':
            corner, normal = _tube(shape['radius_m'], 0., shape['half_length_m'])
        elif kind == 'annular_tube':
            corner, normal = _tube(shape['outer_radius_m'], shape['inner_radius_m'], shape['half_length_m'])
        elif kind == 'convex_hull':
            corner, normal = _hull(np.asarray(shape['vertices_m'], float).reshape(-1, 3))
        else:
            raise ValueError(f'unsupported shape {kind}')
        corner, normal = np.asarray(shape['pose']['xyz'], float) + corner @ turn.T, normal @ turn.T
        for plane in shape.get('end_clip_planes', ()):  # As in arm_planner.surface_points.
            across = np.asarray(plane['normal'], float)
            along = turn[:, 2] if abs(across @ turn[:, 2]) > .3 else across
            corner = corner - np.outer(np.maximum(0., corner @ across - plane['offset_m']) / (across @ along), along)
        points.append(corner)
        normals.append(normal)
    return np.vstack(points), np.vstack(normals)


def parts_message(parts):
    """Meshes of the distinct parts of a pile. ``parts``: raw bytes by name."""
    head, corners, normals, first = {}, [], [], 0
    for name, raw in parts.items():
        corner, normal = part_mesh(raw)
        head[name] = dict(first=first, count=len(corner))
        first += len(corner)
        corners.append(corner)
        normals.append(normal)
    # Hundredths of a millimetre and 127ths, which halves what goes over the line.
    return pack(dict(parts=head, scale=1e-5), dict(points=np.rint(np.vstack(corners) * 1e5).astype('<i2'), normals=np.rint(np.vstack(normals) * 127).astype('i1')))
