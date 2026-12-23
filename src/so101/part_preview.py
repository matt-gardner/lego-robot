"""Part previews drawn from the catalog's simple shapes."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import ConvexHull

BACKGROUND = (238, 242, 246)
LIGHT = np.array([0.35, -0.5, 0.79])
PREVIEW_COLOR = [0.8, 0.25, 0.1, 1.0]
CIRCLE_SEGMENTS = 32
BOX_FACES = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]


def _rotation(quat) -> np.ndarray:
    w, x, y, z = np.asarray(quat, float) / np.linalg.norm(quat)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _ring_strip(first: int, second: int) -> list[list[int]]:
    faces = []
    for i in range(CIRCLE_SEGMENTS):
        j = (i + 1) % CIRCLE_SEGMENTS
        faces += [[first + i, first + j, second + j], [first + i, second + j, second + i]]
    return faces


def _clip(vertices: np.ndarray, faces: list[list[int]], planes: list[dict]):
    """Cut a triangle mesh by ``normal . x <= offset_m`` half-spaces (cut faces stay open)."""
    polygons = [[vertices[index] for index in face] for face in faces]
    for plane in planes:
        normal, offset = np.asarray(plane["normal"], float), float(plane["offset_m"])
        kept = []
        for polygon in polygons:
            out = []
            for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                da, db = float(normal @ a) - offset, float(normal @ b) - offset
                if da <= 0:
                    out.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    out.append(a + (b - a) * (da / (da - db)))
            if len(out) >= 3:
                kept.append(out)
        polygons = kept
    points, triangles = [], []
    for polygon in polygons:
        base = len(points)
        points += polygon
        triangles += [[base, base + i, base + i + 1] for i in range(1, len(polygon) - 1)]
    return np.array(points), triangles


def _shape_mesh(shape: dict):
    kind = shape["kind"]
    if kind == "box":
        half = np.asarray(shape["half_extents_m"], float)
        vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        return vertices, BOX_FACES
    if kind == "convex_hull":
        vertices = np.asarray(shape["vertices_m"], float)
        return vertices, ConvexHull(vertices).simplices.tolist()
    if kind not in ("cylinder", "annular_tube"):
        raise ValueError(f"Unknown part shape: {kind}")
    outer = shape["radius_m"] if kind == "cylinder" else shape["outer_radius_m"]
    inner = 0.0 if kind == "cylinder" else shape["inner_radius_m"]
    angle = np.arange(CIRCLE_SEGMENTS) * 2 * np.pi / CIRCLE_SEGMENTS
    circle = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], 1)
    end = np.array([0, 0, shape["half_length_m"]])
    n = CIRCLE_SEGMENTS
    vertices = np.vstack([circle * outer - end, circle * outer + end, circle * inner - end, circle * inner + end])
    faces = _ring_strip(0, n) + _ring_strip(2 * n, 0) + _ring_strip(n, 3 * n)
    if inner:
        faces += _ring_strip(3 * n, 2 * n)
    planes = shape.get("end_clip_planes") or []
    return _clip(vertices, faces, planes) if planes else (vertices, faces)


def simple_geometry(content: bytes) -> dict:
    """Triangles for a catalog part made of boxes, cylinders, tubes and convex hulls."""
    meshes = []
    for shape in json.loads(content)["shapes"]:
        vertices, faces = _shape_mesh(shape)
        if not len(faces):
            continue
        pose = shape["pose"]
        vertices = vertices @ _rotation(pose["quat"]).T + np.asarray(pose["xyz"], float)
        if not np.isfinite(vertices).all():
            raise ValueError("Part shape is not finite")
        meshes.append({"vertices": vertices.tolist(), "faces": faces, "color": PREVIEW_COLOR})
    if not meshes:
        raise FileNotFoundError("Part has no shapes")
    return {"meshes": meshes}


def visual_geometry(content: bytes) -> dict:
    if b"<!DOCTYPE" in content or b"<!ENTITY" in content:
        raise ValueError("MJCF declarations are not supported in previews")
    root = ET.fromstring(content)
    if any(any(body.get(key) for key in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis"))
           for body in root.findall(".//body")):
        raise ValueError("Transformed part bodies require a published preview adapter")
    assets = {mesh.get("name"): mesh for mesh in root.findall("./asset/mesh")}
    meshes = []
    for geom in root.findall(".//geom"):
        if geom.get("group") != "2" or geom.get("type") != "mesh":
            continue
        if geom.get("pos") or geom.get("quat") or geom.get("euler"):
            raise ValueError("Transformed visual geoms require a published preview adapter")
        mesh = assets.get(geom.get("mesh"))
        if mesh is None or mesh.get("file") or mesh.get("scale"):
            raise ValueError("Preview requires embedded, part-local visual meshes")
        values = [float(value) for value in mesh.get("vertex", "").split()]
        indices = [int(value) for value in mesh.get("face", "").split()]
        color = [float(value) for value in geom.get("rgba", "0.8 0.25 0.1 1").split()]
        if (not values or len(values) % 3 or len(indices) % 3 or not indices
                or not all(math.isfinite(value) for value in values)
                or len(color) != 4 or not all(math.isfinite(value) and 0 <= value <= 1 for value in color)):
            raise ValueError("Invalid visual mesh data")
        vertices = [values[index:index + 3] for index in range(0, len(values), 3)]
        if any(index < 0 or index >= len(vertices) for index in indices):
            raise ValueError("Visual face index outside vertex array")
        meshes.append({"vertices": vertices,
                       "faces": [indices[index:index + 3] for index in range(0, len(indices), 3)],
                       "color": color})
    if not meshes:
        raise FileNotFoundError("No prepared visual geometry")
    return {"meshes": meshes}


def thumbnail(geometry: dict, width: int = 320, height: int = 240) -> bytes:
    """Draw the part as a PNG with a per-pixel depth test, supersampled for smooth edges."""
    points = np.concatenate([np.asarray(mesh["vertices"], float) for mesh in geometry["meshes"]])
    center = (points.min(0) + points.max(0)) / 2
    radius = float(np.linalg.norm(points - center, axis=1).max())
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Degenerate visual geometry")
    yaw, pitch, factor = -0.65, 0.55, 3
    w, h = width * factor, height * factor
    view = np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [-math.sin(pitch) * math.sin(yaw), -math.sin(pitch) * math.cos(yaw), math.cos(pitch)],
        [math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), math.sin(pitch)]])
    image = np.full((h, w, 3), BACKGROUND, np.float32)
    nearest = np.full((h, w), -np.inf)
    for mesh in geometry["meshes"]:
        vertices = np.asarray(mesh["vertices"], float)
        screen = (vertices - center) @ view.T / radius
        screen[:, 0] = w / 2 + screen[:, 0] * min(w, h) * 0.46
        screen[:, 1] = h / 2 - screen[:, 1] * min(w, h) * 0.46
        for face in mesh["faces"]:
            a, b, c = screen[face]
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-9:
                continue
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)[:2]).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)[:2]).astype(int) + 1, (w, h))
            y, x = np.mgrid[y0:y1, x0:x1] + 0.5
            v = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area
            u = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area
            depth = a[2] + v * (b[2] - a[2]) + u * (c[2] - a[2])
            region = nearest[y0:y1, x0:x1]
            visible = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (depth > region)
            normal = np.cross(vertices[face[1]] - vertices[face[0]], vertices[face[2]] - vertices[face[0]])
            shade = 0.4 + 0.6 * abs(normal @ LIGHT) / np.linalg.norm(normal)
            region[visible] = depth[visible]
            image[y0:y1, x0:x1][visible] = np.asarray(mesh["color"][:3]) * shade * 255
    small = image.reshape(height, factor, width, factor, 3).mean((1, 3)).round().astype(np.uint8)
    encoded, png = cv2.imencode(".png", small[:, :, ::-1])
    if not encoded:
        raise ValueError("Could not encode part preview")
    return png.tobytes()
