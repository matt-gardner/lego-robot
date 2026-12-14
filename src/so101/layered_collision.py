"""Generic solid decomposition by oriented mesh sections and convex planar partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from so101.coplanar_collision import merge_coplanar_triangles
from so101.solid_collision import replace_collision_geometry


def section_polygons(triangles: np.ndarray, height: float):
    segments = []
    for triangle in triangles:
        if not triangle[:, 2].min() < height < triangle[:, 2].max():
            continue
        intersections = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            if (a[2] - height) * (b[2] - height) < 0:
                intersections.append(a[:2] + (b[:2] - a[:2]) * (height - a[2]) / (b[2] - a[2]))
        if len(intersections) != 2:
            raise ValueError("Section plane must not coincide with a source vertex")
        a, b = np.round(intersections, 12)
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        direction = np.array([-normal[1], normal[0]])
        if (b - a) @ direction < 0:
            a, b = b, a
        if np.linalg.norm(b - a) > 1e-12:
            segments.append((a, b))
    if not segments:
        return []
    polygons = []
    for polygon in polygonize(unary_union([LineString(segment) for segment in segments])):
        point = np.asarray(polygon.representative_point().coords[0])
        winding = 0
        for a, b in segments:
            cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
            if a[1] <= point[1] < b[1] and cross > 0:
                winding += 1
            elif b[1] <= point[1] < a[1] and cross < 0:
                winding -= 1
        if winding:
            polygons.append(polygon)
    if not polygons:
        raise ValueError("Source section has boundary segments but no material regions")
    merged = unary_union(polygons)
    return list(merged.geoms) if hasattr(merged, "geoms") else [merged]


def solid_layers(triangles: np.ndarray, maximum_slice_height_m: float = .0002):
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 3)
            or not len(triangles) or not np.isfinite(triangles).all()):
        raise ValueError("Expected finite source triangles")
    if not np.isfinite(maximum_slice_height_m) or maximum_slice_height_m <= 0:
        raise ValueError("Maximum slice height must be positive and finite")
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Degenerate source triangle")
    vertical = np.abs(normals[:, 2]) / lengths
    prismatic = bool(np.all((vertical < 1e-9) | (vertical > 1 - 1e-9)))
    levels = np.unique(np.round(triangles[:, :, 2].ravel(), 12))
    if not prismatic:
        levels = np.unique(np.concatenate([
            np.linspace(low, high, max(2, int(np.ceil((high - low) / maximum_slice_height_m)) + 1))
            for low, high in zip(levels[:-1], levels[1:])]))
    hulls = []
    total_area_volume = 0.
    for low, high in zip(levels[:-1], levels[1:]):
        if high - low <= 1e-12:
            continue
        polygons = section_polygons(triangles, (low + high) / 2)
        for polygon in polygons:
            triangulation = shapely.constrained_delaunay_triangles(polygon)
            triangles_2d = np.array([np.asarray(triangle.exterior.coords)[:3]
                                     for triangle in triangulation.geoms])
            triangles_3d = np.concatenate((triangles_2d, np.zeros((*triangles_2d.shape[:2], 1))), axis=2)
            for patch in merge_coplanar_triangles(triangles_3d):
                points = np.concatenate((patch + [0, 0, low], patch + [0, 0, high]))
                hulls.append(points)
            total_area_volume += polygon.area * (high - low)
    if not hulls:
        raise ValueError("No solid volume reconstructed from mesh sections")
    return hulls, {"axis": "source Z", "exact_prismatic_layers": prismatic,
                   "layers": len(levels) - 1, "section_volume_m3": total_area_volume,
                   "maximum_slice_height_m": maximum_slice_height_m if not prismatic else None,
                   "nonprismatic_approximation": "piecewise-constant midpoint sections; not certified"
                   if not prismatic else None}


def convert(source: Path, output: Path, *, maximum_slice_height_m: float = .0002):
    if output.exists():
        raise FileExistsError(f"Variant exists: {output}")
    started = time.perf_counter()
    root = ET.parse(source).getroot()
    mesh = root.find("asset/mesh[@name='visual_0']")
    if mesh is None or mesh.get("file"):
        raise ValueError("Expected inline catalog visual surface")
    points = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    hulls, layers = solid_layers(points[faces], maximum_slice_height_m)
    before, volumes = replace_collision_geometry(root, hulls)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    receipt = {"method": "section-convex-solids-v1", "status": "experimental-not-production",
               "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "collision_geoms_before": before, "collision_geoms_after": len(hulls),
               "hull_volumes_m3": volumes, "mass_kg": float(model.body_mass[1]),
               "inertia": "original explicit inertial retained", "sections": layers,
               "wall_seconds": time.perf_counter() - started, "shapely_version": shapely.__version__}
    output.mkdir(parents=True, exist_ok=False)
    ET.ElementTree(root).write(output / "part.xml", encoding="unicode")
    (output / "decomposition.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
