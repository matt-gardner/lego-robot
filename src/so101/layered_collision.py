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
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize_full, unary_union

from so101.coplanar_collision import merge_coplanar_triangles
from so101.solid_collision import replace_collision_geometry


SECTION_WELD_TOLERANCE_M = 1e-7


def _weld_segments(segments):
    points, inverse = np.unique(np.asarray(segments).reshape(-1, 2), axis=0, return_inverse=True)
    tree = cKDTree(points)
    representatives = np.full(len(points), -1, dtype=int)
    for index, point in enumerate(points):
        if representatives[index] >= 0:
            continue
        nearby = np.asarray(tree.query_ball_point(point, SECTION_WELD_TOLERANCE_M), dtype=int)
        representatives[nearby[representatives[nearby] < 0]] = index
    welded = points[representatives][inverse].reshape(-1, 2, 2)
    return [segment for segment in welded if np.linalg.norm(segment[1] - segment[0]) > 1e-12]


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
    segments = _weld_segments(segments)
    if not segments:
        raise ValueError("Source section collapses below the numeric weld resolution")
    cells, cuts, dangles, invalid = polygonize_full(
        unary_union([LineString(segment) for segment in segments]))

    def winding_at(point):
        winding = 0
        for a, b in segments:
            cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
            if a[1] <= point[1] < b[1] and cross > 0:
                winding += 1
            elif b[1] <= point[1] < a[1] and cross < 0:
                winding -= 1
        return winding

    if invalid.length > 1e-10:
        raise ValueError("Invalid source section ring; cavity material is ambiguous")
    for line in (*cuts.geoms, *dangles.geoms):
        coordinates = np.asarray(line.coords)
        for a, b in zip(coordinates[:-1], coordinates[1:]):
            direction = b - a
            length = np.linalg.norm(direction)
            if length <= 1e-10:
                continue
            normal = np.array([-direction[1], direction[0]]) / length * min(1e-8, length / 100)
            for fraction in (.2113248654, .5, .7886751346):
                point = a + fraction * direction
                if not winding_at(point + normal) or not winding_at(point - normal):
                    raise ValueError("Open source section boundary; cavity material is ambiguous")
    polygons = []
    for polygon in cells.geoms:
        if winding_at(np.asarray(polygon.representative_point().coords[0])):
            polygons.append(polygon)
    if not polygons:
        raise ValueError("Source section has boundary segments but no material regions")
    merged = unary_union(polygons)
    return list(merged.geoms) if hasattr(merged, "geoms") else [merged]


def solid_layers(triangles: np.ndarray, maximum_slice_height_m: float = .0002, *,
                 maximum_solids: int | None = None, maximum_layers: int | None = None):
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 3)
            or not len(triangles) or not np.isfinite(triangles).all()):
        raise ValueError("Expected finite source triangles")
    if not np.isfinite(maximum_slice_height_m) or maximum_slice_height_m <= 0:
        raise ValueError("Maximum slice height must be positive and finite")
    if any(limit is not None and limit <= 0 for limit in (maximum_solids, maximum_layers)):
        raise ValueError("Decomposition limits must be positive")
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    if np.any(lengths == 0):
        raise ValueError("Degenerate source triangle")
    axis, prismatic = 2, False
    for candidate in (2, 1, 0):
        vertical = np.abs(normals[:, candidate]) / lengths
        if np.all((vertical < 1e-9) | (vertical > 1 - 1e-9)):
            axis, prismatic = candidate, True
            break
    order = ((1, 2, 0), (2, 0, 1), (0, 1, 2))[axis]
    triangles = triangles[:, :, order]
    levels = np.unique(np.round(triangles[:, :, 2].ravel(), 12))
    if not prismatic:
        levels = np.unique(np.concatenate([
            np.linspace(low, high, max(2, int(np.ceil((high - low) / maximum_slice_height_m)) + 1))
            for low, high in zip(levels[:-1], levels[1:])]))
    if maximum_layers is not None and len(levels) - 1 > maximum_layers:
        raise ValueError(f"Layer budget exceeded: {len(levels) - 1} > {maximum_layers}")
    hulls = []
    total_area_volume = 0.
    reference_volume = 0.
    maximum_partition_error = maximum_boundary_error = maximum_void_intrusion = 0.
    sampled_hole_counts = []
    for low, high in zip(levels[:-1], levels[1:]):
        if high - low <= 1e-12:
            continue
        polygons = section_polygons(triangles, (low + high) / 2)
        partitions = []
        for polygon in polygons:
            triangulation = shapely.constrained_delaunay_triangles(polygon)
            triangles_2d = np.array([np.asarray(triangle.exterior.coords)[:3]
                                     for triangle in triangulation.geoms])
            triangles_3d = np.concatenate((triangles_2d, np.zeros((*triangles_2d.shape[:2], 1))), axis=2)
            for patch in merge_coplanar_triangles(triangles_3d):
                points = np.concatenate((patch + [0, 0, low], patch + [0, 0, high]))
                hulls.append(points)
                partitions.append(Polygon(patch[:, :2]).convex_hull)
                if maximum_solids is not None and len(hulls) > maximum_solids:
                    raise ValueError(f"Solid budget exceeded: > {maximum_solids}")
            total_area_volume += polygon.area * (high - low)
        target, actual = unary_union(polygons), unary_union(partitions)
        partition_error = target.symmetric_difference(actual).area
        maximum_partition_error = max(maximum_partition_error, partition_error)
        if partition_error > max(1e-16, target.area * 1e-8):
            raise ValueError(f"Convex partition changes section material: {partition_error} m2")
        samples = [(target, 1.)] if prismatic else [
            (unary_union(section_polygons(triangles, low + fraction * (high - low))), .5)
            for fraction in (.5 - np.sqrt(3) / 6, .5 + np.sqrt(3) / 6)]
        for reference, weight in samples:
            if reference.is_empty != actual.is_empty:
                raise ValueError("Section topology disappears inside a source Z interval")
            reference_volume += reference.area * (high - low) * weight
            if not reference.is_empty:
                maximum_boundary_error = max(
                    maximum_boundary_error, float(reference.boundary.hausdorff_distance(actual.boundary)))
                maximum_void_intrusion = max(maximum_void_intrusion, actual.difference(reference).area)
                sampled_hole_counts.append({
                    "source": sum(len(p.interiors) for p in getattr(reference, "geoms", [reference])),
                    "solid": sum(len(p.interiors) for p in getattr(actual, "geoms", [actual]))})
    if not hulls:
        raise ValueError("No solid volume reconstructed from mesh sections")
    hulls = [points[:, np.argsort(order)] for points in hulls]
    return hulls, {"axis": f"source {'XYZ'[axis]}", "exact_prismatic_layers": prismatic,
                   "layers": len(levels) - 1, "section_volume_m3": total_area_volume,
                   "maximum_slice_height_m": maximum_slice_height_m if not prismatic else None,
                   "section_numeric_weld_tolerance_m": SECTION_WELD_TOLERANCE_M,
                   "nonprismatic_approximation": "piecewise-constant midpoint sections; not certified"
                   if not prismatic else None,
                   "fidelity": {
                       "maximum_partition_symmetric_difference_m2": maximum_partition_error,
                       "sampled_maximum_boundary_error_m": maximum_boundary_error,
                       "sampled_maximum_void_intrusion_m2": maximum_void_intrusion,
                       "reference_volume_m3": reference_volume,
                       "relative_volume_error": abs(total_area_volume - reference_volume) / reference_volume,
                       "reference_method": "exact constant sections" if prismatic
                       else "two-point Gauss sections per source/slice interval; sampled, not certified",
                       "sampled_hole_counts": sampled_hole_counts}}


def convert(source: Path, output: Path, *, maximum_slice_height_m: float = .0002,
            maximum_solids: int | None = None, maximum_layers: int | None = None):
    if output.exists():
        raise FileExistsError(f"Variant exists: {output}")
    started = time.perf_counter()
    root = ET.parse(source).getroot()
    mesh = root.find("asset/mesh[@name='visual_0']")
    if mesh is None or mesh.get("file"):
        raise ValueError("Expected inline catalog visual surface")
    points = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    hulls, layers = solid_layers(points[faces], maximum_slice_height_m,
                                 maximum_solids=maximum_solids, maximum_layers=maximum_layers)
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
