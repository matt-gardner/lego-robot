"""Stock CoACD on a Boolean union of reconstructed, genuinely closed solids."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import MultiPoint
from shapely.ops import unary_union

from so101.compact_solid_collision import mesh_hulls
from so101.layered_collision import section_polygons
from so101.pile_pool import atomic_json
from so101.solid_collision import replace_collision_geometry


def convex_surface(points):
    points = np.unique(points, axis=0)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    reverse = np.sum(normals * hull.equations[:, :3], axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return points, faces


def closed_union(hulls):
    import manifold3d as manifold

    pieces = []
    for points in hulls:
        vertices, faces = convex_surface(points)
        piece = manifold.Manifold(manifold.Mesh64(
            vert_properties=np.ascontiguousarray(vertices, dtype=np.float64),
            tri_verts=np.ascontiguousarray(faces, dtype=np.uint64)))
        if piece.status() != manifold.Error.NoError:
            raise ValueError(f"Invalid convex solid input: {piece.status()}")
        pieces.append(piece)
    union = manifold.Manifold.batch_boolean(pieces, manifold.OpType.Add)
    if union.status() != manifold.Error.NoError or union.volume() <= 0:
        raise ValueError(f"Closed Boolean union failed: {union.status()}")
    return union


def fused_union(hulls, gap_m=1e-7):
    if not math.isfinite(gap_m) or gap_m <= 0:
        raise ValueError("Positive finite fusion gap required")
    half_width = gap_m * .51
    offsets = np.array(list(itertools.product((-half_width, half_width), repeat=3)))
    expanded = [(points[:, None, :] + offsets).reshape(-1, 3) for points in hulls]
    simplify_tolerance = gap_m * .1
    return closed_union(expanded).simplify(simplify_tolerance), {
        "method": "Minkowski cube per cell, Boolean union, then bounded native simplification",
        "guaranteed_fused_gap_m": gap_m, "cube_half_width_m": half_width,
        "simplification_tolerance_m": simplify_tolerance,
        "maximum_euclidean_displacement_m": float(np.sqrt(3) * half_width + simplify_tolerance),
        "scope": "Bound relative to input cells; geometry is expanded, not silently filtered",
    }


def indexed_closed_mesh(solid):
    mesh = solid.to_mesh64()
    vertices = np.asarray(mesh.vert_properties)[:, :3]
    faces = np.asarray(mesh.tri_verts, dtype=np.int32)
    if len(mesh.merge_from_vert):
        parents = np.arange(len(vertices))

        def representative(index):
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        for source, target in zip(mesh.merge_from_vert, mesh.merge_to_vert):
            parents[representative(source)] = representative(target)
        faces = np.array([representative(index) for index in range(len(vertices))])[faces]
    # Coincident vertices on distinct surface sheets are not interchangeable.
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, multiplicity = np.unique(edges, axis=0, return_counts=True)
    if np.any(multiplicity != 2):
        raise ValueError("Exported closed-solid mesh has unmatched or non-manifold indexed edges")
    return vertices, faces.astype(np.int32)


def compare_sections(triangles, hulls, *, maximum_samples=321):
    levels = np.unique(np.round(triangles[:, :, 2].ravel(), 12))
    heights = np.unique(np.concatenate([
        np.linspace(levels[0], levels[-1], 43)[1:-1],
        [low + fraction * (high - low) for low, high in zip(levels[:-1], levels[1:])
         for fraction in (.2113248654, .5, .7886751346) if high - low > 1e-12],
    ]))
    if len(heights) > maximum_samples:
        heights = heights[np.linspace(0, len(heights) - 1, maximum_samples, dtype=int)]
    surfaces = []
    for points in hulls:
        vertices, faces = convex_surface(points)
        edges = np.unique(np.sort(np.concatenate(
            (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
        surfaces.append((vertices, vertices[edges[:, 0]], vertices[edges[:, 1]],
                         vertices[:, 2].min(), vertices[:, 2].max()))
    rows = []
    ambiguous = []
    maximum_error = maximum_added = maximum_missing = 0.
    empty_mismatches = hole_mismatches = 0
    for height in heights:
        try:
            reference = unary_union(section_polygons(triangles, float(height)))
        except ValueError as error:
            ambiguous.append({"height_m": float(height), "reason": str(error)})
            continue
        polygons = []
        for vertices, a, b, low, high in surfaces:
            if not low <= height <= high:
                continue
            active = (a[:, 2] - height) * (b[:, 2] - height) < 0
            intersections = a[active] + (b[active] - a[active]) * (
                (height - a[active, 2]) / (b[active, 2] - a[active, 2]))[:, None]
            points = np.concatenate((intersections, vertices[abs(vertices[:, 2] - height) < 1e-12]))
            if len(points) >= 3:
                polygon = MultiPoint(points[:, :2]).convex_hull
                if polygon.area > 0:
                    polygons.append(polygon)
        actual = unary_union(polygons)
        added, missing = actual.difference(reference).area, reference.difference(actual).area
        maximum_added, maximum_missing = max(maximum_added, added), max(maximum_missing, missing)
        source_holes = sum(len(p.interiors) for p in getattr(reference, "geoms", [reference]))
        actual_holes = sum(len(p.interiors) for p in getattr(actual, "geoms", [actual]))
        hole_mismatches += source_holes != actual_holes
        empty_mismatches += reference.is_empty != actual.is_empty
        error = None
        if not reference.is_empty and not actual.is_empty:
            error = float(reference.boundary.hausdorff_distance(actual.boundary))
            maximum_error = max(maximum_error, error)
        rows.append({"height_m": float(height), "boundary_error_m": error,
                     "added_material_m2": added, "missing_material_m2": missing,
                     "source_holes": source_holes, "solid_holes": actual_holes})
    return {"maximum_sampled_boundary_error_m": maximum_error,
            "maximum_sampled_added_material_m2": maximum_added,
            "maximum_sampled_missing_material_m2": maximum_missing,
            "hole_count_mismatch_samples": int(hole_mismatches),
            "empty_mismatch_samples": int(empty_mismatches),
            "ambiguous_source_sections": ambiguous, "samples": rows,
            "scope": "Sampled horizontal sections, not a certified 3D error or clutch qualification"}


def decompose_closed(source: Path, output: Path, *, error_m=.00005, maximum_hulls=128,
                     seed=20261213):
    import coacd

    if output.exists():
        raise FileExistsError(output)
    if not math.isfinite(error_m) or error_m <= 0 or maximum_hulls <= 0:
        raise ValueError("Positive finite error and positive hull budget required")
    started = time.monotonic()
    root = ET.parse(source).getroot()
    cells = mesh_hulls(root)
    union, fusion = fused_union(cells)
    if len(union.decompose()) != 1:
        raise ValueError("Bounded 0.1 micrometre fusion did not produce one connected solid")
    vertices, faces = indexed_closed_mesh(union)
    volume = float(union.volume())
    cell_volume = sum(ConvexHull(points).volume for points in cells)
    union_error = abs(volume - cell_volume) / cell_volume
    if union_error > 1e-3:
        raise ValueError(f"Bounded fusion changes input cell volume by more than 0.1%: {union_error}")
    output.mkdir(parents=True)
    np.savez_compressed(output / "closed-input.npz", vertices=vertices, faces=faces)
    receipt = {
        "status": "decomposing", "method": "closed-union-coacd-v1",
        "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_cells": len(cells), "closed_input_vertices": len(vertices),
        "closed_input_triangles": len(faces), "closed_input_components": len(union.decompose()),
        "closed_input_volume_m3": volume, "input_cell_volume_relative_error": union_error,
        "fusion": fusion, "indexed_edge_multiplicity": 2,
        "boolean_wall_seconds": time.monotonic() - started,
        "coacd_version": importlib.metadata.version("coacd"),
        "manifold3d_version": importlib.metadata.version("manifold3d"),
        "coacd_error_m": error_m, "requested_maximum_hulls": maximum_hulls,
        "seed": seed, "preprocess": "off",
    }
    atomic_json(output / "compaction.json", receipt)
    coacd.set_log_level("warn")
    decomposition_started = time.monotonic()
    result = coacd.run_coacd(
        coacd.Mesh(np.ascontiguousarray(vertices, dtype=np.float64),
                   np.ascontiguousarray(faces, dtype=np.int32)),
        threshold=error_m, real_metric=True, preprocess_mode="off",
        max_convex_hull=maximum_hulls, resolution=10000, mcts_iterations=150,
        seed=seed, merge=True)
    receipt["decomposition_wall_seconds"] = time.monotonic() - decomposition_started
    if not result:
        raise ValueError("CoACD returned no solid hulls")
    hulls = [piece[0] for piece in result]
    visual = root.find("asset/mesh[@name='visual_0']")
    if visual is None:
        raise ValueError("Missing original visual surface for independent fidelity measurement")
    original_vertices = np.fromstring(visual.get("vertex"), sep=" ").reshape(-1, 3)
    original_faces = np.fromstring(visual.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    fidelity = compare_sections(original_vertices[original_faces], hulls)
    after_volume = float(closed_union(hulls).volume())
    volume_error = abs(after_volume - volume) / volume
    replace_collision_geometry(root, hulls)
    mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    failures = []
    if len(hulls) > maximum_hulls:
        failures.append("Requested hull budget not met")
    if fidelity["maximum_sampled_boundary_error_m"] > .0001:
        failures.append("Sampled section boundary error exceeds 0.1 mm")
    if fidelity["hole_count_mismatch_samples"] or fidelity["empty_mismatch_samples"]:
        failures.append("Sampled cavity/section topology differs")
    if fidelity["ambiguous_source_sections"]:
        failures.append("Some source sections are ambiguous")
    if volume_error > .01:
        failures.append("Solid union volume error exceeds 1%")
    receipt.update(
        status="rejected-fidelity" if failures else "candidate-passes-sampled-checks",
        failures=failures, solids_after=len(hulls), fidelity=fidelity,
        output_union_volume_m3=after_volume, relative_volume_error=volume_error,
        wall_seconds=time.monotonic() - started,
        limitations=["Experimental, not production", "Hull count is not measured contact count",
                     "Cavity checks are sampled, not full stud/clutch qualification"])
    ET.ElementTree(root).write(output / "part.xml", encoding="unicode")
    atomic_json(output / "compaction.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--error-mm", type=float, default=.05)
    parser.add_argument("--maximum-hulls", type=int, default=128)
    args = parser.parse_args()
    result = decompose_closed(args.source, args.output, error_m=args.error_mm / 1000,
                              maximum_hulls=args.maximum_hulls)
    print(json.dumps({key: value for key, value in result.items() if key != "fidelity"}, indent=2))


if __name__ == "__main__":
    main()
