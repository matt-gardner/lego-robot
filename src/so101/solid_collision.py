"""Experimental, catalog-independent solid convex decomposition of visual surfaces."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def replace_collision_geometry(root: ET.Element, hulls: list[np.ndarray]):
    asset = root.find("asset")
    body = root.find("worldbody/body")
    if asset is None or body is None or body.find("inertial") is None:
        raise ValueError("Expected a catalog mesh template with explicit original inertia")
    collisions = [geom for geom in body.findall("geom")
                  if not (geom.get("contype") == "0" and geom.get("conaffinity") == "0")]
    if not collisions or not hulls:
        raise ValueError("Both original collision geoms and replacement solids are required")
    if any(not geom.get("mesh") or asset.find(f"mesh[@name='{geom.get('mesh')}']") is None
           for geom in collisions):
        raise ValueError("Expected inline source collision mesh assets")
    attributes = {key: value for key, value in collisions[0].attrib.items()
                  if key not in {"name", "mesh"}}
    for geom in collisions:
        if {key: value for key, value in geom.attrib.items()
                if key not in {"name", "mesh"}} != attributes:
            raise ValueError("Source collision properties differ")
        body.remove(geom)
        asset.remove(asset.find(f"mesh[@name='{geom.get('mesh')}']"))
    volumes = []
    for index, points in enumerate(hulls):
        if not np.isfinite(points).all() or len(points) < 4:
            raise ValueError("Invalid solid convex hull")
        volume = float(ConvexHull(points).volume)
        if volume <= 1e-15:
            raise ValueError("Degenerate solid hull")
        volumes.append(volume)
        name = f"solid_{index:04d}"
        ET.SubElement(asset, "mesh", name=name,
                      vertex=" ".join(f"{value:.12g}" for value in points.flat))
        ET.SubElement(body, "geom", **attributes, name=name, mesh=name)
    return len(collisions), volumes


def repair_t_junctions(triangles: np.ndarray, tolerance_m: float = 1e-10):
    """Split coarse triangle edges at existing vertices without moving the surface."""
    triangles = np.asarray(triangles, dtype=float)
    if (triangles.ndim != 3 or triangles.shape[1:] != (3, 3)
            or not len(triangles) or not np.isfinite(triangles).all()):
        raise ValueError("Expected finite source triangles")
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Vertex tolerance must be positive and finite")
    vertices, indices = np.unique(np.round(triangles.reshape(-1, 3), 12),
                                  axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    points = vertices.tolist()
    repaired = []
    split = 0
    for face in faces:
        boundary = []
        for a, b in zip(face, np.roll(face, -1)):
            edge = vertices[b] - vertices[a]
            length2 = float(edge @ edge)
            if length2 <= tolerance_m**2:
                raise ValueError("Degenerate source triangle edge")
            delta = vertices - vertices[a]
            fraction = delta @ edge / length2
            distance = np.linalg.norm(delta - fraction[:, None] * edge, axis=1)
            inside = np.flatnonzero((fraction > 0) & (fraction < 1)
                                    & (distance < tolerance_m))
            boundary.append(int(a))
            boundary.extend(inside[np.argsort(fraction[inside])].tolist())
        if len(boundary) == 3:
            repaired.append(face.tolist())
        else:
            split += 1
            center = len(points)
            points.append(vertices[face].mean(axis=0).tolist())
            repaired.extend([center, a, b] for a, b in zip(boundary, boundary[1:] + boundary[:1]))
    vertices = np.asarray(points)
    faces = np.asarray(repaired, dtype=np.int32)
    directed = Counter((int(a), int(b)) for face in faces for a, b in zip(face, np.roll(face, -1)))
    undirected = Counter(tuple(sorted(edge)) for edge in directed.elements())
    report = {
        "source_triangles": len(triangles), "repaired_triangles": len(faces),
        "split_triangles": split, "vertices": len(vertices),
        "edge_multiplicity": dict(Counter(undirected.values())),
        "consistently_oriented_closed_surface": all(
            multiplicity == 1 and directed[(b, a)] == 1
            for (a, b), multiplicity in directed.items()),
        "maximum_weld_rounding_m": 5e-13,
    }
    return vertices, faces, report


def decompose(source: Path, output: Path, *, error_m: float = .00005,
              seed: int = 20261213) -> dict:
    import coacd

    if output.exists():
        raise FileExistsError(f"Variant already exists: {output}")
    if not np.isfinite(error_m) or error_m <= 0:
        raise ValueError("Decomposition error must be positive and finite")
    root = ET.parse(source).getroot()
    asset = root.find("asset")
    body = root.find("worldbody/body")
    if asset is None or body is None:
        raise ValueError("Expected a single catalog part template")
    visual = [geom for geom in body.findall("geom")
              if geom.get("contype") == "0" and geom.get("conaffinity") == "0"]
    if len(visual) != 1:
        raise ValueError("Expected exactly one inline visual mesh")
    mesh = asset.find(f"mesh[@name='{visual[0].get('mesh')}']")
    if mesh is None or mesh.get("file"):
        raise ValueError("Expected inline visual geometry")
    vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
    faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
    vertices, faces, topology = repair_t_junctions(vertices[faces])
    preprocess = "off" if topology["consistently_oriented_closed_surface"] else "on"
    started = time.perf_counter()
    hulls = coacd.run_coacd(
        coacd.Mesh(vertices, faces), threshold=error_m, real_metric=True,
        preprocess_mode=preprocess, preprocess_resolution=200, seed=seed, max_convex_hull=-1,
        resolution=10000, mcts_iterations=150, merge=True)
    elapsed = time.perf_counter() - started
    if not hulls:
        raise ValueError("CoACD produced no solid hulls")
    before, volumes = replace_collision_geometry(root, [hull[0] for hull in hulls])
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    output.mkdir(parents=True, exist_ok=False)
    ET.ElementTree(root).write(output / "part.xml", encoding="unicode")
    receipt = {
        "status": "experimental-not-production", "method": "coacd-solid-v1",
        "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "coacd_version": importlib.metadata.version("coacd"), "error_m": error_m,
        "error_semantics": "CoACD sampled concavity threshold, not a certified maximum surface error",
        "seed": seed, "preprocess": preprocess, "preprocess_resolution": 200,
        "topology": topology, "decomposition_wall_seconds": elapsed,
        "collision_geoms_before": before, "collision_geoms_after": len(hulls),
        "hull_volumes_m3": volumes, "mass_kg": float(model.body_mass[1]),
        "inertia": "original explicit inertial retained",
        "limitations": ["Cavity and seating fidelity require independent checks",
                        "Sampled concavity threshold does not guarantee no void filling",
                        "Non-manifold inputs require voxel manifold reconstruction"],
    }
    (output / "decomposition.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--error-mm", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    print(json.dumps(decompose(args.source, args.output, error_m=args.error_mm / 1000,
                               seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
