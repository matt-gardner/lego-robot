"""Compact experimental solid cells without changing production catalogs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from so101.solid_collision import replace_collision_geometry


def mesh_hulls(root: ET.Element) -> list[np.ndarray]:
    assets = {mesh.get("name"): mesh for mesh in root.findall("asset/mesh")}
    hulls = []
    for geom in root.findall("worldbody/body/geom"):
        if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
            continue
        mesh = assets[geom.get("mesh")]
        if mesh.get("file") or mesh.get("scale"):
            raise ValueError("Expected unscaled inline experimental solid meshes")
        hulls.append(np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3))
    if not hulls:
        raise ValueError("No solid cells found")
    return hulls


def merge_columns(hulls: list[np.ndarray], axis: int = 2) -> list[np.ndarray]:
    if axis not in (0, 1, 2):
        raise ValueError("Extrusion axis must be X, Y or Z")
    plane = [index for index in range(3) if index != axis]
    groups = defaultdict(list)
    for points in hulls:
        low, high = float(points[:, axis].min()), float(points[:, axis].max())
        if np.any(np.minimum(abs(points[:, axis] - low), abs(points[:, axis] - high)) > 1e-12):
            raise ValueError("Column merging requires prismatic input cells")
        footprint = np.unique(points[:, plane], axis=0)
        footprint = footprint[ConvexHull(footprint).vertices]
        footprint = footprint[np.lexsort((footprint[:, 1], footprint[:, 0]))]
        groups[tuple(np.round(footprint, 12).flat)].append((low, high, footprint))
    merged = []
    for intervals in groups.values():
        runs = []
        for low, high, footprint in sorted(intervals, key=lambda row: row[:2]):
            if runs and abs(low - runs[-1][1]) <= 1e-12:
                runs[-1][1] = high
            else:
                runs.append([low, high, footprint])
        for low, high, footprint in runs:
            points = np.zeros((2 * len(footprint), 3))
            points[:, plane] = np.tile(footprint, (2, 1))
            points[:, axis] = np.repeat([low, high], len(footprint))
            merged.append(points)
    before = sum(ConvexHull(points).volume for points in hulls)
    after = sum(ConvexHull(points).volume for points in merged)
    if abs(after - before) > max(1e-18, before * 1e-8):
        raise ValueError("Cross-slab merging changes solid volume")
    return merged


def compact_columns(source: Path, output: Path, *, axis: int = 2) -> dict:
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    root = ET.parse(source).getroot()
    hulls = mesh_hulls(root)
    merged = merge_columns(hulls, axis)
    before, volumes = replace_collision_geometry(root, merged)
    mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    receipt = {
        "method": "exact-column-merge-v1", "status": "experimental-not-production",
        "source": str(source.resolve()), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "axis": "XYZ"[axis], "solids_before": before, "solids_after": len(merged),
        "volume_before_m3": sum(ConvexHull(points).volume for points in hulls),
        "volume_after_m3": sum(volumes),
        "coordinate_match_tolerance_m": 1e-12,
        "limitation": "Exact constant columns only; changing/sloped cross-sections cannot merge without added volume",
        "wall_seconds": time.monotonic() - started,
    }
    output.mkdir(parents=True)
    ET.ElementTree(root).write(output / "part.xml", encoding="unicode")
    (output / "compaction.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--axis", choices=("X", "Y", "Z"), default="Z")
    args = parser.parse_args()
    print(json.dumps(compact_columns(args.source, args.output, axis="XYZ".index(args.axis)), indent=2))


if __name__ == "__main__":
    main()
