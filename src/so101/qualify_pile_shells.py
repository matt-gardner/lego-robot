"""Re-run the catalog's three 4-mm drops on selected saved-pile part templates."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from so101.lego_parts_catalog import qualify


def qualify_bodies(xml: Path, names: list[str]) -> dict:
    source = ET.parse(xml).getroot()
    meshes = {mesh.get("name"): mesh for mesh in source.findall("asset/mesh")}
    results = {}
    with TemporaryDirectory(prefix="qualify-pile-shells-") as directory:
        release = Path(directory)
        for name in names:
            original = source.find(f".//body[@name='{name}']")
            if original is None:
                raise ValueError(f"Unknown part body: {name}")
            body = copy.deepcopy(original)
            body.set("pos", "0 0 0")
            body.set("quat", "1 0 0 0")
            root = ET.Element("mujoco")
            ET.SubElement(root, "compiler", angle="radian")
            assets = ET.SubElement(root, "asset")
            visual, half_thicknesses = [], []
            for geom in body.findall("geom"):
                mesh_name = geom.get("mesh")
                if mesh_name is None:
                    raise ValueError("Expected mesh-only catalog body")
                mesh = meshes[mesh_name]
                if "file" in mesh.attrib:
                    raise ValueError("Expected inline catalog part mesh")
                assets.append(copy.deepcopy(mesh))
                vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
                if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                    visual.extend(vertices)
                elif len(vertices) % 2 == 0:
                    half = len(vertices) // 2
                    half_thicknesses.extend(np.linalg.norm(
                        vertices[:half] - vertices[half:], axis=1) / 2)
            if not visual:
                raise ValueError("No visual bounds for part qualification")
            if not half_thicknesses:
                raise ValueError("No source prism thickness for part qualification")
            ET.SubElement(root, "worldbody").append(body)
            path = release / f"{name}.xml"
            ET.ElementTree(root).write(path, encoding="unicode")
            points = np.asarray(visual)
            entry = {"part_id": name, "mjcf": path.name,
                     "geometry": {"bounds_m": [points.min(axis=0).tolist(),
                                               points.max(axis=0).tolist()]}}
            try:
                receipt = qualify(release, entry)
                # The catalog helper's fixed geometry description assumes its own 20um converter.
                receipt["cavity_fidelity"] = {
                    "status": "not evaluated by drop qualification",
                    "source_shell_half_thickness_m": [float(min(half_thicknesses)),
                                                     float(max(half_thicknesses))],
                    "whole_part_convex_hull": False,
                }
                results[name] = {"status": "qualified", "receipt": receipt}
            except ValueError as error:
                # Qualification rejection is evidence, not an accepted template.
                results[name] = {"status": "rejected", "reason": str(error)}
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--body", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; use a new versioned path")
    result = qualify_bodies(args.xml, args.body)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump({"source": str(args.xml.resolve()), "bodies": result}, stream, indent=2)


if __name__ == "__main__":
    main()
