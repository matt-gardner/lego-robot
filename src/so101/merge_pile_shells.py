"""Build a separate saved-pile model with cavity-preserving convex planar shells."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from so101.coplanar_collision import merge_coplanar_triangles


def copy_geom_pose(original: mujoco.MjModel, source: int,
                   model: mujoco.MjModel, target: int) -> None:
    if model.geom_type[target] != mujoco.mjtGeom.mjGEOM_MESH:
        model.geom_pos[target] = original.geom_pos[source]
        model.geom_quat[target] = original.geom_quat[source]
        return
    old_mesh = int(original.geom_dataid[source])
    new_mesh = int(model.geom_dataid[target])
    inverse = original.mesh_quat[old_mesh].copy()
    inverse[1:] *= -1
    authored = np.empty(4)
    mujoco.mju_mulQuat(authored, original.geom_quat[source], inverse)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, authored)
    # Compilers may choose different principal-axis frames for symmetric meshes.
    # Transfer the authored pose, not the old compiler's mesh-local frame.
    mujoco.mju_mulQuat(model.geom_quat[target], authored, model.mesh_quat[new_mesh])
    model.geom_pos[target] = original.geom_pos[source] + rotation.reshape(3, 3) @ (
        model.mesh_pos[new_mesh] - original.mesh_pos[old_mesh])


def merge_shells(root: ET.Element, *, merge: bool = True,
                 half_thickness_m: float | None = None,
                 only_bodies: tuple[str, ...] = ()) -> dict:
    if half_thickness_m is not None and (
            not np.isfinite(half_thickness_m) or half_thickness_m <= 0):
        raise ValueError("Shell half thickness must be positive and finite")
    assets = root.find("asset")
    if assets is None:
        raise ValueError("Model has no assets")
    meshes = {m.get("name"): m for m in assets.findall("mesh")}
    before = after = 0
    cache, replacements, new_names = {}, {}, {}
    for body in root.findall(".//body"):
        if only_bodies and body.get("name") not in only_bodies:
            continue
        candidates, triangles, thicknesses = [], [], []
        for geom in body.findall("geom"):
            mesh = meshes.get(geom.get("mesh"))
            if mesh is None or "collision_" not in geom.get("mesh", ""):
                continue
            vertices = np.fromstring(mesh.get("vertex", ""), sep=" ")
            if vertices.size != 18:
                raise ValueError("Expected six-vertex triangle shell")
            vertices = vertices.reshape(6, 3)
            triangles.append((vertices[:3] + vertices[3:]) / 2)
            thicknesses.extend(np.linalg.norm(vertices[:3] - vertices[3:], axis=1))
            candidates.append((geom, mesh))
        if not candidates:
            continue
        attributes = [{k: v for k, v in g.attrib.items() if k not in {"mesh", "name"}}
                      for g, _ in candidates]
        if any(a != attributes[0] for a in attributes[1:]):
            raise ValueError("Shell geoms have different contact properties")
        if not np.allclose(thicknesses, thicknesses[0], rtol=0, atol=1e-12):
            raise ValueError("Shell thickness differs")
        array = np.asarray(triangles)
        key = hashlib.sha256(array.tobytes()).hexdigest()
        if key not in cache:
            cache[key] = merge_coplanar_triangles(array) if merge else list(array)
        polygons = cache[key]
        before += len(candidates)
        after += len(polygons)
        for geom, mesh in candidates:
            replacements[geom.get("name")] = body.get("name")
            body.remove(geom)
            assets.remove(mesh)
        new_names[body.get("name")] = []
        for index, polygon in enumerate(polygons):
            # A merged polygon can start with collinear vertices.
            cross = np.cross(polygon[1:] - polygon[0],
                             np.roll(polygon, -1, axis=0)[1:] - polygon[0])
            normal = cross[np.argmax(np.linalg.norm(cross, axis=1))]
            normal /= np.linalg.norm(normal)
            offset = normal * (thicknesses[0] / 2 if half_thickness_m is None
                               else half_thickness_m)
            vertices = np.concatenate((polygon + offset, polygon - offset))
            name = body.get("name") + f"__planar_shell_{index}"
            new_names[body.get("name")].append(name)
            ET.SubElement(assets, "mesh", name=name,
                          vertex=" ".join(f"{x:.12g}" for x in vertices.flat))
            ET.SubElement(body, "geom", **attributes[0], name=name, mesh=name)
    if not before:
        raise ValueError("No triangle shells found")
    contact = root.find("contact")
    if contact is not None:
        seen = set()
        for pair in list(contact):
            fields = [key for key in ("geom1", "geom2") if pair.get(key) in replacements]
            if not fields:
                continue
            if pair.tag != "pair" or len(fields) != 1:
                raise ValueError("Only shell-to-static explicit contact pairs are supported")
            field = fields[0]
            body_name = replacements[pair.get(field)]
            attributes = {key: value for key, value in pair.attrib.items() if key != field}
            signature = (field, body_name, tuple(sorted(attributes.items())))
            contact.remove(pair)
            if signature in seen:
                continue
            seen.add(signature)
            for name in new_names[body_name]:
                ET.SubElement(contact, "pair", **attributes, **{field: name})
    return {"method": "convex-coplanar-shell-v1" if merge else "triangle-shell-v1",
            "shell_geoms_before": before, "shell_geoms_after": after,
            "half_thickness_m": half_thickness_m,
            "only_bodies": list(only_bodies),
            "cavities": "unchanged geometric union" if half_thickness_m is None
            else "surface expanded; cavity clearance reduced"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pile", type=Path)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--half-thickness-mm", type=float)
    parser.add_argument("--only-body", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; use a new versioned directory")
    root = ET.parse(args.pile / "model.xml").getroot()
    root.find("compiler").set("meshdir", str(args.asset_root.resolve()))
    receipt = merge_shells(root, merge=not args.no_merge,
                           half_thickness_m=None if args.half_thickness_mm is None
                           else args.half_thickness_mm / 1000,
                           only_bodies=tuple(args.only_body))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    original = mujoco.MjModel.from_binary_path(str(args.pile / "model.mjb"))
    if (model.nq, model.nv, model.nu, model.na) != (
            original.nq, original.nv, original.nu, original.na):
        raise ValueError("Merged model changed state dimensions")
    for body in range(1, model.nbody):
        source = original.body(model.body(body).name).id
        for name in ("body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos",
                     "body_iquat", "body_gravcomp"):
            getattr(model, name)[body] = getattr(original, name)[source]
    unnamed = iter(g for g in range(original.ngeom) if not original.geom(g).name)
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if "__planar_shell_" in name:
            continue
        source = original.geom(name).id if name else next(unnamed)
        copy_geom_pose(original, source, model, geom)
        for field in ("geom_contype", "geom_conaffinity",
                      "geom_friction", "geom_solref", "geom_solimp"):
            getattr(model, field)[geom] = getattr(original, field)[source]
    mujoco.mj_setConst(model, mujoco.MjData(model))
    args.output.mkdir(parents=True, exist_ok=False)
    ET.ElementTree(root).write(args.output / "model.xml", encoding="unicode")
    mujoco.mj_saveModel(model, str(args.output / "model.mjb"))
    receipt["source_model_sha256"] = hashlib.sha256((args.pile / "model.mjb").read_bytes()).hexdigest()
    (args.output / "merge.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
