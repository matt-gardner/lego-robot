"""Versioned, fail-closed Rust catalog staging. Never publishes canonical data.

MJCF is decoded as an asset container only; no MuJoCo dynamics are used.
All geometry is SI, right-handed Z-up, with scalar-first quaternions.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

SCHEMA = "rust-catalog-part-v1"
FRAME = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
LDU = .0004
IDENTITY = {"xyz": [0., 0., 0.], "quat": [1., 0., 0., 0.]}
DEFAULT_PARTS = ("3020", "3062b", "3068b", "3039", "32523", "4070")


class UnsupportedPart(ValueError):
    """The converter cannot defend this representation; never hull the whole part."""


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def within(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise UnsupportedPart(f"path escapes source root: {relative}")
    return result


def rotation(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-8:
        raise UnsupportedPart("quaternion must be finite unit wxyz")
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def vector(text, length, default=None):
    value = np.asarray(default if text is None else [float(x) for x in text.split()])
    if value.shape != (length,) or not np.isfinite(value).all():
        raise UnsupportedPart(f"expected {length} finite numbers")
    return value


def decode_solids(path):
    """Strictly decode our inline decomposed-solid MJCF subset, applying poses.

    Reject unknown transforms/defaults rather than guessing MJCF semantics. The
    visual mesh is the source triangulation, NOT a single collision hull.
    """
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    if compiler is None or compiler.get("angle") != "radian":
        raise UnsupportedPart("explicit compiler angle=radian required")
    if root.find("default") is not None or root.find("include") is not None:
        raise UnsupportedPart("MJCF defaults/includes require explicit decoding")
    bodies = root.findall("worldbody/body")
    if len(bodies) != 1 or bodies[0].find("body") is not None:
        raise UnsupportedPart("requires exactly one unnested body")
    body = bodies[0]
    if set(body.attrib) - {"name"}:
        raise UnsupportedPart("nonidentity body frame unsupported")
    assets = {m.get("name"): m for m in root.findall("asset/mesh")}
    shapes, source = [], []
    for geom in body.findall("geom"):
        if set(geom.attrib) & {"euler", "axisangle", "xyaxes", "zaxis", "fromto", "class"}:
            raise UnsupportedPart("unsupported MJCF geom orientation/default")
        if geom.get("type", "mesh") != "mesh":
            raise UnsupportedPart("expected inline decomposed convex meshes")
        mesh = assets.get(geom.get("mesh"))
        if mesh is None or set(mesh.attrib) - {"name", "vertex", "face"}:
            raise UnsupportedPart("external/scaled/transformed mesh asset unsupported")
        points = np.fromstring(mesh.get("vertex", ""), sep=" ")
        if points.size % 3 or not points.size or not np.isfinite(points).all():
            raise UnsupportedPart("invalid inline vertices")
        points = points.reshape(-1, 3)
        center = vector(geom.get("pos"), 3, [0., 0., 0.])
        quat = vector(geom.get("quat"), 4, [1., 0., 0., 0.])
        rot = rotation(quat)
        visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
        if visual:
            if mesh.get("face"):
                faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
                triangles = points[faces]
            else:
                if len(points) % 3:
                    raise UnsupportedPart("visual mesh is not an explicit triangle soup")
                triangles = points.reshape(-1, 3, 3)
            source.extend(triangles @ rot.T + center)
            continue
        if not geom.get("name", "").startswith("solid_"):
            raise UnsupportedPart("surface-prism or unknown collision provenance; need decomposed solids")
        if len(points) < 4:
            raise UnsupportedPart("degenerate convex cell")
        hull = ConvexHull(points)
        if hull.volume <= 1e-18:
            raise UnsupportedPart("zero-volume convex cell")
        # Only exact axis-aligned eight-corner boxes are promoted. Never infer a
        # native circle/tube from polygonal facets or a cylinder surface alone.
        points = np.unique(points[hull.vertices], axis=0)
        low, high = points.min(0), points.max(0)
        corners = np.array(list(itertools.product(*zip(low, high))))
        is_box = len(points) == 8 and all(np.any(np.all(points == p, axis=1)) for p in corners)
        if is_box:
            shapes.append({"kind": "box", "half_extents_m": ((high-low)/2).tolist(),
                           "pose": {"xyz": (center + rot @ ((low+high)/2)).tolist(), "quat": quat.tolist()}})
        else:
            shapes.append({"kind": "convex_hull", "vertices_m": points.tolist(),
                           "pose": {"xyz": center.tolist(), "quat": quat.tolist()}})
    inertial = body.find("inertial")
    if not shapes or not source or inertial is None:
        raise UnsupportedPart("collision solids, visual triangles and explicit inertia required")
    if set(inertial.attrib) - {"pos", "quat", "mass", "diaginertia"}:
        raise UnsupportedPart("unsupported inertial representation")
    mass = float(inertial.get("mass", "nan"))
    diagonal = vector(inertial.get("diaginertia"), 3)
    if not math.isfinite(mass) or mass <= 0 or np.any(diagonal <= 0):
        raise UnsupportedPart("positive mass and principal inertia required")
    return shapes, np.asarray(source), {
        "mass_kg": mass, "center_of_mass_m": vector(inertial.get("pos"), 3, [0., 0., 0.]).tolist(),
        "principal_axes_wxyz": vector(inertial.get("quat"), 4, [1., 0., 0., 0.]).tolist(),
        "diagonal_kg_m2": diagonal.tolist(), "model": "historical_bounding_box_approximation"}


def shape_from_hull(points):
    """Promote only an exact eight-corner axis-aligned cell, not a bbox fit."""
    points = np.unique(np.asarray(points), axis=0)
    points = points[ConvexHull(points).vertices]
    low, high = points.min(0), points.max(0)
    corners = np.array(list(itertools.product(*zip(low, high))))
    if len(points) == 8 and all(np.any(np.all(points == p, axis=1)) for p in corners):
        return {"kind": "box", "half_extents_m": ((high-low)/2).tolist(),
                "pose": {"xyz": ((high+low)/2).tolist(), "quat": [1., 0., 0., 0.]}}
    return {"kind": "convex_hull", "vertices_m": points.tolist(), "pose": dict(IDENTITY)}


def shape_points(shape):
    kind = shape["kind"]
    allowed = {"convex_hull": {"kind", "vertices_m", "pose"},
               "box": {"kind", "half_extents_m", "pose"}}
    if kind not in allowed or set(shape) != allowed[kind]:
        raise UnsupportedPart(f"unsupported shape kind/fields: {kind}")
    if set(shape["pose"]) != {"xyz", "quat"}:
        raise UnsupportedPart("unknown pose fields")
    center = np.asarray(shape["pose"]["xyz"], dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise UnsupportedPart("invalid shape translation")
    if kind == "convex_hull":
        points = np.asarray(shape["vertices_m"], dtype=float)
    elif kind == "box":
        half = np.asarray(shape["half_extents_m"], dtype=float)
        if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
            raise UnsupportedPart("invalid box half extents")
        points = np.array(list(itertools.product((-1., 1.), repeat=3))) * half
    else:
        raise UnsupportedPart(f"no conservative vertex conversion for {kind}")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise UnsupportedPart("invalid hull vertices")
    try:
        if ConvexHull(points).volume <= 1e-18:
            raise UnsupportedPart("degenerate convex hull")
    except Exception as error:
        raise UnsupportedPart("degenerate convex hull") from error
    return points @ rotation(shape["pose"]["quat"]).T + center


def provenance_tree(catalog_root, entry):
    """Record every LDraw dependency and each local affine reference occurrence.

    Mirrors, BFC INVERTNEXT and source colours are provenance, not interpreted
    as universal CSG subtraction. Source units remain LDU in this graph.
    """
    root = Path(catalog_root)
    library = root / "source/ldraw"
    dependencies, references = {}, []
    expected = {p["path"]: p["sha256"] for p in entry.get("source_dependencies", [])}
    expected[entry["source"]["path"]] = entry["source"]["sha256"]

    def visit(path, chain):
        rel = str(path.relative_to(root))
        if rel in chain:
            raise UnsupportedPart(f"cyclic LDraw dependency {rel}")
        if rel in dependencies:
            return
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if rel in expected and checksum != expected[rel]:
            raise UnsupportedPart(f"source hash mismatch {rel}")
        lines = raw.decode("utf-8-sig").splitlines()
        dependencies[rel] = {"path": rel, "sha256": checksum,
            "credits": [line for line in lines if line.startswith(("0 Author:", "0 !LICENSE"))]}
        invert = False
        for number, line in enumerate(lines, 1):
            fields = line.split()
            if fields[:3] == ["0", "BFC", "INVERTNEXT"]:
                invert = True
            elif fields[:1] == ["1"]:
                if len(fields) < 15:
                    raise UnsupportedPart(f"malformed LDraw reference {rel}:{number}")
                name = " ".join(fields[14:]).replace("\\", "/").lower()
                candidates = [within(library, f"{folder}/{name}") for folder in ("parts", "p")]
                target = next((p for p in candidates if p.is_file()), None)
                if target is None:
                    raise UnsupportedPart(f"missing LDraw dependency {name}")
                values = vector(" ".join(fields[2:14]), 12)
                references.append({"parent": rel, "line": number, "child": str(target.relative_to(root)),
                    "color": fields[1], "translation_ldu": values[:3].tolist(),
                    "matrix": values[3:].reshape(3, 3).tolist(), "bfc_invertnext": invert})
                visit(target, (*chain, rel))
                invert = False
    visit(within(root, entry["source"]["path"]), ())
    return {"dependencies": list(dependencies.values()), "references": references,
            "reference_units": "LDU; compose parent @ local then apply frame and metres_per_ldu"}


def section_comparison(triangles, hulls, *, maximum_samples):
    """Use only interval-interior planes, never source vertex levels.

    Previous section tooling mixed a linspace (which may hit coplanar faces)
    with interior samples. Record sub-weld intervals explicitly rather than
    interpreting a plane through vertices as a material/empty mismatch.
    """
    from so101.layered_collision import section_polygons
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union
    levels = np.unique(triangles[:, :, 2])
    intervals = [(float(a), float(b)) for a, b in zip(levels[:-1], levels[1:]) if b-a > 2e-7]
    excluded = [(float(a), float(b)) for a, b in zip(levels[:-1], levels[1:]) if b-a <= 2e-7]
    heights = np.array([a+(b-a)*f for a, b in intervals for f in (.2113248654, .5, .7886751346)])
    if len(heights) > maximum_samples:
        heights = heights[np.linspace(0, len(heights)-1, maximum_samples, dtype=int)]
    surfaces = []
    for points in hulls:
        hull = ConvexHull(points)
        faces = hull.simplices
        edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
        surfaces.append((points, points[edges[:, 0]], points[edges[:, 1]], points[:, 2].min(), points[:, 2].max()))
    rows, ambiguous = [], []
    for height in heights:
        try:
            reference = unary_union(section_polygons(triangles, float(height)))
        except ValueError as error:
            ambiguous.append({"height_m": float(height), "reason": str(error)})
            continue
        polygons = []
        for points, a, b, low, high in surfaces:
            if not low <= height <= high:
                continue
            active = (a[:, 2]-height)*(b[:, 2]-height) < 0
            intersections = a[active] + (b[active]-a[active])*((height-a[active, 2])/(b[active, 2]-a[active, 2]))[:, None]
            vertices = np.concatenate((intersections, points[abs(points[:, 2]-height) < 1e-12]))
            if len(vertices) >= 3:
                polygon = MultiPoint(vertices[:, :2]).convex_hull
                if polygon.area > 0:
                    polygons.append(polygon)
        actual = unary_union(polygons)
        source_holes = sum(len(p.interiors) for p in getattr(reference, "geoms", [reference]))
        solid_holes = sum(len(p.interiors) for p in getattr(actual, "geoms", [actual]))
        rows.append({"height_m": float(height),
            "boundary_error_m": None if actual.is_empty or reference.is_empty else float(actual.boundary.hausdorff_distance(reference.boundary)),
            "added_material_m2": float(actual.difference(reference).area),
            "missing_material_m2": float(reference.difference(actual).area),
            "source_holes": source_holes, "solid_holes": solid_holes,
            "empty_mismatch": actual.is_empty != reference.is_empty})
    return {"samples": rows, "ambiguous_source_sections": ambiguous,
        "excluded_sub_weld_intervals_m": excluded, "minimum_reference_interval_m": 2e-7,
        "maximum_sampled_boundary_error_m": max((r["boundary_error_m"] or 0 for r in rows), default=0),
        "maximum_sampled_added_material_m2": max((r["added_material_m2"] for r in rows), default=0),
        "maximum_sampled_missing_material_m2": max((r["missing_material_m2"] for r in rows), default=0),
        "hole_count_mismatch_samples": sum(r["source_holes"] != r["solid_holes"] for r in rows),
        "empty_mismatch_samples": sum(r["empty_mismatch"] for r in rows)}


def validate_geometry(shapes, triangles, *, tolerance_m=.00011, maximum_samples=43):
    """Three-axis sampled material/void cross-section checks, not full proof."""
    if maximum_samples < 3 or not math.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("positive tolerance and at least three samples required")
    hulls = [shape_points(s) for s in shapes]
    bounds = np.array([np.vstack(hulls).min(0), np.vstack(hulls).max(0)])
    source_bounds = np.array([triangles.reshape(-1, 3).min(0), triangles.reshape(-1, 3).max(0)])
    if np.max(abs(bounds - source_bounds)) > tolerance_m:
        raise UnsupportedPart("solid/source bounds disagree (units/frame or missing geometry)")
    reports = {}
    failures = []
    for axis, permutation in enumerate(((1, 2, 0), (2, 0, 1), (0, 1, 2))):
        report = section_comparison(triangles[:, :, permutation], [h[:, permutation] for h in hulls],
                                    maximum_samples=maximum_samples)
        reports["XYZ"[axis]] = report
        if not report["samples"]:
            failures.append(f"{'XYZ'[axis]} no valid reference sections")
        if report["maximum_sampled_boundary_error_m"] > tolerance_m:
            failures.append(f"{'XYZ'[axis]} boundary error exceeds {tolerance_m} m")
        if report["hole_count_mismatch_samples"]:
            failures.append(f"{'XYZ'[axis]} cavity/hole topology mismatch")
        if report["empty_mismatch_samples"]:
            failures.append(f"{'XYZ'[axis]} empty/material mismatch")
        if report["ambiguous_source_sections"]:
            failures.append(f"{'XYZ'[axis]} ambiguous reference sections")
    return {"status": "passed_sampled" if not failures else "failed", "failures": failures,
            "method": "three_axis_material_sections", "tolerance_m": tolerance_m,
            "maximum_samples_per_axis": maximum_samples, "bounds_m": bounds.tolist(),
            "axes": reports, "limitations": ["Sampled sections are not a Hausdorff or topology proof",
                "Sub-0.2um reference intervals excluded: source section weld resolution is 0.1um",
                "No stud clutch, graspability, high-energy impact or interlocking qualification"]}


def validate_manifest(part):
    if part.get("schema") != SCHEMA or part.get("units") != {"length": "m", "mass": "kg", "inertia": "kg*m^2"}:
        raise UnsupportedPart("unknown schema or wrong units")
    frame = part["frame"]
    if frame != {"up": "+Z", "handedness": "right", "ldraw_to_body": FRAME, "metres_per_ldu": LDU}:
        raise UnsupportedPart("wrong LDraw/body frame or scale")
    inertial = part["inertial"]
    mass, diagonal = inertial["mass_kg"], np.asarray(inertial["diagonal_kg_m2"])
    rotation(inertial["principal_axes_wxyz"])
    com = np.asarray(inertial["center_of_mass_m"], dtype=float)
    if com.shape != (3,) or not np.isfinite(com).all():
        raise UnsupportedPart("invalid center of mass")
    material = part["material"]
    if (not math.isfinite(material["density_kg_m3"]) or material["density_kg_m3"] <= 0
            or not math.isfinite(material["friction"]) or material["friction"] < 0):
        raise UnsupportedPart("invalid nominal material parameters")
    if not math.isfinite(mass) or mass <= 0 or diagonal.shape != (3,) or not np.isfinite(diagonal).all() or np.any(diagonal <= 0):
        raise UnsupportedPart("invalid mass or inertia")
    if np.any(2*diagonal > diagonal.sum() + 1e-18):
        raise UnsupportedPart("inertia violates triangle inequality")
    if not part["shapes"]:
        raise UnsupportedPart("empty compound")
    points = np.vstack([shape_points(s) for s in part["shapes"]])
    if np.max(abs(points)) > 2. or np.any(np.ptp(points, axis=0) <= 1e-8):
        raise UnsupportedPart("unreasonable SI bounds")
    return points


def convert_part(catalog_root, entry, solid_root, *, maximum_samples=43, reconstruction_slice_m=None):
    part_id = entry["part_id"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", part_id) or part_id in (".", ".."):
        raise UnsupportedPart("invalid part ID")
    solid_root = Path(solid_root)
    source = within(catalog_root, entry.get("mjcf", f"parts/{part_id}/part.xml"))
    if not source.is_file():
        raise UnsupportedPart("canonical XML absent")
    source_hash = digest(source)
    declared_hash = next((asset["sha256"] for asset in entry.get("assets", [])
                          if asset["path"] == entry.get("mjcf")), None)
    if declared_hash != source_hash:
        raise UnsupportedPart("canonical XML does not match catalog asset hash")
    geometry = entry.get("geometry", {})
    if geometry.get("metres_per_ldu") != LDU or geometry.get("frame_ldraw_to_mujoco") != FRAME:
        raise UnsupportedPart("canonical frame/units differ from SI Z-up contract")
    original = ET.parse(source).getroot()
    compiler, body = original.find("compiler"), original.find("worldbody/body")
    if (compiler is None or compiler.get("angle") != "radian" or body is None
            or set(body.attrib) - {"name"} or body.find("body") is not None
            or len(original.findall("worldbody/body")) != 1
            or original.find("default") is not None or original.find("include") is not None):
        raise UnsupportedPart("unsupported canonical frame/default/include layout")
    visual_geom = body.find("geom[@mesh='visual_0']")
    if visual_geom is None or set(visual_geom.attrib) & {"pos", "quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto", "class"}:
        raise UnsupportedPart("canonical visual must be in the retained body frame")
    visual = original.find("asset/mesh[@name='visual_0']")
    if visual is None or set(visual.attrib) - {"name", "vertex", "face"}:
        raise UnsupportedPart("canonical visual must be unscaled inline triangle soup")
    vertices = np.fromstring(visual.get("vertex"), sep=" ").reshape(-1, 3)
    reference = (vertices[np.fromstring(visual.get("face"), sep=" ", dtype=int).reshape(-1, 3)]
                 if visual.get("face") else vertices.reshape(-1, 3, 3))
    if reconstruction_slice_m is not None:
        from so101.layered_collision import solid_layers
        if not math.isfinite(reconstruction_slice_m) or not 1e-6 <= reconstruction_slice_m <= .001:
            raise UnsupportedPart("reconstruction slice must be 1um..1mm")
        # Budgets fail loudly before runaway catalog rebuilds; driver invokes
        # one part per child process with additional memory/wall limits.
        hulls, sections = solid_layers(reference, reconstruction_slice_m,
                                       maximum_solids=10000, maximum_layers=1000)
        shapes = [shape_from_hull(h) for h in hulls]
        node = original.find("worldbody/body/inertial")
        if node is None or set(node.attrib) - {"pos", "quat", "mass", "diaginertia"}:
            raise UnsupportedPart("explicit diagonal canonical inertial required")
        inertial = {"mass_kg": float(node.get("mass")),
            "center_of_mass_m": vector(node.get("pos"), 3, [0., 0., 0.]).tolist(),
            "principal_axes_wxyz": vector(node.get("quat"), 4, [1., 0., 0., 0.]).tolist(),
            "diagonal_kg_m2": vector(node.get("diaginertia"), 3).tolist(),
            "model": "historical_bounding_box_approximation"}
        receipt = {"status": "new_section_reconstruction", "sections": sections}
        method = "new_bounded_section_reconstruction"
        origin = {"reconstruction_module_sha256": digest(__import__("so101.layered_collision", fromlist=["__file__"]).__file__),
                  "maximum_slice_height_m": reconstruction_slice_m, "maximum_solids": 10000, "maximum_layers": 1000}
    else:
        receipt_path = solid_root / "receipts" / f"{part_id}.json"
        if not receipt_path.is_file():
            raise UnsupportedPart("no existing decomposed-solid receipt; surface prisms not promoted")
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("status") not in ("converted-exact", "converted-approximate"):
            raise UnsupportedPart(f"historical solid conversion unsupported: {receipt.get('status')}")
        if source_hash != receipt.get("source_template_sha256"):
            raise UnsupportedPart("source-template hash mismatch")
        candidate = solid_root / "parts" / part_id / "part.xml"
        if not candidate.is_file() or digest(candidate) != receipt.get("model_sha256"):
            raise UnsupportedPart("decomposed solid absent or candidate hash mismatch")
        shapes, triangles, inertial = decode_solids(candidate)
        if triangles.shape != reference.shape or not np.allclose(triangles, reference, rtol=0, atol=1e-12):
            raise UnsupportedPart("candidate visual does not match canonical source")
        for geom in ET.parse(candidate).findall("worldbody/body/geom"):
            if geom.get("name", "").startswith("solid_"):
                friction = vector(geom.get("friction"), 3)
                if not np.allclose(friction, entry["physics"]["friction"], rtol=0, atol=1e-12):
                    raise UnsupportedPart("candidate/canonical contact material mismatch")
        method = "existing_decomposed_solids"
        origin = {"solid_xml_sha256": digest(candidate), "solid_receipt_sha256": digest(receipt_path)}
    physical = entry["physics"]
    part = {"schema": SCHEMA, "schema_version": 1, "part_id": part_id,
        "description": entry["description"], "family": entry.get("family"),
        "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
        "frame": {"up": "+Z", "handedness": "right", "ldraw_to_body": FRAME, "metres_per_ldu": LDU},
        "inertial": inertial, "material": {"density_kg_m3": physical["density_kg_m3"],
            "friction": physical["friction"][0], "measured": False},
        "shapes": shapes, "representation": {"method": method,
            "historical_status": receipt["status"], "whole_part_convex_hull": False,
            "native_arbitrary_tube": False, "shape_counts": dict(Counter(s["kind"] for s in shapes))},
        "provenance": {"source": entry["source"], "authors": entry.get("authors", []),
            "licenses": entry.get("licenses", []), "canonical_xml_sha256": source_hash, **origin,
            "historical_sections": receipt.get("sections") if reconstruction_slice_m is None else None,
            "reconstruction_sections": receipt.get("sections") if reconstruction_slice_m is not None else None,
            **provenance_tree(catalog_root, entry)},
        "validation": {"geometry": validate_geometry(shapes, reference, maximum_samples=maximum_samples),
                       "rust_dynamics": {"status": "not_run"}}}
    validate_manifest(part)
    if digest(source) != source_hash:
        raise RuntimeError("canonical XML changed during conversion")
    return part


def inventory(catalog_path, solid_root):
    catalog_path = Path(catalog_path)
    raw_hash = digest(catalog_path)
    catalog = json.loads(catalog_path.read_text())
    rows, seen = [], set()
    for entry in catalog["parts"]:
        part_id = entry["part_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", part_id) or part_id in (".", ".."):
            raise UnsupportedPart("invalid part ID")
        if part_id in seen:
            raise UnsupportedPart(f"duplicate catalog part ID {part_id}")
        seen.add(part_id)
        declared = entry.get("mjcf")
        exists = bool(declared and within(catalog_path.parent, declared).is_file())
        receipt = Path(solid_root) / "receipts" / f"{part_id}.json"
        status = json.loads(receipt.read_text()).get("status") if receipt.is_file() else None
        candidate = Path(solid_root) / "parts" / part_id / "part.xml"
        eligible = exists and status in ("converted-exact", "converted-approximate") and candidate.is_file()
        reason = ("eligible_existing_solid_candidate" if eligible else
                  "declared_xml_missing_on_mount" if declared and not exists else
                  "no_canonical_xml_declared" if not declared else
                  "no_existing_decomposed_solid_candidate")
        rows.append({"part_id": part_id, "family": entry.get("family"),
            "historical_status": entry["status"], "current_representation": entry.get("geometry", {}).get("collision_method", "source_only"),
            "canonical_xml": declared, "canonical_xml_present": exists,
            "historical_solid_status": status, "eligible": eligible,
            "migration_status": "pending" if eligible else "unsupported", "reason": reason})
    if digest(catalog_path) != raw_hash:
        raise RuntimeError("canonical manifest changed during inventory")
    return {"schema": "rust-catalog-coverage-v1", "source_catalog": str(catalog_path),
        "source_catalog_sha256": raw_hash, "denominator": len(rows),
        "historical_status_counts": dict(Counter(r["historical_status"] for r in rows)),
        "current_representation_counts": dict(Counter(r["current_representation"] for r in rows)),
        "canonical_xml_present": sum(r["canonical_xml_present"] for r in rows),
        "canonical_xml_declared": sum(r["canonical_xml"] is not None for r in rows),
        "eligible_existing_candidates": sum(r["eligible"] for r in rows),
        "parts": rows}, {p["part_id"]: p for p in catalog["parts"]}


@contextmanager
def staging_lock(output):
    import fcntl
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".migration.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def render_preview(part, output):
    """CPU-only collision surface preview; not a photoreal material claim."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    hulls = [shape_points(s) * 1000 for s in part["shapes"]]
    figure = plt.figure(figsize=(12, 6))
    low, high = np.vstack(hulls).min(0), np.vstack(hulls).max(0)
    for i, elevation in enumerate((30, -30), 1):
        axis = figure.add_subplot(1, 2, i, projection="3d")
        # Bounded deterministic preview, all cells shown. Facets are collision
        # solids, not a whole-part convex visualization hiding the cavity.
        for index, points in enumerate(hulls):
            faces = ConvexHull(points).simplices
            color = plt.get_cmap("tab20")(index % 20)
            axis.add_collection3d(Poly3DCollection(points[faces], facecolor=color, edgecolor="none", alpha=.85))
        for label, setter, a, b in zip("XYZ", (axis.set_xlim, axis.set_ylim, axis.set_zlim), low, high):
            setter(a, b)
        axis.set(xlabel="X / mm", ylabel="Y / mm", zlabel="Z / mm")
        axis.set_box_aspect(high-low)
        axis.view_init(elev=elevation, azim=-55)
    figure.suptitle(f"{part['part_id']} — {len(hulls)} collision cells; {part['validation']['geometry']['status']}")
    figure.savefig(output, dpi=120)
    plt.close(figure)
    os.chmod(output, 0o644)


def rust_drop_check(part, *, duration_s=3., initial_gap_m=.004):
    """Real Rust import and upright low-energy tabletop drop; no mj_step.

    This is deliberately separate from geometry admission and NOT an overall
    physics/clutch qualification. The loader must honor explicit SI inertial
    properties; the old homogeneous World(solids) benchmark is not substituted.
    """
    import legophys
    import legophys._native
    validate_manifest(part)
    if part["validation"]["geometry"]["status"] != "passed_sampled":
        raise UnsupportedPart("refuse dynamics admission after failed geometry validation")
    if not math.isfinite(duration_s) or duration_s < 2. or not 0 < initial_gap_m <= .01:
        raise ValueError("duration >= 2s and initial gap in (0,10mm] required")
    points = np.vstack([shape_points(s) for s in part["shapes"]])
    tabletop = -.003
    start = [0., 0., tabletop-float(points[:, 2].min())+initial_gap_m]
    world = legophys.World.from_catalog_part(json.dumps(part, allow_nan=False), xyz=start, wxyz=[1., 0., 0., 0.])
    properties = world.body_mass_properties()
    if len(properties) != 1:
        raise RuntimeError("Rust loader did not create exactly one dynamic body")
    actual = properties[0]
    expected = part["inertial"]
    r = rotation(expected["principal_axes_wxyz"])
    tensor = r @ np.diag(expected["diagonal_kg_m2"]) @ r.T
    if (not math.isclose(actual["mass_kg"], expected["mass_kg"], rel_tol=1e-10)
        or not np.allclose(actual["center_of_mass_m"], expected["center_of_mass_m"], rtol=0, atol=1e-12)
        or not np.allclose(actual["tensor_kg_m2"], tensor, rtol=1e-9, atol=1e-18)):
        raise RuntimeError("Rust importer did not honor manifest mass/COM/inertia")
    world.configure_settlement(1., max_motion_m=1e-4)
    steps = math.ceil(duration_s/.002)
    peak = 0.
    for first in range(0, steps, 25):
        peak = max(peak, float(world.step(min(25, steps-first))))
    final = np.asarray(world.poses()[0])
    settlement = world.settlement(criterion="path")
    world_points = points @ rotation(final[3:]).T + final[:3]
    gap = float(world_points[:, 2].min()-tabletop)
    finite = bool(np.isfinite(final).all() and settlement["finite"])
    supported = finite and abs(gap) <= 1e-4
    settled = bool(settlement["settled"])
    return {"engine": "legophys", "engine_version": legophys.__version__,
        "engine_binary_sha256": digest(legophys._native.__file__),
        "import_status": "passed", "finite": finite,
        "drop_status": "passed" if supported and settled else "failed",
        "mass_inertia_import_status": "passed", "body_mass_properties": properties,
        "tabletop_z_m": tabletop, "initial_gap_m": initial_gap_m, "initial_xyz_m": start,
        "duration_s": steps*.002, "dt_s": .002, "steps": steps,
        "final_pose_xyzwxyz": final.tolist(), "terminal_table_gap_m": gap,
        "table_support_error_m": abs(gap), "settled": settled, "settlement": settlement,
        "peak_solver_penetration_m": peak,
        "limitations": ["One upright 4mm-gap default drop only, not comprehensive physical qualification",
            "Peak solver penetration is transient, not terminal overlap",
            "No clutch, arbitrary interlock, mixed-pile or hardware calibration claim"]}
