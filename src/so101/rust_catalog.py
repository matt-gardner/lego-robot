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


def convert_part(catalog_root, entry, solid_root, *, maximum_samples=43, reconstruction_slice_m=None,
                 source_primitive_material=False):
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
    if source_primitive_material and part_id in CONSTRUCTIVE_ROOTS:
        constructive = source_primitive_reference(catalog_root, entry)
        checked = validate_geometry(shapes, constructive["triangles"], maximum_samples=maximum_samples)
        audit = material_reference_audit(constructive, reference, shapes)
        if audit["status"] != "passed":
            checked["status"] = "failed"
            checked["failures"].append("independent labelled material probes failed")
        part["validation"]["raw_surface_comparison"] = part["validation"]["geometry"]
        part["validation"]["geometry"] = checked
        part["validation"]["material_probes"] = audit
        part["validation"]["material_reference"] = {key: value for key, value in constructive.items() if key != "triangles"}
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


# Deliberately narrow source-semantic reference, NOT general LDraw solid CSG.
# These roots have independently inspectable rectangular shells and known
# positive stud/open-tube primitives. A changed root/primitive is unsupported.
CONSTRUCTIVE_ROOTS = {
    "3001": "70968cb5e4baa92dc6a1939aca7526b8566a17dbea49da9b91182aa864e412c4",
    "3020": "551e433cc4bcfdeeb6e390e509d52ee2e62c90d3eae625ee36928ef32291bb79",
}
CONSTRUCTIVE_PRIMITIVES = {
    "source/ldraw/p/stud.dat": "db037d518d7c08bcdc1f0e7497f4f98e97d99850531dd62d602965520f3bf8f4",
    "source/ldraw/p/stud4.dat": "871cdcab26e7f5113488a24c453d6fabda75b275b06de592e0bfaad4292c12a3",
    "source/ldraw/p/box5.dat": "ccb7b8a1d36692335b10ea6aa196849afcad4b15331683ed8112a10b50977318",
    "source/ldraw/p/4-4cyli.dat": "4a742c2765b6ebf98245baaf8a160a4ff587fc93d36c8ee2b9074712a2f968c4",
    "source/ldraw/p/4-4disc.dat": "a00b5547776f61a7389d303616987c76b3c4de86ad8ec32f22857e1bd5e5e40f",
    "source/ldraw/p/4-4ring3.dat": "1f2835ac308154edc2d6f479d8e742a55be981f6167b20bfa100c195bc0731dd",
}
CONSTRUCTIVE_3001_SUBPARTS = {
    "source/ldraw/parts/s/3001s01.dat": "bee662925490666aa5956d301b7abc46df88b3cc35737326765441585c720047",
    "source/ldraw/p/box3u2p.dat": "df73118b95f23d693c3b7d25c57c483db3bf61ae017d757848119955d28d59e0",
}


def _shell_faces(outer, cavity):
    """Independent exact planar boundary of a box minus a contained open cavity."""
    from shapely.geometry import box
    outer, cavity = np.asarray(outer), np.asarray(cavity)
    if np.any(cavity[0] < outer[0]-1e-12) or np.any(cavity[1] > outer[1]+1e-12):
        raise UnsupportedPart("constructive cavity not contained")
    if not (abs(cavity[0, 2]-outer[0, 2]) < 1e-12 and cavity[1, 2] < outer[1, 2]):
        raise UnsupportedPart("constructive shell requires one open underside")
    faces = []
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for side in (0, 1):
            value = outer[side, axis]
            polygon = box(*outer[0, other], *outer[1, other])
            if abs(cavity[side, axis]-value) < 1e-12:
                polygon = polygon.difference(box(*cavity[0, other], *cavity[1, other]))
            if not polygon.is_empty:
                faces.append((axis, float(value), 2*side-1, polygon))
            value = cavity[side, axis]
            if outer[0, axis]+1e-12 < value < outer[1, axis]-1e-12:
                faces.append((axis, float(value), 1-2*side,
                              box(*cavity[0, other], *cavity[1, other])))
    return faces


def _closed_shell_triangles(faces):
    import shapely
    result = []
    for axis, value, normal_sign, polygon in faces:
        other = [i for i in range(3) if i != axis]
        for triangle in shapely.constrained_delaunay_triangles(polygon).geoms:
            points = np.zeros((3, 3))
            points[:, axis] = value
            points[:, other] = np.asarray(triangle.exterior.coords)[:3]
            if np.cross(points[1]-points[0], points[2]-points[0])[axis]*normal_sign < 0:
                points = points[[0, 2, 1]]
            result.append(points)
    return np.asarray(result)


def _closed_radial_primitive(profile, feature):
    """Close positive source primitives independently, including attachment cap.

    This is reference tessellation, NEVER an engine-native annulus declaration.
    Profile coordinates come from the pinned LDraw cylinder's facets, not an
    idealized circle and not the candidate hulls.
    """
    basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
    outer = float(feature["outer_radius_ldu"])
    inner = float(feature["inner_radius_ldu"])
    count = len(profile)
    triangles = []

    def point(radius, index, height):
        x, z = profile[index % count]*radius
        return np.array([x, height, z])

    for i in range(count):
        a, b = [point(outer, i, y) for y in (-4., 0.)]
        c, d = [point(outer, i+1, y) for y in (-4., 0.)]
        triangles.extend(([a, b, d], [a, d, c]))
        if inner:
            e, f = [point(inner, i, y) for y in (-4., 0.)]
            g, h = [point(inner, i+1, y) for y in (-4., 0.)]
            triangles.extend(([e, g, h], [e, h, f],
                              [a, c, g], [a, g, e], [b, f, h], [b, h, d]))
        else:
            triangles.extend(([np.array([0., -4., 0.]), a, c],
                              [np.zeros(3), d, b]))
    result = np.asarray(triangles) @ basis.T + origin
    if np.linalg.det(basis) < 0:
        result = result[:, [0, 2, 1]]
    return result


def constructive_contains(reference, points):
    """Source-semantic material membership; never uses converted collision cells."""
    from shapely.geometry import Point, Polygon
    outer, cavity = np.asarray(reference["outer_bounds_m"]), np.asarray(reference["cavity_bounds_m"])
    profile = np.asarray(reference["source_radial_profile_xz"])
    results = []
    for point in np.asarray(points):
        material = bool(np.all(point > outer[0]) and np.all(point < outer[1]) and not
                        (np.all(point > cavity[0]) and np.all(point < cavity[1])))
        for feature in reference["features"]:
            local = np.linalg.solve(np.asarray(feature["basis_m_per_ldu"]), point-np.asarray(feature["origin_m"]))
            radial = Point(local[[0, 2]])
            if -4. < local[1] < 0. and Polygon(profile*feature["outer_radius_ldu"]).contains(radial):
                inner = feature["inner_radius_ldu"]
                if not inner or not Polygon(profile*inner).covers(radial):
                    material = True
        results.append(material)
    return results


def _solid_angle_winding(triangles, point):
    a, b, c = np.moveaxis(triangles-np.asarray(point), 1, 0)
    na, nb, nc = [np.linalg.norm(q, axis=1) for q in (a, b, c)]
    numerator = np.einsum("ij,ij->i", a, np.cross(b, c))
    denominator = (na*nb*nc + np.einsum("ij,ij->i", a, b)*nc +
                   np.einsum("ij,ij->i", b, c)*na + np.einsum("ij,ij->i", c, a)*nb)
    return float(np.sum(2*np.arctan2(numerator, denominator))/(4*np.pi))


def source_primitive_reference(catalog_root, entry):
    """Defensible constructive reference for the pinned 3001 and 3020 only.

    Recognized positive studs/tubes are closed at their planar attachment;
    their radial facets and affine transforms are preserved. Independently
    require exact residual-surface coverage of the proposed box-difference
    shell. No name-based generic subtraction and no candidate geometry input.
    """
    from collections import defaultdict
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    root = Path(catalog_root)
    part_id = entry["part_id"]
    if entry["source"]["sha256"] != CONSTRUCTIVE_ROOTS.get(part_id):
        raise UnsupportedPart("no source-primitive material contract for this part/hash")
    tree = provenance_tree(root, entry)
    hashes = {p["path"]: p["sha256"] for p in tree["dependencies"]}
    required = dict(CONSTRUCTIVE_PRIMITIVES)
    if part_id == "3001":
        required.update(CONSTRUCTIVE_3001_SUBPARTS)
    for path, checksum in required.items():
        if hashes.get(path) != checksum or digest(root/path) != checksum:
            raise UnsupportedPart(f"unsupported constructive primitive identity: {path}")
    edges = defaultdict(dict)
    for ref in tree["references"]:
        edges[ref["parent"]][ref["line"]] = ref
    features, residual, cavities = [], [], []

    def walk(path, basis, origin, negative=False, chain=()):
        if path in chain:
            raise UnsupportedPart("cyclic constructive source graph")
        if path in ("source/ldraw/p/stud.dat", "source/ldraw/p/stud4.dat"):
            if negative:
                raise UnsupportedPart("negative stud/tube not covered by positive primitive contract")
            if (not np.allclose(basis.T @ basis, np.diag(np.diag(basis.T @ basis)), atol=1e-15, rtol=0)
                    or not np.isclose(np.linalg.norm(basis[:, 0]), np.linalg.norm(basis[:, 2]), atol=1e-12, rtol=0)):
                raise UnsupportedPart("noncircular/sheared radial primitive")
            tube = path.endswith("stud4.dat")
            features.append({"primitive": path, "primitive_sha256": hashes[path],
                "basis_m_per_ldu": basis.tolist(), "origin_m": origin.tolist(),
                "outer_radius_ldu": 8. if tube else 6., "inner_radius_ldu": 6. if tube else 0.,
                "axis_bounds_ldu": [-4., 0.], "closure": "positive closed component; attachment cap at local Y=0"})
            return
        raw_faces = []
        for number, line in enumerate((root/path).read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "1":
                ref = edges[path][number]
                matrix, offset = np.asarray(ref["matrix"]), np.asarray(ref["translation_ldu"])
                walk(ref["child"], basis @ matrix, origin+basis @ offset,
                     negative ^ ref["bfc_invertnext"], (*chain, path))
            elif fields[0] in ("3", "4"):
                points = np.asarray(fields[2:], dtype=float).reshape(-1, 3) @ basis.T + origin
                raw_faces.extend([points[[0, 1, 2]]] if len(points) == 3 else [points[[0, 1, 2]], points[[0, 2, 3]]])
        residual.extend(raw_faces)
        if path == "source/ldraw/p/box5.dat" and negative:
            pts = np.vstack(raw_faces)
            cavities.append(np.array([pts.min(0), pts.max(0)]))
    walk(entry["source"]["path"], np.asarray(FRAME)*LDU, np.zeros(3))
    if len(features) != 11 or sum(bool(f["inner_radius_ldu"]) for f in features) != 3 or len(cavities) != 1:
        raise UnsupportedPart("constructive part layout differs: require eight studs, three tubes and one cavity")
    residual = np.asarray(residual)
    outer = np.array([residual.reshape(-1, 3).min(0), residual.reshape(-1, 3).max(0)])
    cavity = cavities[0]
    faces = _shell_faces(outer, cavity)
    observed = [[] for _ in faces]
    for tri in residual:
        matches = [(index, axis) for index, (axis, plane, _, _) in enumerate(faces)
                   if np.max(abs(tri[:, axis]-plane)) < 1e-12]
        if len(matches) != 1:
            raise UnsupportedPart("unexplained or nonplanar shell source surface")
        index, axis = matches[0]
        observed[index].append(Polygon(tri[:, [i for i in range(3) if i != axis]]))
    errors = [float(expected.symmetric_difference(unary_union(polys)).area)
              for (_, _, _, expected), polys in zip(faces, observed)]
    if max(errors) > 1e-16:
        raise UnsupportedPart("source shell faces do not cover the proposed material shell")
    profile_points = []
    for line in (root/"source/ldraw/p/4-4cyli.dat").read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if fields[:1] in (["3"], ["4"]):
            profile_points.extend(np.asarray(fields[2:], dtype=float).reshape(-1, 3)[:, [0, 2]])
    profile = np.unique(profile_points, axis=0)
    profile = profile[np.argsort(np.arctan2(profile[:, 1], profile[:, 0]))]
    if len(profile) != 16:
        raise UnsupportedPart("unsupported source radial facet count")
    # Prove the open ends attach to the intended plate planes; arbitrary radial
    # primitives or free-floating uncapped cylinders cannot borrow this rule.
    for feature in features:
        basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
        if np.max(abs(basis[:2, 1])) > 1e-12:
            raise UnsupportedPart("constructive stud/tube axial direction is not body Z")
        tube = bool(feature["inner_radius_ldu"])
        if abs(origin[2]-(cavity[1, 2] if tube else outer[1, 2])) > 1e-12:
            raise UnsupportedPart("constructive primitive does not attach to its shell plane")
        if tube and abs((origin+basis @ [0., -4., 0.])[2]-outer[0, 2]) > 1e-12:
            raise UnsupportedPart("tube does not terminate at the open underside")
    triangles = np.concatenate([_closed_shell_triangles(faces), *[_closed_radial_primitive(profile, f) for f in features]])
    reference = {"method": "source_primitive_constructive_union_v1", "part_id": part_id,
        "scope": "Only pinned 3001/3020 source recipes; not a universal LDraw material decoder",
        "outer_bounds_m": outer.tolist(), "cavity_bounds_m": cavity.tolist(),
        "features": features, "source_radial_profile_xz": profile.tolist(),
        "source_dependencies": tree["dependencies"],
        "shell_surface_symmetric_difference_m2": max(errors),
        "source_primitive_attachment_caps_added": len(features),
        "native_arbitrary_annulus_claim": False,
        "triangles": triangles}
    return reference


def material_reference_audit(reference, raw_triangles, shapes):
    """Labelled independent source-semantic probes, plus raw-reference diagnosis."""
    from so101.layered_collision import section_polygons
    from shapely.geometry import Point
    from shapely.ops import unary_union
    z = float((np.asarray(reference["cavity_bounds_m"])[:, 2]).mean())
    probes = [
        ("tube_wall", [.0028, -.000111, z], True),
        ("tube_bore_air", [.000111, .000111, z], False),
        ("between_tubes_air", [.004111, .000111, z], False),
        ("outer_wall", [.0153, .000111, z], True),
        ("top_plate", [.000111, .000111, -.0008], True),
        ("stud_material", [.012111, .004111, .0008], True),
        ("between_studs_air", [.000111, .000111, .0008], False),
        ("exterior_air", [.017111, .000111, z], False),
        ("below_part_air", [.000111, .000111, reference["outer_bounds_m"][0][2]-.001], False),
    ]
    planes = [ConvexHull(shape_points(s)).equations for s in shapes]
    results = []
    for name, point, expected in probes:
        semantic = constructive_contains(reference, [point])[0]
        candidate = any(np.all(p[:, :3] @ point+p[:, 3] < 1e-10) for p in planes)
        sections = {}
        for axis, permutation in enumerate(((1, 2, 0), (2, 0, 1), (0, 1, 2))):
            try:
                section = unary_union(section_polygons(raw_triangles[:, :, permutation], point[axis]))
                sections["XYZ"[axis]] = bool(section.contains(Point(np.asarray(point)[list(permutation)][:2])))
            except ValueError as error:
                sections["XYZ"[axis]] = str(error)
        closed_sections = {}
        for axis, permutation in enumerate(((1, 2, 0), (2, 0, 1), (0, 1, 2))):
            try:
                section = unary_union(section_polygons(reference["triangles"][:, :, permutation], point[axis]))
                closed_sections["XYZ"[axis]] = bool(section.contains(Point(np.asarray(point)[list(permutation)][:2])))
            except ValueError as error:
                closed_sections["XYZ"[axis]] = str(error)
        closed_winding = _solid_angle_winding(reference["triangles"], point)
        results.append({"label": name, "point_m": point, "expected_material": expected,
            "source_constructive_material": semantic, "candidate_material": bool(candidate),
            "raw_surface_section_material": sections, "raw_surface_solid_angle_winding": _solid_angle_winding(raw_triangles, point),
            "closed_reference_section_material": closed_sections, "closed_reference_solid_angle_winding": closed_winding,
            "passed": (semantic == expected and candidate == expected and
                       all(value == expected for value in closed_sections.values()) and abs(closed_winding-int(expected)) < 1e-8)})
    return {"status": "passed" if all(p["passed"] for p in results) else "failed", "probes": results,
        "source_surface_issue": "Uncapped positive primitive attachment joins intersect uncut shell faces; raw winding sections need not define authoritative solid occupancy"}
