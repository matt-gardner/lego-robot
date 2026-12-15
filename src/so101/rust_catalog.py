"""Versioned, fail-closed Rust catalog staging. Never publishes canonical data.

MJCF is decoded as an asset container only; no MuJoCo dynamics are used.
All geometry is SI, right-handed Z-up, with scalar-first quaternions.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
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
                 source_primitive_material=False, structural_family=False, hollow_shell_family=False,
                 stepped_shell_family=False, underside_pin_family=False, cut_ceiling_family=False,
                 top_hollow_stud_family=False, protruding_tube_family=False, hollow_prism_family=False):
    # The optional exact prism producer imports this module's shared manifest
    # utilities; defer its import to avoid the deliberate module dependency cycle.
    if hollow_prism_family:
        from so101.rust_catalog_slope import convert_hollow_prism_source
        return convert_hollow_prism_source(catalog_root, entry, maximum_samples=maximum_samples)
    part_id = entry["part_id"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", part_id) or part_id in (".", ".."):
        raise UnsupportedPart("invalid part ID")
    if not entry.get("mjcf") and (source_primitive_material or structural_family):
        return convert_source_only(catalog_root, entry, maximum_samples=maximum_samples,
                                   structural_family=structural_family, hollow_shell_family=hollow_shell_family,
                                   stepped_shell_family=stepped_shell_family, underside_pin_family=underside_pin_family,
                                   cut_ceiling_family=cut_ceiling_family, top_hollow_stud_family=top_hollow_stud_family,
                                   protruding_tube_family=protruding_tube_family)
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
    "302021": "448a020bbbd90d8625b718524eb2f24aba73ea6cc9c8f8aa5f6a51e563b6e089",
    "3024p01": "4be56a3629005ec6075ce96756cb19983bd92ca1e23f998b8f9e8fec79ceac2a",
    "3005pt0": "dacadd8b13eac5280b0c7ac8d498f8a524123e0e855d2b6647194232a32f3b0e",
    "3005pt1": "4408edb4b583e936c2ad390ac589779c089d2df0de583c6f8e87f09fd972fa64",
    "3024p02": "307d0be69a4bd82f5dee34ee481bddff103474f108e19bd50bca61bbfcf3d101",
    "3024p03": "c07d8f24b8566f4c859b7ac1b2e5b83ee5270af6e7407a5c109c56d137638da7",
    "3001p01": "bd1be2995c20fdf7bf956a35ddfaffb0fec23ef05de5b2b516b1222567642e48",
    "3001p02": "d5bb90f2b1f2c8cde2bc42c723f25754c33d45eef48f3dad17a66108ce81ecb7",
    "3001d03": "fe17e1d1256163bf9c43559bf512f5149ba0e10cb7767a9cbebc191dc0bfaa26",
}
SOURCE_ONLY_PARTS = frozenset(("302021", "3024p01", "3005pt0", "3005pt1", "3024p02", "3024p03",
                               "3001p01", "3001p02", "3001d03"))
SOURCE_ONLY_LARGE_BRICKS = frozenset(("3001p01", "3001p02", "3001d03"))
SOURCE_ONLY_SHELLS = {
    "3024p01": ("source/ldraw/parts/s/3024s01.dat", "a706692e2c838f20f3b3e4bd5ff03c4ab6c5c0d5816b0944ac39d6100fd85275"),
    "3005pt0": ("source/ldraw/parts/s/3005s01.dat", "ed6218c566690622fed39b8fb3dac9ae9a36df66cac106e2e1d4b5862567841a"),
    "3005pt1": ("source/ldraw/parts/s/3005s01.dat", "ed6218c566690622fed39b8fb3dac9ae9a36df66cac106e2e1d4b5862567841a"),
    "3024p02": ("source/ldraw/parts/s/3024s01.dat", "a706692e2c838f20f3b3e4bd5ff03c4ab6c5c0d5816b0944ac39d6100fd85275"),
    "3024p03": ("source/ldraw/parts/s/3024s01.dat", "a706692e2c838f20f3b3e4bd5ff03c4ab6c5c0d5816b0944ac39d6100fd85275"),
}
STEPPED_WALL_PRIMITIVE = ("source/ldraw/p/box4.dat", "2cbfcf075ef5c87c6a5f543f837972a78d43274ac7771b92229b5fe5da797c1e")
UNDERSIDE_PIN_PRIMITIVE = ("source/ldraw/p/stud3.dat", "d29e9160faeaf85b2b72a098e89a81f41e0082517a82065d7b1f149b5fd2addd")
# Distinct positive hollow TOP stud; never classify by inner radius alone.
TOP_HOLLOW_STUD_PRIMITIVE = ("source/ldraw/p/stud2.dat", "5ed3702c7d7000bfac2906f12b74ae312c59194a8e3b504952820c826b51c810")
TOP_HOLLOW_STUD_RING = ("source/ldraw/p/4-4ring2.dat", "6fb38804b1f5e9bee8c0b80caf1397b09454fc58b048dc19045b6f37c8762ab0")
CONSTRUCTIVE_PRIMITIVES = {
    # Line-only today is not permission for an unguarded descendant to gain
    # faces later while a known positive parent short-circuits its expansion.
    "source/ldraw/p/4-4edge.dat": "54a52196e421fd1717d291ff52ea57553b1fb238907c1678cc1f1a84c698b1da",
    "source/ldraw/p/stud.dat": "db037d518d7c08bcdc1f0e7497f4f98e97d99850531dd62d602965520f3bf8f4",
    "source/ldraw/p/stud4.dat": "871cdcab26e7f5113488a24c453d6fabda75b275b06de592e0bfaad4292c12a3",
    "source/ldraw/p/box5.dat": "ccb7b8a1d36692335b10ea6aa196849afcad4b15331683ed8112a10b50977318",
    "source/ldraw/p/box4t.dat": "9e85c281fff9c33ce26931d772310c8faeeaba4dca1036acf1e6ac578dc50c00",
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


def _stepped_shell_faces(layers, cavity):
    """Independent boundary of two nested rectangular wall layers minus a cavity.

    This is deliberately not a generic section/CSG decoder: both XY insets must
    be strict, centres shared, layers adjacent, and the cavity ceiling above
    the one shoulder. All actual source faces still need exact coverage proof.
    """
    from shapely.geometry import box
    if len(layers) != 2:
        raise UnsupportedPart("stepped shell requires exactly two positive box4 wall instances")
    low, high = sorted((np.asarray(layer, dtype=float) for layer in layers), key=lambda b: b[0, 2])
    cavity = np.asarray(cavity, dtype=float)
    if any(b.shape != (2, 3) or not np.isfinite(b).all() or np.any(b[1] <= b[0]) for b in (low, high, cavity)):
        raise UnsupportedPart("invalid stepped shell layer/cavity bounds")
    if abs(low[1, 2]-high[0, 2]) > 1e-12:
        raise UnsupportedPart("stepped wall layers overlap or have a gap")
    if (np.max(abs((low[0, :2]+low[1, :2])-(high[0, :2]+high[1, :2]))) > 1e-12
            or np.any(low[0, :2] <= high[0, :2]+1e-12)
            or np.any(low[1, :2] >= high[1, :2]-1e-12)):
        raise UnsupportedPart("stepped shell requires shared centres and inward lower insets on both axes")
    if (abs(cavity[0, 2]-low[0, 2]) > 1e-12
            or not high[0, 2]+1e-12 < cavity[1, 2] < high[1, 2]-1e-12
            or np.any(cavity[0, :2] <= low[0, :2]+1e-12)
            or np.any(cavity[1, :2] >= low[1, :2]-1e-12)):
        raise UnsupportedPart("stepped cavity must open at base, remain inside lower walls and close above shoulder")
    faces = []
    for layer in (low, high):
        for axis in (0, 1):
            other = [i for i in range(3) if i != axis]
            for side in (0, 1):
                faces.append((axis, float(layer[side, axis]), 2*side-1,
                    box(*layer[0, other], *layer[1, other])))
    for axis in (0, 1):
        other = [i for i in range(3) if i != axis]
        for side in (0, 1):
            faces.append((axis, float(cavity[side, axis]), 1-2*side,
                box(*cavity[0, other], *cavity[1, other])))
    low_xy, high_xy = box(*low[0, :2], *low[1, :2]), box(*high[0, :2], *high[1, :2])
    cavity_xy = box(*cavity[0, :2], *cavity[1, :2])
    faces.extend([(2, float(low[0, 2]), -1, low_xy.difference(cavity_xy)),
                  (2, float(high[0, 2]), -1, high_xy.difference(low_xy)),
                  (2, float(high[1, 2]), 1, high_xy),
                  (2, float(cavity[1, 2]), -1, cavity_xy)])
    return faces, [low.tolist(), high.tolist()]


def _prove_shell_face_coverage(residual, faces):
    """Match every expanded source triangle to the independently proposed faces."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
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
    return max(errors)


def _cut_ceiling_coverage_faces(material_faces, cavity, features, profile):
    """Prove explicit open-wall ceiling coverage, not a fabricated box5 cap.

    Material volume remains shell union positive components. The source's
    exterior ceiling omits ONLY the actual material attachment footprints;
    hollow-tube footprints are annuli, never filled outer discs. A real bore
    ceiling disc must therefore still be present in the expanded source.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    cavity, profile = np.asarray(cavity), np.asarray(profile)
    rectangle = box(*cavity[0, :2], *cavity[1, :2])
    footprints, records = [], []
    for index, feature in enumerate(features):
        tube = bool(feature["inner_radius_ldu"]) and feature.get("role") != "top_hollow_stud"
        pin = feature.get("role") == "underside_pin"
        if not (tube or pin):
            continue  # This convention does NOT implicitly cut outer-top stud joins.
        basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
        radial = np.column_stack((profile[:, 0], np.zeros(len(profile)), profile[:, 1]))
        outer = radial*feature["outer_radius_ldu"] @ basis.T+origin
        if np.max(abs(outer[:, 2]-cavity[1, 2])) > 1e-12:
            raise UnsupportedPart("cut ceiling attachment footprint is not in its actual cavity-ceiling plane")
        footprint = Polygon(outer[:, :2])
        if tube:
            inner = radial*feature["inner_radius_ldu"] @ basis.T+origin
            footprint = footprint.difference(Polygon(inner[:, :2]))
        if footprint.is_empty or not footprint.is_valid or footprint.area <= 0 or not rectangle.covers(footprint):
            raise UnsupportedPart("cut ceiling needs a positive contained material attachment footprint")
        footprints.append(footprint)
        records.append({"feature_index": index, "primitive": feature["primitive"],
            "material_region": "faceted_annulus_outer_minus_inner" if tube else "solid_faceted_pin_disc",
            "area_m2": float(footprint.area)})
    if not footprints:
        raise UnsupportedPart("open-box4 cut ceiling requires actual known positive cavity attachments")
    attached = unary_union(footprints)
    expected = rectangle.difference(attached)
    if expected.is_empty:
        raise UnsupportedPart("cut ceiling has no independently source-covered remaining ceiling material")
    result, count = [], 0
    for axis, plane, sign, polygon in material_faces:
        if axis == 2 and sign == -1 and abs(plane-cavity[1, 2]) < 1e-12:
            if polygon.symmetric_difference(rectangle).area > 1e-16:
                raise UnsupportedPart("cut ceiling does not have the defended rectangular material ceiling")
            result.append((axis, plane, sign, expected))
            count += 1
        else:
            result.append((axis, plane, sign, polygon))
    if count != 1:
        raise UnsupportedPart("cut ceiling requires exactly one explicit cavity-ceiling coverage plane")
    return result, {"convention": "open_box4_walls_with_explicit_material_attachment_cut_ceiling",
        "cavity_rectangle_area_m2": float(rectangle.area), "material_attachment_area_m2": float(attached.area),
        "required_source_ceiling_area_m2": float(expected.area), "attachment_regions": records,
        "bore_ceiling_material_required": True, "source_ceiling_face_fabricated": False}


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


def _radial_source_coordinates(profile, feature):
    """Use raw-token rationals only for the distinct protruding-source path."""
    exact = feature.get("exact_source_affine")
    if exact:
        profile = np.array([[Fraction(v) for v in row] for row in exact["radial_profile_raw_rationals"]], dtype=object)
        # These integer radii/end levels are the hash-pinned primitive contract,
        # not values reconstructed from rounded transformed coordinates.
        outer, inner = (Fraction(int(feature[k])) for k in ("outer_radius_ldu", "inner_radius_ldu"))
        return profile, outer, inner, (Fraction(-4), Fraction(0))
    return np.asarray(profile), float(feature["outer_radius_ldu"]), float(feature["inner_radius_ldu"]), (-4., 0.)


def _radial_source_transform(local, feature):
    exact = feature.get("exact_source_affine")
    if exact:
        points = np.asarray(local, dtype=object)
        if not all(isinstance(v, (Fraction, int, np.integer)) for v in points.flat):
            raise UnsupportedPart("exact source coordinates must originate in raw decimal tokens, not rounded floats")
        basis = np.array([[Fraction(v) for v in row] for row in exact["basis_m_per_ldu"]], dtype=object)
        origin = np.array([Fraction(v) for v in exact["origin_m"]], dtype=object)
        return np.asarray(points @ basis.T+origin, dtype=float)
    return np.asarray(local) @ np.asarray(feature["basis_m_per_ldu"]).T+np.asarray(feature["origin_m"])


def _closed_radial_primitive(profile, feature):
    """Close positive source primitives independently, including attachment cap.

    This is reference tessellation, NEVER an engine-native annulus declaration.
    Profile coordinates come from the pinned LDraw cylinder's facets, not an
    idealized circle and not the candidate hulls.
    """
    basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
    profile, outer, inner, levels = _radial_source_coordinates(profile, feature)
    count = len(profile)
    triangles = []

    def point(radius, index, height):
        x, z = profile[index % count]*radius
        return np.array([x, height, z])

    for i in range(count):
        a, b = [point(outer, i, y) for y in levels]
        c, d = [point(outer, i+1, y) for y in levels]
        triangles.extend(([a, b, d], [a, d, c]))
        if inner:
            e, f = [point(inner, i, y) for y in levels]
            g, h = [point(inner, i+1, y) for y in levels]
            triangles.extend(([e, g, h], [e, h, f],
                              [a, c, g], [a, g, e], [b, f, h], [b, h, d]))
        else:
            triangles.extend(([np.array([0, -4, 0]), a, c],
                              [np.zeros(3, dtype=int), d, b]))
    result = _radial_source_transform(triangles, feature)
    if np.linalg.det(basis) < 0:
        result = result[:, [0, 2, 1]]
    return result


def constructive_contains(reference, points):
    """Source-semantic material membership; never uses converted collision cells."""
    from shapely.geometry import Point, Polygon
    outer, cavity = np.asarray(reference["outer_bounds_m"]), np.asarray(reference["cavity_bounds_m"])
    profile = np.asarray(reference["source_radial_profile_xz"])
    layers = [np.asarray(layer) for layer in (reference.get("outer_layers_m") or [outer])]
    results = []
    for point in np.asarray(points):
        in_outer = any(np.all(point[:2] > layer[0, :2]) and np.all(point[:2] < layer[1, :2])
                       and layer[0, 2] <= point[2] <= layer[1, 2] for layer in layers)
        material = bool(in_outer and outer[0, 2] < point[2] < outer[1, 2] and not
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


def source_primitive_reference(catalog_root, entry, *, structural_family=False, hollow_shell_family=False,
                               stepped_shell_family=False, underside_pin_family=False, cut_ceiling_family=False,
                               top_hollow_stud_family=False, protruding_tube_family=False):
    """Closed hollow-shell reference with separately enabled structural grammars.

    Recognized positive studs/tubes are closed at their planar attachment;
    their radial facets and affine transforms are preserved. Independently
    require exact residual-surface coverage of the proposed box-difference
    shell. No name-based generic subtraction and no candidate geometry input.
    """
    from collections import defaultdict
    from shapely.geometry import Polygon
    root = Path(catalog_root)
    part_id = entry["part_id"]
    if hollow_shell_family and not structural_family:
        raise UnsupportedPart("optional-component hollow-shell mode requires explicit structural-family opt-in")
    if stepped_shell_family and not (structural_family and hollow_shell_family):
        raise UnsupportedPart("stepped-shell mode requires explicit structural and hollow-shell opt-ins")
    if underside_pin_family and not (structural_family and hollow_shell_family):
        raise UnsupportedPart("underside-pin mode requires explicit structural and hollow-shell opt-ins")
    if cut_ceiling_family and not (structural_family and hollow_shell_family):
        raise UnsupportedPart("cut-ceiling mode requires explicit structural and hollow-shell opt-ins")
    if top_hollow_stud_family and not (structural_family and hollow_shell_family):
        raise UnsupportedPart("top-hollow-stud mode requires explicit structural and hollow-shell opt-ins")
    if protruding_tube_family and not (structural_family and hollow_shell_family):
        raise UnsupportedPart("protruding-tube mode requires explicit structural and hollow-shell opt-ins")
    if not structural_family and entry["source"]["sha256"] != CONSTRUCTIVE_ROOTS.get(part_id):
        raise UnsupportedPart("no source-primitive material contract for this part/hash")
    if structural_family and entry.get("mjcf"):
        raise UnsupportedPart("structural-family mode is limited to direct source-only entries")
    tree = provenance_tree(root, entry)
    if structural_family:
        if entry.get("decoration") == "sticker":
            raise UnsupportedPart("sticker appearance requires a separate physical-layer material contract")
        for dependency in tree["dependencies"]:
            if "!TEXMAP" in (root/dependency["path"]).read_text(encoding="utf-8-sig"):
                raise UnsupportedPart("textured appearance requires a separate UV/texture preservation contract")
    hashes = {p["path"]: p["sha256"] for p in tree["dependencies"]}
    required = {path: checksum for path, checksum in CONSTRUCTIVE_PRIMITIVES.items() if path in hashes}
    # A defended cavity identity is mandatory. The separate open-wall recipe
    # never fabricates a box5 dependency/cap, and plain shells need no unused
    # stud/cylinder dependency.
    # Every present recognized radial primitive/dependency remains hash-pinned;
    # all other surfaces are expanded and must exactly cover the shell faces.
    if not cut_ceiling_family or "source/ldraw/p/box5.dat" in hashes:
        required["source/ldraw/p/box5.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/box5.dat"]
    if not hollow_shell_family:
        for path in ("source/ldraw/p/stud.dat", "source/ldraw/p/4-4cyli.dat"):
            required[path] = CONSTRUCTIVE_PRIMITIVES[path]
    elif any(path in hashes for path in ("source/ldraw/p/stud.dat", "source/ldraw/p/stud4.dat")):
        required["source/ldraw/p/4-4cyli.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/4-4cyli.dat"]
    if "source/ldraw/p/stud4.dat" in hashes or part_id in ("3001", "3020", "302021") or part_id in SOURCE_ONLY_LARGE_BRICKS:
        required["source/ldraw/p/stud4.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/stud4.dat"]
    if part_id == "3001d03":
        required["source/ldraw/parts/3001.dat"] = CONSTRUCTIVE_ROOTS["3001"]
    if part_id == "302021":
        required["source/ldraw/parts/3020.dat"] = CONSTRUCTIVE_ROOTS["3020"]
    if part_id in SOURCE_ONLY_SHELLS:
        path, checksum = SOURCE_ONLY_SHELLS[part_id]
        required[path] = checksum
    if part_id == "3001" or part_id in SOURCE_ONLY_LARGE_BRICKS:
        required.update(CONSTRUCTIVE_3001_SUBPARTS)
    if (stepped_shell_family or cut_ceiling_family) and STEPPED_WALL_PRIMITIVE[0] in hashes:
        required[STEPPED_WALL_PRIMITIVE[0]] = STEPPED_WALL_PRIMITIVE[1]
    if underside_pin_family and UNDERSIDE_PIN_PRIMITIVE[0] in hashes:
        required[UNDERSIDE_PIN_PRIMITIVE[0]] = UNDERSIDE_PIN_PRIMITIVE[1]
        required["source/ldraw/p/4-4cyli.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/4-4cyli.dat"]
        required["source/ldraw/p/4-4disc.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/4-4disc.dat"]
    if top_hollow_stud_family and TOP_HOLLOW_STUD_PRIMITIVE[0] in hashes:
        required.update((TOP_HOLLOW_STUD_PRIMITIVE, TOP_HOLLOW_STUD_RING))
        required["source/ldraw/p/4-4cyli.dat"] = CONSTRUCTIVE_PRIMITIVES["source/ldraw/p/4-4cyli.dat"]
    for path, checksum in required.items():
        if hashes.get(path) != checksum or digest(root/path) != checksum:
            raise UnsupportedPart(f"unsupported constructive primitive identity: {path}")
    edges = defaultdict(dict)
    for ref in tree["references"]:
        edges[ref["parent"]][ref["line"]] = ref
    checked_positive_dependencies = set()

    def require_pinned_positive_closure(path):
        if path in checked_positive_dependencies:
            return
        if path not in required:
            raise UnsupportedPart(f"unguarded constructive positive-primitive descendant: {path}")
        # Every required identity was checked above. Do not exempt a currently
        # line-only child: unknown descendants need an explicit source contract.
        for ref in edges[path].values():
            require_pinned_positive_closure(ref["child"])
        checked_positive_dependencies.add(path)

    features, residual, cavities, outer_walls, open_cavity_walls = [], [], [], [], []
    exact_source_affine = False
    exact_cavity_bounds = []

    def walk(path, basis, origin, negative=False, chain=()):
        if path in chain:
            raise UnsupportedPart("cyclic constructive source graph")
        pin = underside_pin_family and path == UNDERSIDE_PIN_PRIMITIVE[0]
        top_hollow = top_hollow_stud_family and path == TOP_HOLLOW_STUD_PRIMITIVE[0]
        if path in ("source/ldraw/p/stud.dat", "source/ldraw/p/stud4.dat") or pin or top_hollow:
            if negative:
                raise UnsupportedPart("negative hollow top stud not covered by positive primitive contract" if top_hollow else
                                      "negative underside pin not covered by positive primitive contract" if pin else
                                      "negative stud/tube not covered by positive primitive contract")
            require_pinned_positive_closure(path)
            numeric_basis = np.asarray(basis, dtype=float)
            if (not np.allclose(numeric_basis.T @ numeric_basis, np.diag(np.diag(numeric_basis.T @ numeric_basis)), atol=1e-15, rtol=0)
                    or not np.isclose(np.linalg.norm(numeric_basis[:, 0]), np.linalg.norm(numeric_basis[:, 2]), atol=1e-12, rtol=0)):
                raise UnsupportedPart("noncircular/sheared radial primitive")
            tube = path.endswith("stud4.dat")
            if len(features) >= 512:
                raise UnsupportedPart("structural family exceeds 512 radial components")
            feature = {"primitive": path, "primitive_sha256": hashes[path],
                "basis_m_per_ldu": numeric_basis.tolist(), "origin_m": np.asarray(origin, dtype=float).tolist(),
                "outer_radius_ldu": 4. if pin else (8. if tube else 6.),
                "inner_radius_ldu": 4. if top_hollow else (6. if tube else 0.),
                "axis_bounds_ldu": [-4., 0.], "closure": "positive closed component; attachment cap at local Y=0"}
            if pin:
                feature.update({"role": "underside_pin", "attachment_surface": "cavity_ceiling",
                                "source_solid_pin": True})
            if top_hollow:
                feature.update({"role": "top_hollow_stud", "attachment_surface": "outer_roof",
                    "source_open_bore": True, "source_annular_end_at_local_y": -4.,
                    "bore_floor_contract": "actual source-covered solid roof; no through-roof hole inferred",
                    "attachment_cap_material_region": "faceted_annulus_outer_minus_inner"})
            if exact_source_affine:
                feature["exact_source_affine"] = {"basis_m_per_ldu": [[str(v) for v in row] for row in basis],
                    "origin_m": [str(v) for v in origin], "origin": "original decimal tokens composed exactly before one SI float conversion"}
            features.append(feature)
            return
        raw_faces, exact_raw_points = [], []
        for number, line in enumerate((root/path).read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "1":
                ref = edges[path][number]
                if exact_source_affine:
                    values = np.array([Fraction(v) for v in fields[2:14]], dtype=object)
                    matrix, offset = values[3:].reshape(3, 3), values[:3]
                else:
                    matrix, offset = np.asarray(ref["matrix"]), np.asarray(ref["translation_ldu"])
                walk(ref["child"], basis @ matrix, origin+basis @ offset,
                     negative ^ ref["bfc_invertnext"], (*chain, path))
            elif fields[0] in ("3", "4"):
                coordinates = (np.array([Fraction(v) for v in fields[2:]], dtype=object) if exact_source_affine
                               else np.asarray(fields[2:], dtype=float))
                evaluated = coordinates.reshape(-1, 3) @ basis.T + origin
                if exact_source_affine:
                    exact_raw_points.extend(evaluated)
                points = np.asarray(evaluated, dtype=float)
                raw_faces.extend([points[[0, 1, 2]]] if len(points) == 3 else [points[[0, 1, 2]], points[[0, 2, 3]]])
        if len(residual)+len(raw_faces) > 20000:
            raise UnsupportedPart("structural family exceeds 20000 residual source triangles")
        residual.extend(raw_faces)
        if exact_source_affine and negative and path in ("source/ldraw/p/box5.dat", STEPPED_WALL_PRIMITIVE[0]):
            qpoints = np.asarray(exact_raw_points, dtype=object)
            exact_cavity_bounds.append([[min(qpoints[:, axis]) for axis in range(3)],
                                        [max(qpoints[:, axis]) for axis in range(3)]])
        if path == "source/ldraw/p/box5.dat" and negative:
            pts = np.vstack(raw_faces)
            cavities.append(np.array([pts.min(0), pts.max(0)]))
        if path == STEPPED_WALL_PRIMITIVE[0] and ((stepped_shell_family and not negative) or (cut_ceiling_family and negative)):
            points = np.vstack(raw_faces)
            bounds = np.array([points.min(0), points.max(0)])
            numeric_basis = np.asarray(basis, dtype=float)
            axis_aligned = (np.max(abs(numeric_basis[:2, 1])) < 1e-12 and np.max(abs(numeric_basis[2, [0, 2]])) < 1e-12
                and all(any(np.max(abs(tri[:, axis]-bounds[side, axis])) < 1e-12
                            for axis in (0, 1) for side in (0, 1)) for tri in raw_faces))
            instance = {"primitive": path, "primitive_sha256": hashes[path],
                "basis_m_per_ldu": numeric_basis.tolist(), "origin_m": np.asarray(origin, dtype=float).tolist(),
                "bounds_m": bounds.tolist(), "axis_aligned_vertical": bool(axis_aligned)}
            if negative:
                instance.update({"source_bfc_inverted": True, "observed_open_ends": True,
                                 "source_ceiling_face_present_in_primitive": False})
                open_cavity_walls.append(instance)
            else:
                outer_walls.append(instance)
    walk(entry["source"]["path"], np.asarray(FRAME)*LDU, np.zeros(3))
    cut_ceiling_used = bool(cut_ceiling_family and not cavities)
    if cut_ceiling_used:
        if len(open_cavity_walls) != 1 or not open_cavity_walls[0]["axis_aligned_vertical"]:
            raise UnsupportedPart("cut ceiling requires exactly one actual axis-aligned inverted box4 open-wall cavity")
        if np.any(np.diff(np.asarray(open_cavity_walls[0]["bounds_m"]), axis=0) <= 0):
            raise UnsupportedPart("cut ceiling open-wall cavity has nonpositive extent")
    if structural_family:
        if hollow_shell_family:
            if len(cavities) != 1 and not cut_ceiling_used:
                raise UnsupportedPart("hollow-shell family requires exactly one inverted box5 cavity")
        elif not features or all(f["inner_radius_ldu"] for f in features) or len(cavities) != 1:
            raise UnsupportedPart("structural family requires positive studs and exactly one inverted box5 cavity")
    else:
        expected_studs, expected_tubes = (1, 0) if part_id in SOURCE_ONLY_SHELLS else (8, 3)
        if (len(features) != expected_studs+expected_tubes
                or sum(bool(f["inner_radius_ldu"]) for f in features) != expected_tubes or len(cavities) != 1):
            raise UnsupportedPart("constructive part layout differs from pinned stud/tube/cavity counts")
    residual = np.asarray(residual)
    outer = np.array([residual.reshape(-1, 3).min(0), residual.reshape(-1, 3).max(0)])
    cavity = np.asarray(open_cavity_walls[0]["bounds_m"]) if cut_ceiling_used else cavities[0]
    # Detect only this distinct path, then evaluate ORIGINAL decimal tokens
    # exactly. Existing nonprotruding recipes retain their old producer verbatim.
    if protruding_tube_family and any(f["primitive"] == "source/ldraw/p/stud4.dat" and
            (np.asarray(f["origin_m"])+np.asarray(f["basis_m_per_ldu"]) @ [0., -4., 0.])[2] < outer[0, 2]-1e-12
            for f in features):
        exact_source_affine = True
        features, residual, cavities, outer_walls, open_cavity_walls = [], [], [], [], []
        walk(entry["source"]["path"], np.array([[int(v)*Fraction(1, 2500) for v in row] for row in FRAME], dtype=object),
             np.zeros(3, dtype=object))
        residual = np.asarray(residual)
        outer = np.array([residual.reshape(-1, 3).min(0), residual.reshape(-1, 3).max(0)])
        cavity = np.asarray(open_cavity_walls[0]["bounds_m"]) if cut_ceiling_used else cavities[0]
    outer_layers, plain_shell_rejection, cut_ceiling_audit = None, None, None
    profile = np.empty((0, 2))
    if features:
        profile_points, exact_profile_points = [], []
        for line in (root/"source/ldraw/p/4-4cyli.dat").read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            if fields[:1] in (["3"], ["4"]):
                profile_points.extend(np.asarray(fields[2:], dtype=float).reshape(-1, 3)[:, [0, 2]])
                if exact_source_affine:
                    exact_profile_points.extend(tuple(Fraction(v) for v in xyz[[0, 2]]) for xyz in
                        np.array(fields[2:]).reshape(-1, 3))
        profile = np.unique(profile_points, axis=0)
        profile = profile[np.argsort(np.arctan2(profile[:, 1], profile[:, 0]))]
        if len(profile) != 16:
            raise UnsupportedPart("unsupported source radial facet count")
        if exact_source_affine:
            exact_profile = np.array(sorted(set(exact_profile_points)), dtype=object)
            numeric = np.asarray(exact_profile, dtype=float)
            exact_profile = exact_profile[np.argsort(np.arctan2(numeric[:, 1], numeric[:, 0]))]
            for feature in features:
                feature["exact_source_affine"]["radial_profile_raw_rationals"] = [[str(v) for v in row] for row in exact_profile]
    try:
        faces = _shell_faces(outer, cavity)
        coverage_faces = faces
        if cut_ceiling_used:
            coverage_faces, cut_ceiling_audit = _cut_ceiling_coverage_faces(faces, cavity, features, profile)
        coverage_error = _prove_shell_face_coverage(residual, coverage_faces)
    except UnsupportedPart as error:
        if not stepped_shell_family:
            raise
        plain_shell_rejection = str(error)
        if len(outer_walls) != 2 or not all(w["axis_aligned_vertical"] for w in outer_walls):
            raise UnsupportedPart("stepped shell needs exactly two axis-aligned positive pinned box4 wall instances") from error
        faces, outer_layers = _stepped_shell_faces([w["bounds_m"] for w in outer_walls], cavity)
        layer_points = np.asarray(outer_layers).reshape(-1, 3)
        if np.max(abs(np.array([layer_points.min(0), layer_points.max(0)])-outer)) > 1e-12:
            raise UnsupportedPart("stepped wall bounds do not cover expanded residual source bounds") from error
        coverage_faces = faces
        if cut_ceiling_used:
            coverage_faces, cut_ceiling_audit = _cut_ceiling_coverage_faces(faces, cavity, features, profile)
        coverage_error = _prove_shell_face_coverage(residual, coverage_faces)
    # Prove the open ends attach to the intended plate planes; arbitrary radial
    # primitives or free-floating uncapped cylinders cannot borrow this rule.
    from shapely.geometry import box
    footprints = []
    for feature in features:
        basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
        pin = feature.get("role") == "underside_pin"
        if np.max(abs(basis[:2, 1])) > 1e-12:
            raise UnsupportedPart("constructive underside pin axial direction is not body Z" if pin else
                                  "constructive stud/tube axial direction is not body Z")
        top_hollow = feature.get("role") == "top_hollow_stud"
        tube = bool(feature["inner_radius_ldu"]) and not top_hollow
        if exact_source_affine and tube:
            if len(exact_cavity_bounds) != 1 or Fraction(feature["exact_source_affine"]["origin_m"][2]) != exact_cavity_bounds[0][1][2]:
                raise UnsupportedPart("protruding source tube has a non-equivalent exact decimal ceiling attachment")
        if abs(origin[2]-(cavity[1, 2] if tube or pin else outer[1, 2])) > 1e-12:
            raise UnsupportedPart("constructive primitive does not attach to its shell plane")
        end = (_radial_source_transform([[0, -4, 0]], feature)[0] if feature.get("exact_source_affine")
               else origin+basis @ [0., -4., 0.])
        if tube and abs(end[2]-outer[0, 2]) > 1e-12:
            if not (protruding_tube_family and feature["primitive"] == "source/ldraw/p/stud4.dat"
                    and end[2] < outer[0, 2]-1e-12):
                raise UnsupportedPart("tube does not terminate at the open underside")
            # Preserve the actual positive source primitive's complete length.
            # Its pinned annular end at localY=-4 is real source material, not
            # a fabricated cap or a replacement support plane at the shell base.
            feature.update({"role": "protruding_underside_tube", "attachment_surface": "cavity_ceiling",
                "source_end_local_y_ldu": -4., "source_end_m": end.tolist(),
                "source_extent_below_shell_base_m": float(outer[0, 2]-end[2]),
                "source_annular_end_preserved": True, "clamped_or_stretched_to_shell_base": False})
        if pin and not cavity[0, 2]-1e-12 <= end[2] < origin[2]-1e-12:
            raise UnsupportedPart("underside pin must extend down from its ceiling attachment and end inside the cavity")
        if not tube and not pin and end[2] <= outer[1, 2]:
            raise UnsupportedPart("positive stud does not extend above the shell")
        if top_hollow and min(np.linalg.norm(basis[:, axis]) for axis in (0, 1, 2)) <= 0:
            raise UnsupportedPart("hollow top stud must have positive radial and axial dimensions")
        radial = np.column_stack((profile[:, 0], np.zeros(len(profile)), profile[:, 1]))*feature["outer_radius_ldu"]
        footprint = Polygon((radial @ basis.T+origin)[:, :2])
        container = cavity if tube or pin else outer
        if not box(*container[0, :2], *container[1, :2]).covers(footprint):
            raise UnsupportedPart("underside pin footprint escapes its cavity attachment face" if pin else
                                  "stud/tube footprint escapes its attachment face")
        heights = sorted((float(origin[2]), float(end[2])))
        for previous, interval in footprints:
            if min(heights[1], interval[1])-max(heights[0], interval[0]) > 1e-12 and footprint.intersection(previous).area > 1e-16:
                raise UnsupportedPart("radial primitive volumes overlap; disjoint mass integration is not valid")
        footprints.append((footprint, heights))
    triangles = np.concatenate([_closed_shell_triangles(faces), *[_closed_radial_primitive(profile, f) for f in features]])
    reference = {"method": "source_primitive_constructive_union_v1", "part_id": part_id,
        "scope": ("Distinct open-box4 cavity with explicit source-covered cut ceiling around actual material attachments; not a box5 relabel"
                  if cut_ceiling_used else
                  "Opt-in solid underside pins at actual cavity-ceiling attachments with exact plain/stepped shell; not arbitrary CSG"
                  if any(f.get("role") == "underside_pin" for f in features) else
                  "Opt-in stepped shell: exactly two nested rectangular wall layers with explicit groove shoulder; not arbitrary CSG"
                  if outer_layers is not None else
                  "Opt-in hollow-shell family: exact rectangular shell with optional pinned positive faceted studs/tubes; not arbitrary CSG"
                  if hollow_shell_family else
                  "Opt-in structural family: exact rectangular hollow shell plus pinned positive faceted studs/tubes; not arbitrary CSG"
                  if structural_family else "Explicit hash-pinned shell recipes only; not a universal LDraw material decoder"),
        "structural_family": structural_family, "hollow_shell_family": hollow_shell_family,
        "optional_radial_components": hollow_shell_family,
        "stepped_shell_family": stepped_shell_family, "stepped_shell_used": outer_layers is not None,
        "underside_pin_family": underside_pin_family,
        "cut_ceiling_family": cut_ceiling_family, "cut_ceiling_used": cut_ceiling_used,
        "cavity_source_convention": "open_box4_with_explicit_attachment_cut_ceiling" if cut_ceiling_used else "inverted_box5_with_source_ceiling_face",
        "observed_open_cavity_walls": open_cavity_walls[0] if cut_ceiling_used else None,
        "source_ceiling_coverage": cut_ceiling_audit,
        "positive_underside_pins": sum(f.get("role") == "underside_pin" for f in features),
        "protruding_tube_family": protruding_tube_family,
        "source_coordinate_evaluation": "original_decimal_rationals_then_one_SI_float" if exact_source_affine else "unchanged_legacy_float_affine",
        "exact_source_cavity_bounds_m": [[[str(v) for v in row] for row in bounds] for bounds in exact_cavity_bounds] if exact_source_affine else None,
        "positive_protruding_underside_tubes": sum(f.get("role") == "protruding_underside_tube" for f in features),
        "source_material_bounds_m": [triangles.reshape(-1, 3).min(0).tolist(), triangles.reshape(-1, 3).max(0).tolist()],
        "placement_bounds_contract": "full material/source component bounds, never shell base or substituted support plane",
        "top_hollow_stud_family": top_hollow_stud_family,
        "positive_top_hollow_studs": sum(f.get("role") == "top_hollow_stud" for f in features),
        "top_hollow_stud_roof_contract": "full actual source-covered roof, including bore floor; no fabricated material" if any(
            f.get("role") == "top_hollow_stud" for f in features) else None,
        "outer_layers_m": outer_layers, "source_outer_wall_instances": outer_walls if outer_layers else [],
        "plain_shell_rejection": plain_shell_rejection,
        "outer_bounds_m": outer.tolist(), "cavity_bounds_m": cavity.tolist(),
        "features": features, "source_radial_profile_xz": profile.tolist(),
        "source_dependencies": tree["dependencies"],
        "shell_surface_symmetric_difference_m2": coverage_error,
        "source_primitive_attachment_caps_added": len(features),
        "attachment_footprints_contained": True, "positive_components_volume_disjoint": True,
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


def constructive_cells(reference):
    """Disjoint shell slabs and faceted radial sectors, not a whole-part hull.

    This candidate construction is independent of the closed reference's face
    tessellation. Studs/tubes meet the shell at planes, with no volume overlap.
    """
    outer, cavity = np.asarray(reference["outer_bounds_m"]), np.asarray(reference["cavity_bounds_m"])
    cells = []

    def slab(low, high):
        # Retain shared corners verbatim. Re-centering separate boxes and then
        # adding half extents can introduce floating-point cracks at their joins.
        cells.append({"kind": "convex_hull", "vertices_m": [list(p) for p in itertools.product(*zip(low, high))],
                      "pose": {"xyz": [0., 0., 0.], "quat": [1., 0., 0., 0.]}})

    for layer in (np.asarray(b) for b in (reference.get("outer_layers_m") or [outer])):
        roof_lo = max(layer[0, 2], cavity[1, 2])
        if layer[1, 2] > roof_lo:
            slab([*layer[0, :2], roof_lo], layer[1])
        wall_hi = min(layer[1, 2], cavity[1, 2])
        if wall_hi > layer[0, 2]:
            for lo, hi in ((layer[0, 0], cavity[0, 0]), (cavity[1, 0], layer[1, 0])):
                slab([lo, layer[0, 1], layer[0, 2]], [hi, layer[1, 1], wall_hi])
            for lo, hi in ((layer[0, 1], cavity[0, 1]), (cavity[1, 1], layer[1, 1])):
                slab([cavity[0, 0], lo, layer[0, 2]], [cavity[1, 0], hi, wall_hi])
    profile = np.asarray(reference["source_radial_profile_xz"])
    for feature in reference["features"]:
        radial_profile, outer_r, inner_r, levels = _radial_source_coordinates(profile, feature)
        if inner_r:
            polygons = [np.array([radial_profile[i]*outer_r, radial_profile[(i+1) % len(radial_profile)]*outer_r,
                                  radial_profile[(i+1) % len(radial_profile)]*inner_r, radial_profile[i]*inner_r])
                        for i in range(len(radial_profile))]
        else:
            polygons = [radial_profile*outer_r]
        for polygon in polygons:
            local = np.array([[x, y, z] for y in levels for x, z in polygon])
            cells.append(shape_from_hull(_radial_source_transform(local, feature)))
    return cells


def nominal_solid_inertial(shapes, density_kg_m3=1050.):
    """Integrate disjoint convex cells as uniform nominal ABS, not measured mass.

    Tetrahedron second moments are integrated analytically. Overlapping cells
    would double-count mass; only the proven non-overlapping recipe uses this.
    """
    from scipy.spatial.transform import Rotation
    volume, first, second = 0., np.zeros(3), np.zeros((3, 3))
    for shape in shapes:
        points = shape_points(shape)
        hull = ConvexHull(points)
        interior = points.mean(0)
        for face in hull.simplices:
            vertices = np.vstack((interior, points[face]))
            v = abs(np.linalg.det((vertices[1:]-vertices[0]).T))/6
            total = vertices.sum(0)
            volume += v
            first += v*total/4
            second += v*(vertices.T @ vertices+np.outer(total, total))/20
    center = first/volume
    covariance = second/volume-np.outer(center, center)
    mass = density_kg_m3*volume
    tensor = mass*(np.trace(covariance)*np.eye(3)-covariance)
    diagonal, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    quat = Rotation.from_matrix(axes).as_quat(scalar_first=True)
    return {"mass_kg": mass, "center_of_mass_m": center.tolist(),
        "principal_axes_wxyz": quat.tolist(), "diagonal_kg_m2": diagonal.tolist(),
        "model": "nominal_uniform_ABS_disjoint_source_cells_exact_polyhedral_integration",
        "density_kg_m3": density_kg_m3, "solid_volume_m3": volume, "measured": False,
        "assumptions": ["Uniform nominal ABS 1050 kg/m^3; not measured or hardware calibrated",
            "Source polygon facets retained; print/colour has zero thickness and no mass",
            "Disjoint shell slabs and radial cells meet only at boundaries"]}


def _cavity_air_witness(reference):
    """Find source-semantic air, never choose a witness from candidate cells.

    A solid underside pin can occupy the cavity centre. Keep the old centre
    for old recipes; pin recipes independently require empty constructive
    membership AND zero closed-reference winding at a deterministic witness.
    """
    cavity = np.asarray(reference["cavity_bounds_m"])
    center = (cavity[0]+cavity[1])/2
    if not any(f.get("role") == "underside_pin" for f in reference["features"]):
        return center
    fractions = (.123456789, .314159265, .618033989, .876543211)
    candidates = itertools.chain([center],
        (cavity[0]+(cavity[1]-cavity[0])*np.array([x, y, z])
         for z in (.3713906764, .619047619, .80901699) for x in fractions for y in fractions))
    for point in candidates:
        if (not constructive_contains(reference, [point])[0]
                and abs(_solid_angle_winding(reference["triangles"], point)) < 1e-8):
            return point
    raise UnsupportedPart("no independently source-proved interior cavity-air witness for underside-pin recipe")


def source_material_probes(reference, shapes):
    """Recipe-relative shell/stud/void probes independent of collision generation."""
    outer, cavity = np.asarray(reference["outer_bounds_m"]), np.asarray(reference["cavity_bounds_m"])
    center = (cavity[0]+cavity[1])/2
    layers = [np.asarray(b) for b in (reference.get("outer_layers_m") or [outer])]
    wall_layer = next(b for b in layers if b[0, 2] <= center[2] <= b[1, 2])
    air_witness = _cavity_air_witness(reference)
    points = [("cavity_air", air_witness, False),
              ("top_plate", np.array([center[0], center[1], (cavity[1, 2]+outer[1, 2])/2]), True),
              ("side_wall", np.array([(wall_layer[0, 0]+cavity[0, 0])/2, center[1], center[2]]), True),
              ("exterior_air", outer[1]+.001, False)]
    if reference.get("outer_layers_m"):
        lower, upper = layers
        xy = [(lower[1, 0]+upper[1, 0])/2, (upper[0, 1]+upper[1, 1])/2]
        points.extend([("groove_inset_air", np.array([*xy, (lower[0, 2]+lower[1, 2])/2]), False),
                       ("shoulder_wall_material", np.array([*xy, (upper[0, 2]+upper[1, 2])/2]), True)])
    # Source-local witnesses distinguish solid pin cores from tube bore air.
    # The cavity-air witness above is independent of every candidate cell.
    for index, feature in enumerate(reference["features"]):
        basis, origin = np.asarray(feature["basis_m_per_ldu"]), np.asarray(feature["origin_m"])
        tube = bool(feature["inner_radius_ldu"])
        radius = (feature["outer_radius_ldu"]+feature["inner_radius_ldu"])/2 if tube else 1.
        points.append((f"feature_{index}_material", origin+basis @ [radius, -2., .1], True))
        if feature.get("role") == "underside_pin":
            points.extend([(f"feature_{index}_pin_core_material", origin+basis @ [.1, -2., .1], True),
                           (f"feature_{index}_pin_wall_positive", origin+basis @ [feature["outer_radius_ldu"]*.75, -2., .1], True),
                           (f"feature_{index}_pin_wall_negative", origin+basis @ [-feature["outer_radius_ldu"]*.75, -2., .1], True)])
        if tube:
            points.append((f"feature_{index}_bore_air", origin+basis @ [.1, -2., .1], False))
        if feature.get("role") == "protruding_underside_tube":
            end = origin+basis @ [0., -4., 0.]
            extension = outer[0, 2]-end[2]
            middle_z = (outer[0, 2]+end[2])/2
            def below_shell(radial, height):
                point = origin+basis @ [radial, 0., .1]
                point[2] = height
                return point
            points.extend([
                (f"feature_{index}_protruding_wall_material", below_shell(radius, middle_z), True),
                (f"feature_{index}_protruding_wall_opposite_material", below_shell(-radius, middle_z), True),
                (f"feature_{index}_protruding_bore_air", below_shell(.1, middle_z), False),
                (f"feature_{index}_protruding_exterior_air", below_shell(feature["outer_radius_ldu"]+1., middle_z), False),
                (f"feature_{index}_near_real_end_wall_material", below_shell(radius, end[2]+extension/10), True),
                (f"feature_{index}_near_real_end_bore_air", below_shell(.1, end[2]+extension/10), False),
                (f"feature_{index}_below_real_end_air", below_shell(radius, end[2]-extension/2), False)])
        if feature.get("role") == "top_hollow_stud":
            # Distinct blind top bore: the floor is defended by actual residual
            # roof coverage, not inferred from a primitive name or candidate.
            floor = origin+basis @ [.1, 0., .1]
            floor[2] = (outer[1, 2]+cavity[1, 2])/2
            points.extend([(f"feature_{index}_top_bore_floor_material", floor, True),
                (f"feature_{index}_top_bore_near_open_end_air", origin+basis @ [.1, -3.9, .1], False),
                (f"feature_{index}_above_open_top_air", origin+basis @ [.1, -4.1, .1], False),
                (f"feature_{index}_annular_end_wall_material", origin+basis @ [5., -3.9, .1], True)])
    hulls = [ConvexHull(shape_points(s)).equations for s in shapes]
    result = []
    for label, point, expected in points:
        semantic = constructive_contains(reference, [point])[0]
        candidate = any(np.all(h[:, :3] @ point+h[:, 3] < 1e-12) for h in hulls)
        winding = _solid_angle_winding(reference["triangles"], point)
        result.append({"label": label, "point_m": point.tolist(), "expected_material": expected,
            "source_constructive_material": semantic, "candidate_material": bool(candidate),
            "closed_reference_winding": winding,
            "passed": bool(semantic == expected and candidate == expected and abs(winding-int(expected)) < 1e-8)})
    audit = {"status": "passed" if all(p["passed"] for p in result) else "failed", "probes": result}
    if any(f.get("role") == "underside_pin" for f in reference["features"]):
        audit["cavity_air_witness_method"] = "source_semantic_empty_and_closed_reference_winding_zero; not_candidate_geometry"
    return audit


def source_surface(catalog_root, entry):
    """Expand original faces/colours, including repeated affine instances.

    This is appearance and source-closure evidence, NOT authoritative material
    occupancy: uncut attachment faces can make the original soup non-manifold.
    """
    tree = provenance_tree(catalog_root, entry)
    edges = {(r["parent"], r["line"]): r for r in tree["references"]}
    triangles, colours = [], []

    def walk(path, basis, origin, colour="16", invert=False):
        clockwise = False
        for number, line in enumerate(within(catalog_root, path).read_text(encoding="utf-8-sig").splitlines(), 1):
            fields = line.split()
            if fields[:2] == ["0", "BFC"] and "CW" in fields:
                clockwise = True
            elif fields[:2] == ["0", "BFC"] and "CCW" in fields:
                clockwise = False
            elif fields[:1] == ["1"]:
                ref = edges[path, number]
                matrix = np.asarray(ref["matrix"])
                walk(ref["child"], basis @ matrix, origin+basis @ np.asarray(ref["translation_ldu"]),
                     colour if ref["color"] == "16" else ref["color"], invert ^ ref["bfc_invertnext"])
            elif fields[:1] in (["3"], ["4"]):
                points = np.asarray(fields[2:], dtype=float).reshape(-1, 3) @ basis.T+origin
                for indices in ((0, 1, 2),) if len(points) == 3 else ((0, 1, 2), (0, 2, 3)):
                    tri = points[list(indices)]
                    if clockwise ^ invert ^ (np.linalg.det(basis) < 0):
                        tri = tri[[0, 2, 1]]
                    triangles.append(tri)
                    colours.append(colour if fields[1] == "16" else fields[1])
    walk(entry["source"]["path"], np.asarray(FRAME)*LDU, np.zeros(3))
    return np.asarray(triangles), colours


def surface_edge_incidence(triangles):
    """Coordinate-welded diagnostic only; not a material or manifold proof."""
    _, ids = np.unique(np.round(np.asarray(triangles).reshape(-1, 3), 12), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {"triangle_count": len(triangles), "edge_incidence_counts": dict(Counter(map(int, counts))),
        "all_edges_incident_twice": bool(np.all(counts == 2)), "coordinate_weld_m": 1e-12,
        "limitation": "T-junctions and intersecting uncut attachment faces need separate source-semantic proof"}


def convert_source_only(catalog_root, entry, *, maximum_samples=43, structural_family=False, hollow_shell_family=False,
                        stepped_shell_family=False, underside_pin_family=False, cut_ceiling_family=False,
                        top_hollow_stud_family=False, protruding_tube_family=False):
    """Direct source conversion, guarded by source closure/coverage, never alias ID."""
    if (not structural_family and entry["part_id"] not in SOURCE_ONLY_PARTS) or entry.get("mjcf"):
        raise UnsupportedPart("no guarded direct-source recipe for this source-only part")
    reference = source_primitive_reference(catalog_root, entry, structural_family=structural_family,
                                           hollow_shell_family=hollow_shell_family, stepped_shell_family=stepped_shell_family,
                                           underside_pin_family=underside_pin_family, cut_ceiling_family=cut_ceiling_family,
                                           top_hollow_stud_family=top_hollow_stud_family,
                                           protruding_tube_family=protruding_tube_family)
    shapes = constructive_cells(reference)
    closure = surface_edge_incidence(reference["triangles"])
    if not closure["all_edges_incident_twice"]:
        raise UnsupportedPart("constructive material components are not closed")
    surface, colours = source_surface(catalog_root, entry)
    geometry = validate_geometry(shapes, reference["triangles"], maximum_samples=maximum_samples)
    probes = source_material_probes(reference, shapes)
    if probes["status"] != "passed":
        geometry["status"] = "failed"
        geometry["failures"].append("independent source material/void probes failed")
    tree = provenance_tree(catalog_root, entry)
    # Recheck dependencies after conversion to reject concurrent source changes.
    for dependency in reference["source_dependencies"]:
        if digest(within(catalog_root, dependency["path"])) != dependency["sha256"]:
            raise UnsupportedPart("source dependency changed during direct conversion")
    part = {"schema": SCHEMA, "schema_version": 1, "part_id": entry["part_id"],
        "description": entry["description"], "family": entry.get("family"),
        "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
        "frame": {"up": "+Z", "handedness": "right", "ldraw_to_body": FRAME, "metres_per_ldu": LDU},
        "inertial": nominal_solid_inertial(shapes),
        "material": {"density_kg_m3": 1050., "friction": .5, "measured": False,
            "assumption": "Nominal ABS and uncalibrated scalar friction; print/colour appearance only"},
        "shapes": shapes,
        "appearance": {"decoration": entry.get("decoration"), "source": entry["source"],
            "surface_triangles_m": surface.tolist(), "surface_colours_ldraw": colours,
            "base_part_id": entry.get("base_part_id"), "base_part_relationship": entry.get("base_part_relationship"),
            "model": "Original coloured/printed source graph retained; no print thickness in solid physics"},
        "representation": {"method": "direct_ldraw_guarded_shell_and_radial_cells",
            "historical_status": entry["status"], "whole_part_convex_hull": False,
            "native_arbitrary_tube": False, "shape_counts": dict(Counter(s["kind"] for s in shapes))},
        "provenance": {"source": entry["source"], "authors": entry.get("authors", []),
            "licenses": entry.get("licenses", []), "canonical_xml_sha256": None, **tree},
        "validation": {"geometry": geometry, "material_probes": probes,
            "raw_source_surface": surface_edge_incidence(surface),
            "raw_surface_comparison": {"status": "not_used_nonclosed_source",
                "reason": "Raw attachment/decoration surfaces are retained as appearance, not assumed closed material"},
            "closed_material_components": closure,
            "material_reference": {k: v for k, v in reference.items() if k != "triangles"},
            "rust_dynamics": {"status": "not_run"}}}
    validate_manifest(part)
    return part


class SourceClosureIndex:
    """Hash actual dependency closures once; grammar filtering is not admission.

    Source-only records do not generally contain precomputed dependency hashes.
    The index binds every observed dependency and reference occurrence through
    a Merkle-style closure digest. Root hashes must match the source catalog.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.nodes, self.closures, self.grammars = {}, {}, {}

    def node(self, relative):
        if relative in self.nodes:
            return self.nodes[relative]
        path = within(self.root, relative)
        raw = path.read_bytes()
        lines = raw.decode("utf-8-sig").splitlines()
        references, negative, triangles = [], False, 0
        for number, line in enumerate(lines, 1):
            fields = line.split()
            if fields[:3] == ["0", "BFC", "INVERTNEXT"]:
                negative = True
            elif fields[:1] == ["1"]:
                if len(fields) < 15:
                    raise UnsupportedPart(f"malformed LDraw reference {relative}:{number}")
                vector(" ".join(fields[2:14]), 12)
                name = " ".join(fields[14:]).replace("\\", "/").lower()
                candidates = [within(self.root/"source/ldraw", f"{folder}/{name}") for folder in ("parts", "p")]
                target = next((p for p in candidates if p.is_file()), None)
                if target is None:
                    raise UnsupportedPart(f"missing LDraw dependency {name}")
                references.append({"child": str(target.relative_to(self.root)), "line": number, "negative": negative})
                negative = False
            elif fields[:1] in (["3"], ["4"]):
                expected = 11 if fields[0] == "3" else 14
                if len(fields) != expected:
                    raise UnsupportedPart(f"malformed source face {relative}:{number}")
                vector(" ".join(fields[2:]), expected-2)
                triangles += 1 if fields[0] == "3" else 2
        result = {"sha256": hashlib.sha256(raw).hexdigest(), "references": references,
            "raw_triangles": triangles, "texmap": any("!TEXMAP" in line for line in lines)}
        self.nodes[relative] = result
        return result

    def closure(self, path, chain=()):
        if path in chain:
            raise UnsupportedPart(f"cyclic LDraw dependency {path}")
        if path in self.closures:
            return self.closures[path]
        node = self.node(path)
        children = [self.closure(r["child"], (*chain, path)) for r in node["references"]]
        result = {"sha256": hashlib.sha256(json.dumps({"source_sha256": node["sha256"],
            "children_in_source_reference_order": [c["sha256"] for c in children]}, sort_keys=True).encode()).hexdigest(),
            "texmap": node["texmap"] or any(c["texmap"] for c in children)}
        self.closures[path] = result
        return result

    def grammar(self, path, negative=False, *, underside_pin_family=False, cut_ceiling_family=False,
                top_hollow_stud_family=False):
        key = path, negative, underside_pin_family, cut_ceiling_family, top_hollow_stud_family
        if key in self.grammars:
            return self.grammars[key]
        node = self.node(path)
        pin = underside_pin_family and path == UNDERSIDE_PIN_PRIMITIVE[0]
        top_hollow = top_hollow_stud_family and path == TOP_HOLLOW_STUD_PRIMITIVE[0]
        if path in ("source/ldraw/p/stud.dat", "source/ldraw/p/stud4.dat") or pin or top_hollow:
            result = {"studs": int(path.endswith("/stud.dat")), "tubes": int(path.endswith("/stud4.dat")),
                      "underside_pins": int(pin), "top_hollow_studs": int(top_hollow), "cavities": 0, "open_wall_cavities": 0,
                      "negative_radial": int(negative), "residual_triangles": 0}
        else:
            result = {"studs": 0, "tubes": 0, "underside_pins": 0, "top_hollow_studs": 0,
                "cavities": int(path == "source/ldraw/p/box5.dat" and negative),
                "open_wall_cavities": int(cut_ceiling_family and path == STEPPED_WALL_PRIMITIVE[0] and negative),
                "negative_radial": 0, "residual_triangles": node["raw_triangles"]}
            for ref in node["references"]:
                child = self.grammar(ref["child"], negative ^ ref["negative"], underside_pin_family=underside_pin_family,
                                     cut_ceiling_family=cut_ceiling_family, top_hollow_stud_family=top_hollow_stud_family)
                for name in result:
                    result[name] += child[name]
        self.grammars[key] = result
        return result

    def classify(self, entry, *, hollow_shell_family=False, underside_pin_family=False, cut_ceiling_family=False,
                 top_hollow_stud_family=False):
        path = entry["source"]["path"]
        closure = self.closure(path)
        if self.node(path)["sha256"] != entry["source"]["sha256"]:
            raise UnsupportedPart("root source hash differs from catalog")
        grammar = self.grammar(path, underside_pin_family=underside_pin_family, cut_ceiling_family=cut_ceiling_family,
                               top_hollow_stud_family=top_hollow_stud_family)
        cut_candidate = bool(cut_ceiling_family and grammar["cavities"] == 0 and grammar["open_wall_cavities"] == 1)
        cavity_allowed = grammar["cavities"] == 1 or cut_candidate
        reason = ("unsupported_sticker_material_contract" if entry.get("decoration") == "sticker" else
                  "unsupported_textured_appearance" if closure["texmap"] else
                  ("negative_stud_tube_or_pin" if underside_pin_family else "negative_stud_or_tube") if grammar["negative_radial"] else
                  "no_positive_standard_stud" if not hollow_shell_family and not grammar["studs"] else
                  ("requires_one_box5_or_distinct_one_open_box4_cut_cavity" if cut_ceiling_family else
                   "requires_exactly_one_inverted_box5_cavity") if not cavity_allowed else
                  "cut_ceiling_requires_known_positive_cavity_attachments" if cut_candidate and not (grammar["tubes"]+grammar["underside_pins"]) else
                  "exceeds_512_radial_components" if grammar["studs"]+grammar["tubes"]+grammar["underside_pins"]+grammar["top_hollow_studs"] > 512 else
                  "exceeds_20000_residual_triangles" if grammar["residual_triangles"] > 20000 else
                  "structural_proof_pending")
        return {"part_id": entry["part_id"], "description": entry.get("description"),
            "root_source_sha256": entry["source"]["sha256"], "closure_sha256": closure["sha256"],
            "status": "pending" if reason == "structural_proof_pending" else "unsupported_grammar",
            "reason": reason, "grammar": grammar}


def structural_family_summary(reference):
    """Group proved material geometry only; never merge appearance identities.

    The 1pm key rounding is a grouping convention, not a geometry acceptance
    tolerance. Admission still requires exact source-face coverage and the
    unchanged sampled validator in a separate end-to-end conversion.
    """
    closure = surface_edge_incidence(reference["triangles"])
    if not closure["all_edges_incident_twice"]:
        raise UnsupportedPart("constructive material components are not closed")
    cells = constructive_cells(reference)
    canonical_cells = sorted([sorted(map(list, np.round(shape_points(cell), 12))) for cell in cells])
    family_key = hashlib.sha256(json.dumps(canonical_cells, separators=(",", ":")).encode()).hexdigest()
    return {"physical_geometry_family_key": family_key,
        "family_key_coordinate_rounding_m": 1e-12,
        "outer_bounds_m": reference["outer_bounds_m"], "cavity_bounds_m": reference["cavity_bounds_m"],
        "positive_studs": sum(not f["inner_radius_ldu"] and f.get("role") != "underside_pin" for f in reference["features"]),
        "positive_tubes": sum(bool(f["inner_radius_ldu"]) and f.get("role") != "top_hollow_stud" for f in reference["features"]),
        "positive_underside_pins": sum(f.get("role") == "underside_pin" for f in reference["features"]),
        "positive_top_hollow_studs": sum(f.get("role") == "top_hollow_stud" for f in reference["features"]),
        "positive_protruding_underside_tubes": sum(f.get("role") == "protruding_underside_tube" for f in reference["features"]),
        "source_material_bounds_m": reference.get("source_material_bounds_m"),
        "convex_cells": len(cells), "closed_material_components": closure,
        "stepped_shell_used": reference.get("stepped_shell_used", False), "outer_layers_m": reference.get("outer_layers_m"),
        "cut_ceiling_used": reference.get("cut_ceiling_used", False),
        "cavity_source_convention": reference.get("cavity_source_convention", "inverted_box5_with_source_ceiling_face"),
        "shell_surface_symmetric_difference_m2": reference["shell_surface_symmetric_difference_m2"],
        "sampled_geometry": "not_run", "rust_import": "not_run", "physical_qualification": "not_run"}
