"""CPU geometry tests; optional actual-Rust import/settle integration below."""
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from so101.rust_catalog import (
    FRAME, IDENTITY, LDU, SCHEMA, UnsupportedPart, atomic_json, decode_solids,
    digest, inventory, provenance_tree, rotation, shape_points, staging_lock,
    validate_geometry, validate_manifest, within,
)


def box_shape():
    return {"kind": "box", "half_extents_m": [.004, .003, .002], "pose": copy.deepcopy(IDENTITY)}


def part_fixture():
    return {"schema": SCHEMA, "schema_version": 1, "part_id": "test",
        "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
        "frame": {"up": "+Z", "handedness": "right", "ldraw_to_body": FRAME, "metres_per_ldu": LDU},
        "inertial": {"mass_kg": .001, "center_of_mass_m": [0., 0., 0.],
            "principal_axes_wxyz": [1., 0., 0., 0.], "diagonal_kg_m2": [1e-8, 1e-8, 1e-8],
            "model": "synthetic_test"},
        "material": {"density_kg_m3": 1050, "friction": .5, "measured": False},
        "shapes": [box_shape()], "provenance": {"fixture": "synthetic_box"}}


def ring():
    count, outer, inner, half = 16, .004, .002, .003
    theta = np.arange(count)*2*np.pi/count
    def point(radius, i, z):
        return [radius*np.cos(theta[i % count]), radius*np.sin(theta[i % count]), z]
    shapes, triangles = [], []
    for i in range(count):
        points = np.array([point(r, j, z) for z in (-half, half) for r, j in
                           ((outer, i), (outer, i+1), (inner, i+1), (inner, i))])
        shapes.append({"kind": "convex_hull", "vertices_m": points.tolist(), "pose": copy.deepcopy(IDENTITY)})
        # Outer, inner, top and bottom; deliberately omit the radial cell walls.
        for face in ((0, 1, 5, 4), (3, 7, 6, 2), (4, 5, 6, 7), (0, 3, 2, 1)):
            a, b, c, d = points[list(face)]
            triangles.extend(([a, b, c], [a, c, d]))
    return shapes, np.asarray(triangles)


def test_frame_units_handedness():
    r = np.asarray(FRAME)
    np.testing.assert_array_equal(r @ [0, 1, 0], [0, 0, -1])
    assert np.linalg.det(r) == 1
    assert 20*LDU == .008
    validate_manifest(part_fixture())


@pytest.mark.parametrize("mutation", ["units", "scale", "frame", "mass", "inertia", "quat", "nan"])
def test_bad_manifest_fails_closed(mutation):
    part = part_fixture()
    if mutation == "units": part["units"]["length"] = "mm"
    if mutation == "scale": part["frame"]["metres_per_ldu"] = .4
    if mutation == "frame": part["frame"]["up"] = "+Y"
    if mutation == "mass": part["inertial"]["mass_kg"] = -1
    if mutation == "inertia": part["inertial"]["diagonal_kg_m2"] = [1., 1., 10.]
    if mutation == "quat": part["shapes"][0]["pose"]["quat"] = [2, 0, 0, 0]
    if mutation == "nan": part["shapes"][0]["half_extents_m"][0] = float("nan")
    with pytest.raises(UnsupportedPart): validate_manifest(part)


def test_transform_not_lost():
    s = box_shape()
    s["pose"] = {"xyz": [.01, .02, -.03], "quat": [np.sqrt(.5), 0, 0, np.sqrt(.5)]}
    points = shape_points(s)
    np.testing.assert_allclose(points.min(0), [.007, .016, -.032])
    np.testing.assert_allclose(points.max(0), [.013, .024, -.028])


def test_hollow_material_sections_preserve_bore():
    shapes, triangles = ring()
    good = validate_geometry(shapes, triangles, maximum_samples=17)
    assert good["status"] == "passed_sampled", good["failures"]
    assert any(r["source_holes"] for r in good["axes"]["Z"]["samples"])
    # The outer convex hull has the right external dimensions but fills the
    # bore. This is the regression a bbox-only or load-only test misses.
    filled = [{"kind": "convex_hull", "vertices_m": np.vstack([shape_points(s) for s in shapes]).tolist(),
               "pose": copy.deepcopy(IDENTITY)}]
    bad = validate_geometry(filled, triangles, maximum_samples=17)
    assert bad["status"] == "failed"
    assert "Z cavity/hole topology mismatch" in bad["failures"]
    assert bad["axes"]["Z"]["maximum_sampled_added_material_m2"] > 1e-5


def test_vertex_planes_not_sampled():
    shapes, triangles = ring()
    report = validate_geometry(shapes, triangles, maximum_samples=17)
    for axis, key in enumerate("XYZ"):
        levels = np.unique(triangles[:, :, axis])
        for row in report["axes"][key]["samples"]:
            assert np.min(abs(levels-row["height_m"])) > 1e-12


def test_wrong_geometry_units_rejected():
    shapes, triangles = ring()
    for s in shapes: s["vertices_m"] = (np.array(s["vertices_m"])*1000).tolist()
    with pytest.raises(UnsupportedPart, match="bounds disagree"):
        validate_geometry(shapes, triangles)


def test_native_annulus_is_not_solid_cylinder():
    with pytest.raises(UnsupportedPart, match="annular_tube"):
        shape_points({"kind": "annular_tube", "radius_m": .004, "inner_radius_m": .002,
                      "half_length_m": .003, "pose": IDENTITY})


def write_mjcf(path):
    points = shape_points(box_shape())
    hull = ConvexHull(points)
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    for name in ("solid_0", "visual_0"):
        attrs = {"name": name, "vertex": " ".join(str(x) for x in points.ravel())}
        if name == "visual_0": attrs["face"] = " ".join(str(x) for x in hull.simplices.ravel())
        ET.SubElement(asset, "mesh", **attrs)
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="part")
    ET.SubElement(body, "inertial", pos="0 0 0", mass=".001", diaginertia="1e-8 1e-8 1e-8")
    ET.SubElement(body, "geom", name="solid_0", type="mesh", mesh="solid_0", pos=".01 .02 -.03",
                  quat=f"{np.sqrt(.5)} 0 0 {np.sqrt(.5)}")
    ET.SubElement(body, "geom", name="visual", type="mesh", mesh="visual_0", contype="0", conaffinity="0")
    ET.ElementTree(root).write(path)
    return root


def test_decode_inline_exact_box_and_transform(tmp_path):
    path = tmp_path / "part.xml"
    write_mjcf(path)
    shapes, triangles, inertial = decode_solids(path)
    assert shapes[0]["kind"] == "box"
    np.testing.assert_allclose(shape_points(shapes[0]).min(0), [.007, .016, -.032])
    assert triangles.shape == (12, 3, 3)
    assert inertial["model"] == "historical_bounding_box_approximation"


@pytest.mark.parametrize("field,value", [("euler", "0 0 0"), ("class", "hidden-default")])
def test_decoder_does_not_ignore_unknown_transforms(tmp_path, field, value):
    path = tmp_path / "part.xml"
    root = write_mjcf(path)
    root.find("worldbody/body/geom").set(field, value)
    ET.ElementTree(root).write(path)
    with pytest.raises(UnsupportedPart): decode_solids(path)


def test_surface_prisms_not_promoted(tmp_path):
    path = tmp_path / "part.xml"
    root = write_mjcf(path)
    root.find("worldbody/body/geom").set("name", "collision_0")
    ET.ElementTree(root).write(path)
    with pytest.raises(UnsupportedPart, match="surface-prism"): decode_solids(path)


def test_provenance_preserves_mirror_affine_license_hash(tmp_path):
    root = tmp_path / "source/ldraw/parts"
    root.mkdir(parents=True)
    (root / "a.dat").write_text("0 Author: A\n0 !LICENSE CC BY 4.0\n0 BFC INVERTNEXT\n1 16 20 3 4 -1 0 0 0 2 0 0 0 1 b.dat\n")
    (root / "b.dat").write_text("0 Author: B\n0 !LICENSE CC BY 2.0\n")
    entry = {"source": {"path": "source/ldraw/parts/a.dat", "sha256": digest(root / "a.dat")}}
    tree = provenance_tree(tmp_path, entry)
    assert len(tree["dependencies"]) == 2
    ref = tree["references"][0]
    assert ref["translation_ldu"] == [20, 3, 4]
    assert ref["matrix"] == [[-1, 0, 0], [0, 2, 0], [0, 0, 1]]
    assert ref["bfc_invertnext"]
    assert tree["dependencies"][1]["credits"] == ["0 Author: B", "0 !LICENSE CC BY 2.0"]
    (root / "a.dat").write_text("changed")
    with pytest.raises(UnsupportedPart, match="hash mismatch"): provenance_tree(tmp_path, entry)


def test_inventory_denominator_includes_missing_and_source_only(tmp_path):
    catalog = tmp_path / "catalog.json"
    (tmp_path / "available.xml").write_text("xml")
    rows = [{"part_id": "one", "status": "imported"},
            {"part_id": "two", "status": "verified", "mjcf": "available.xml"},
            {"part_id": "three", "status": "unavailable", "mjcf": "missing.xml"}]
    atomic_json(catalog, {"parts": rows})
    report, _ = inventory(catalog, tmp_path / "solids")
    assert report["denominator"] == 3
    assert report["canonical_xml_present"] == 1
    assert report["canonical_xml_declared"] == 2
    assert len(report["parts"]) == 3
    rows.append(rows[0])
    atomic_json(catalog, {"parts": rows})
    with pytest.raises(UnsupportedPart, match="duplicate"): inventory(catalog, tmp_path / "solids")


def test_path_escape_and_atomic_readability(tmp_path):
    with pytest.raises(UnsupportedPart): within(tmp_path, "../escape")
    path = tmp_path / "out/data.json"
    atomic_json(path, {"ok": True})
    assert path.stat().st_mode & 0o777 == 0o644
    assert json.loads(path.read_text()) == {"ok": True}
    with staging_lock(tmp_path / "release"):
        with pytest.raises(BlockingIOError):
            with staging_lock(tmp_path / "release"): pass


def test_actual_rust_manifest_import_drop_and_settlement():
    legophys = pytest.importorskip("legophys")
    if not hasattr(legophys.World, "from_catalog_part"):
        pytest.skip("coordinated generic Rust loader not installed")
    from so101.rust_catalog import rust_drop_check
    p = part_fixture()
    p["validation"] = {"geometry": {"status": "passed_sampled", "bounds_m": [[-.004, -.003, -.002], [.004, .003, .002]]}}
    result = rust_drop_check(p, duration_s=4)
    assert result["import_status"] == "passed"
    assert result["finite"]
    assert result["table_support_error_m"] < 1e-4
    assert result["settled"], result


def test_ignored_bore_metadata_rejected():
    p = part_fixture()
    p["shapes"][0]["inner_radius_m"] = .001
    with pytest.raises(UnsupportedPart, match="fields"):
        validate_manifest(p)


def test_new_reconstruction_preserves_axis_aligned_box_exactly():
    from so101.rust_catalog import shape_from_hull
    p = shape_points(box_shape())
    shape = shape_from_hull(p)
    assert shape["kind"] == "box"
    np.testing.assert_array_equal(np.sort(shape_points(shape), axis=0), np.sort(p, axis=0))
    # A missing corner is not a box: promoting its bbox would add material.
    assert shape_from_hull(p[:-1])["kind"] == "convex_hull"


def test_driver_inventory_resume_and_configuration_guard(tmp_path):
    import os
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    catalog = tmp_path / "canonical/catalog.json"
    solids = tmp_path / "solids/catalog.json"
    output = tmp_path / "staged"
    atomic_json(catalog, {"parts": [{"part_id": "one", "status": "imported"}]})
    atomic_json(solids, {"parts": []})
    command = [sys.executable, str(root / "scripts/migrate_rust_catalog.py"), "--catalog", str(catalog),
               "--solid-root", str(solids.parent), "--output", str(output), "--inventory-only"]
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    for _ in range(2):
        run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stderr
    coverage = json.loads((output / "coverage.json").read_text())
    assert coverage["denominator"] == 1
    assert coverage["migration_status_counts"] == {"unsupported": 1}
    assert not coverage["canonical_pointer_changed"]
    changed = subprocess.run(command+["--maximum-samples", "17"], env=env, capture_output=True, text=True, timeout=30)
    assert changed.returncode != 0
    assert "immutable release configuration changed" in changed.stderr


def test_actual_staged_part_receipts_if_requested():
    import os
    path = os.environ.get("RUST_CATALOG_STAGING")
    if path is None:
        pytest.skip("set RUST_CATALOG_STAGING to verify a real staged release")
    root = Path(path)
    report = json.loads((root / "coverage.json").read_text())
    assert report["denominator"] == len(report["parts"]) == len({p["part_id"] for p in report["parts"]})
    checked = 0
    for receipt_path in (root / "receipts").glob("*.json"):
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("asset"):
            assert digest(root / receipt["asset"]) == receipt["asset_sha256"]
            part = json.loads((root / receipt["asset"]).read_text())
            validate_manifest(part)
        if receipt.get("rust_check"):
            assert digest(root / receipt["rust_check"]) == receipt["rust_check_sha256"]
            check = json.loads((root / receipt["rust_check"]).read_text())
            assert check["part_manifest_sha256"] == receipt["asset_sha256"]
            assert check["import_status"] == "passed"
            if receipt["coverage"]["migration_status"] == "staged_checked":
                assert check["finite"] and check["settled"] and check["drop_status"] == "passed"
                assert check["table_support_error_m"] < 1e-4
                checked += 1
    assert checked == sum(p["migration_status"] == "staged_checked" for p in report["parts"])
    assert checked > 0


@pytest.mark.parametrize("mutation,reason", [("asset", "asset hash"), ("units", "frame/units"), ("visual", "retained body frame")])
def test_conversion_checks_canonical_identity_before_geometry(tmp_path, mutation, reason):
    from so101.rust_catalog import convert_part
    path = tmp_path / "part.xml"
    root = write_mjcf(path)
    entry = {"part_id": "unit", "mjcf": "part.xml", "assets": [{"path": "part.xml", "sha256": digest(path)}],
             "geometry": {"metres_per_ldu": LDU, "frame_ldraw_to_mujoco": FRAME}}
    if mutation == "asset":
        path.write_text("changed")
    elif mutation == "units":
        entry["geometry"]["metres_per_ldu"] = .4
    else:
        root.find("worldbody/body/geom[@mesh='visual_0']").set("pos", "1 0 0")
        ET.ElementTree(root).write(path)
        entry["assets"][0]["sha256"] = digest(path)
    with pytest.raises(UnsupportedPart, match=reason):
        convert_part(tmp_path, entry, tmp_path / "solids")


def constructive_fixture():
    """Independent CAD-style shell+radial fixtures; no converted input reference."""
    from so101.rust_catalog import _shell_faces, _closed_shell_triangles, _closed_radial_primitive
    profile = np.array([[np.cos(a), np.sin(a)] for a in np.arange(16)*2*np.pi/16])
    outer = [[-.016, -.008, -.0096], [.016, .008, 0.]]
    cavity = [[-.0144, -.0064, -.0096], [.0144, .0064, -.0016]]
    features = []
    for x in (-.012, -.004, .004, .012):
        for y in (-.004, .004):
            features.append({"origin_m": [x, y, 0.], "basis_m_per_ldu": (np.asarray(FRAME)*LDU).tolist(),
                             "outer_radius_ldu": 6., "inner_radius_ldu": 0.})
    for x in (-.008, 0., .008):
        features.append({"origin_m": [x, 0., -.0016],
                         "basis_m_per_ldu": (np.asarray(FRAME) @ np.diag([1., -5., 1.])*LDU).tolist(),
                         "outer_radius_ldu": 8., "inner_radius_ldu": 6.})
    reference = {"outer_bounds_m": outer, "cavity_bounds_m": cavity,
                 "features": features, "source_radial_profile_xz": profile.tolist()}
    reference["triangles"] = np.concatenate([_closed_shell_triangles(_shell_faces(outer, cavity)),
        *[_closed_radial_primitive(profile, feature) for feature in features]])
    # Candidate assembled independently from five rectangular slabs, eight
    # polygonal stud prisms and forty-eight convex annulus sectors.
    candidates = []
    def cell(low, high):
        points = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        candidates.append({"kind": "convex_hull", "vertices_m": points.tolist(), "pose": copy.deepcopy(IDENTITY)})
    cell([-.016, -.008, -.0016], [.016, .008, 0.])
    for low, high in ((-.016, -.0144), (.0144, .016)):
        cell([low, -.008, -.0096], [high, .008, -.0016])
    for low, high in ((-.008, -.0064), (.0064, .008)):
        cell([-.0144, low, -.0096], [.0144, high, -.0016])
    for x in (-.012, -.004, .004, .012):
        for y in (-.004, .004):
            points = np.array([[x+a*.0024, y+b*.0024, z] for z in (0., .0016) for a, b in profile])
            candidates.append({"kind": "convex_hull", "vertices_m": points.tolist(), "pose": copy.deepcopy(IDENTITY)})
    for x in (-.008, 0., .008):
        for i in range(16):
            quad = np.array([profile[i]*.0032, profile[(i+1)%16]*.0032,
                             profile[(i+1)%16]*.0024, profile[i]*.0024])
            points = np.array([[x+a, b, z] for z in (-.0096, -.0016) for a, b in quad])
            candidates.append({"kind": "convex_hull", "vertices_m": points.tolist(), "pose": copy.deepcopy(IDENTITY)})
    return reference, candidates


def test_constructive_reference_passes_independently_assembled_sound_material():
    from so101.rust_catalog import constructive_contains, material_reference_audit, _solid_angle_winding
    reference, candidates = constructive_fixture()
    result = validate_geometry(candidates, reference["triangles"])
    assert result["status"] == "passed_sampled", result["failures"]
    audit = material_reference_audit(reference, reference["triangles"], candidates)
    assert audit["status"] == "passed", audit
    _, indices = np.unique(np.round(reference["triangles"].reshape(-1, 3), 12), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2), "every reference component must actually be closed"
    assert constructive_contains(reference, [[.0028, -.000111, -.0056], [.000111, .000111, -.0056]]) == [True, False]
    for p in audit["probes"]:
        assert _solid_angle_winding(reference["triangles"], p["point_m"]) == pytest.approx(int(p["expected_material"]), abs=1e-10)
        assert set(p["closed_reference_section_material"].values()) == {p["expected_material"]}


def test_constructive_reference_rejects_filled_bore_without_bbox_change():
    from so101.rust_catalog import material_reference_audit
    reference, candidates = constructive_fixture()
    # Fill just the central tube with a solid prism, not the whole part hull.
    profile = np.asarray(reference["source_radial_profile_xz"])
    fill = np.array([[a*.0024, b*.0024, z] for z in (-.0096, -.0016) for a, b in profile])
    candidates.append({"kind": "convex_hull", "vertices_m": fill.tolist(), "pose": copy.deepcopy(IDENTITY)})
    result = validate_geometry(candidates, reference["triangles"])
    assert result["status"] == "failed"
    assert result["axes"]["Z"]["hole_count_mismatch_samples"] > 0
    audit = material_reference_audit(reference, reference["triangles"], candidates)
    assert audit["status"] == "failed"
    assert next(p for p in audit["probes"] if p["label"] == "tube_bore_air")["candidate_material"]


def test_constructive_reference_rejects_wrong_subpart_translation():
    from so101.rust_catalog import material_reference_audit
    reference, candidates = constructive_fixture()
    # Move the central tube only; the whole-part bounds do not change.
    for candidate in candidates[13+16:13+32]:
        candidate["pose"]["xyz"][0] += .001
    result = validate_geometry(candidates, reference["triangles"])
    assert result["status"] == "failed"
    assert max(a["maximum_sampled_boundary_error_m"] for a in result["axes"].values()) > .00011
    assert material_reference_audit(reference, reference["triangles"], candidates)["status"] == "failed"


def test_constructive_reference_contract_is_not_arbitrary_part_name_or_hash(tmp_path):
    from so101.rust_catalog import source_primitive_reference
    with pytest.raises(UnsupportedPart, match="no source-primitive material contract"):
        source_primitive_reference(tmp_path, {"part_id": "3001", "source": {"sha256": "0"*64}})


@pytest.mark.parametrize("part_id", ["3001", "3020"])
def test_actual_source_reference_discrepancy_and_corrected_material(part_id):
    import os
    from so101.rust_catalog import convert_part, source_primitive_reference
    path = os.environ.get("RUST_CATALOG_SOURCE")
    if path is None:
        pytest.skip("set RUST_CATALOG_SOURCE for pinned real LDraw reference regression")
    root = Path(path)
    entries = json.loads((root / "catalog.json").read_text())["parts"]
    entry = next(p for p in entries if p["part_id"] == part_id)
    part = convert_part(root, entry, Path(__file__).resolve().parents[1] / "outputs/solid_catalog_sample_v5",
                        reconstruction_slice_m=.00005 if part_id == "3001" else None,
                        source_primitive_material=True)
    check = part["validation"]
    assert check["raw_surface_comparison"]["status"] == "failed"
    assert check["geometry"]["status"] == "passed_sampled", check["geometry"]["failures"]
    assert check["material_probes"]["status"] == "passed"
    assert check["material_reference"]["shell_surface_symmetric_difference_m2"] < 1e-16
    assert len(check["material_reference"]["features"]) == 11
    tube = next(p for p in check["material_probes"]["probes"] if p["label"] == "tube_wall")
    assert tube["raw_surface_section_material"] == {"X": True, "Y": False, "Z": True}
    assert abs(tube["raw_surface_solid_angle_winding"]-1) > .01
    assert tube["closed_reference_solid_angle_winding"] == pytest.approx(1., abs=1e-10)
    assert tube["closed_reference_section_material"] == {"X": True, "Y": True, "Z": True}
    # Source identity is checked before interpreting primitive semantics.
    wrong = copy.deepcopy(entry)
    wrong["source"]["sha256"] = "0"*64
    with pytest.raises(UnsupportedPart): source_primitive_reference(root, wrong)


def test_constructive_contract_refuses_changed_dependency_before_geometry(tmp_path, monkeypatch):
    import so101.rust_catalog as catalog
    tree = {"dependencies": [{"path": "source/ldraw/p/stud.dat", "sha256": "0"*64}], "references": []}
    monkeypatch.setattr(catalog, "provenance_tree", lambda *_: tree)
    with pytest.raises(UnsupportedPart, match="constructive primitive identity"):
        catalog.source_primitive_reference(tmp_path, {"part_id": "3001", "source": {"sha256": catalog.CONSTRUCTIVE_ROOTS["3001"]}})
