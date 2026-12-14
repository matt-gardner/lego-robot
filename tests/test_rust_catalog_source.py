"""Direct-source negative controls and optional real pinned LDraw integration."""
import copy
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from so101 import rust_catalog as rc


def test_nominal_polyhedral_inertia_matches_analytic_offset_box():
    shape = {"kind": "box", "half_extents_m": [.004, .003, .002],
             "pose": {"xyz": [.01, -.02, .03], "quat": [1., 0., 0., 0.]}}
    result = rc.nominal_solid_inertial([shape])
    mass = 1050*.008*.006*.004
    assert result["mass_kg"] == pytest.approx(mass, rel=1e-12)
    np.testing.assert_allclose(result["center_of_mass_m"], [.01, -.02, .03], atol=1e-15)
    axes = rc.rotation(result["principal_axes_wxyz"])
    tensor = axes @ np.diag(result["diagonal_kg_m2"]) @ axes.T
    expected = mass/12*np.diag([.006**2+.004**2, .008**2+.004**2, .008**2+.006**2])
    np.testing.assert_allclose(tensor, expected, rtol=1e-11, atol=1e-20)
    assert result["measured"] is False


@pytest.fixture(scope="module")
def source_catalog():
    value = os.environ.get("RUST_CATALOG_SOURCE")
    if not value:
        pytest.skip("set RUST_CATALOG_SOURCE to the real canonical pieces directory")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


@pytest.mark.parametrize("part_id,studs,tubes", [("302021", 8, 3), ("3024p01", 1, 0), ("3005pt0", 1, 0),
                                                ("3005pt1", 1, 0), ("3024p02", 1, 0), ("3024p03", 1, 0),
                                                ("3001p01", 8, 3), ("3001p02", 8, 3)])
def test_actual_direct_source_shell_material_appearance(source_catalog, part_id, studs, tubes):
    root, entries = source_catalog
    entry = entries[part_id]
    assert not entry.get("mjcf")
    part = rc.convert_source_only(root, entry)
    rc.validate_manifest(part)
    v = part["validation"]
    assert v["geometry"]["status"] == "passed_sampled", v["geometry"]["failures"]
    assert v["material_probes"]["status"] == "passed"
    assert v["raw_surface_comparison"]["status"] == "not_used_nonclosed_source"
    assert v["material_reference"]["attachment_footprints_contained"]
    assert v["material_reference"]["positive_components_volume_disjoint"]
    assert v["geometry"]["tolerance_m"] == .00011
    assert v["closed_material_components"]["all_edges_incident_twice"]
    # The source itself was inspected, not silently assumed to be a closed mesh.
    assert not v["raw_source_surface"]["all_edges_incident_twice"]
    features = v["material_reference"]["features"]
    assert len(features) == studs+tubes
    assert sum(bool(f["inner_radius_ldu"]) for f in features) == tubes
    assert v["material_reference"]["shell_surface_symmetric_difference_m2"] < 1e-16
    assert part["appearance"]["decoration"] == entry["decoration"]
    colours = part["appearance"]["surface_colours_ldraw"]
    assert len(colours) == len(part["appearance"]["surface_triangles_m"])
    if part_id == "302021":
        assert set(colours) == {"4"}
    else:
        assert len(set(colours)) >= 2
        printed = np.asarray(part["appearance"]["surface_triangles_m"])[np.asarray(colours) != "16"]
        # Every printed patch stays on the actual source front plane after
        # composed subpart transforms; it is not moved into the cavity or stud.
        if part_id in rc.SOURCE_ONLY_LARGE_BRICKS:
            # p02 decorates both long sides; these are faces, not bore caps.
            np.testing.assert_allclose(abs(printed[:, :, 1]), .008, atol=1e-14)
        else:
            np.testing.assert_allclose(printed[:, :, 1], -.004, atol=1e-14)
    if part_id == "3024p03":
        assert set(colours) == {"16", "0", "2", "4", "14", "15"}
    assert part["provenance"]["licenses"] == entry["licenses"]
    assert all(d["sha256"] == rc.digest(root/d["path"]) for d in part["provenance"]["dependencies"])
    assert part["representation"]["whole_part_convex_hull"] is False
    assert part["inertial"]["model"].startswith("nominal_uniform_ABS")
    # Bounds are the original source frame, not re-centred on the COM.
    assert v["geometry"]["bounds_m"][1][2] == pytest.approx(.0016)


@pytest.mark.parametrize("part_id", sorted(rc.SOURCE_ONLY_PARTS-{"3001d03"}))
def test_source_recipe_rejects_whole_part_hull(source_catalog, part_id):
    root, entries = source_catalog
    reference = rc.source_primitive_reference(root, entries[part_id])
    cells = rc.constructive_cells(reference)
    fill = {"kind": "convex_hull", "vertices_m": np.vstack([rc.shape_points(c) for c in cells]).tolist(),
            "pose": copy.deepcopy(rc.IDENTITY)}
    report = rc.validate_geometry([fill], reference["triangles"])
    assert report["status"] == "failed"
    assert rc.source_material_probes(reference, [fill])["status"] == "failed"


def test_source_recipe_rejects_filled_tube_and_moved_stud(source_catalog):
    root, entries = source_catalog
    reference = rc.source_primitive_reference(root, entries["302021"])
    cells = rc.constructive_cells(reference)
    # One central bore filled, unchanged whole-part bounds.
    tube = next(f for f in reference["features"] if f["inner_radius_ldu"] and abs(f["origin_m"][0]) < 1e-12)
    profile = np.asarray(reference["source_radial_profile_xz"])*tube["inner_radius_ldu"]
    local = np.array([[x, y, z] for y in (-4., 0.) for x, z in profile])
    fill = rc.shape_from_hull(local @ np.asarray(tube["basis_m_per_ldu"]).T+np.asarray(tube["origin_m"]))
    assert rc.validate_geometry(cells+[fill], reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, cells+[fill])["status"] == "failed"
    # Independent reference holds its source transform fixed while candidate moves.
    shifted = copy.deepcopy(cells)
    shifted[5]["pose"]["xyz"] = [.001, 0., 0.]
    assert rc.validate_geometry(shifted, reference["triangles"])["status"] == "failed"


def copy_source_tree(root, entry, destination):
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        target = destination/dependency["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], target)


def test_source_identity_missing_dependency_and_actual_face_coverage(source_catalog, tmp_path, monkeypatch):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3024p01"])
    copy_source_tree(root, entry, tmp_path)
    path = tmp_path/entry["source"]["path"]
    original = path.read_text()
    # Remove one printed front patch. Even with an explicitly accepted new root
    # hash, structural face coverage must reject the incomplete shell.
    path.write_text("\n".join(line for line in original.splitlines() if not line.startswith("4 0 ")))
    with pytest.raises(rc.UnsupportedPart, match="hash mismatch"):
        rc.convert_source_only(tmp_path, entry)
    entry["source"]["sha256"] = rc.digest(path)
    monkeypatch.setitem(rc.CONSTRUCTIVE_ROOTS, entry["part_id"], entry["source"]["sha256"])
    with pytest.raises(rc.UnsupportedPart, match="shell faces"):
        rc.convert_source_only(tmp_path, entry)
    with pytest.raises(rc.UnsupportedPart, match="shell faces"):
        rc.convert_source_only(tmp_path, entry, structural_family=True)
    path.write_text(original)
    entry["source"]["sha256"] = rc.digest(path)
    monkeypatch.setitem(rc.CONSTRUCTIVE_ROOTS, entry["part_id"], entry["source"]["sha256"])
    (tmp_path/"source/ldraw/p/stud.dat").unlink()
    with pytest.raises(rc.UnsupportedPart, match="missing LDraw dependency"):
        rc.convert_source_only(tmp_path, entry)


def test_structural_family_uses_actual_source_not_root_whitelist(source_catalog):
    root, entries = source_catalog
    assert "3005pt2" not in rc.CONSTRUCTIVE_ROOTS
    two = rc.source_primitive_reference(root, entries["3005pt2"], structural_family=True)
    zero = rc.source_primitive_reference(root, entries["3005pt0"], structural_family=True)
    assert rc.structural_family_summary(two)["physical_geometry_family_key"] == rc.structural_family_summary(zero)["physical_geometry_family_key"]
    assert two["shell_surface_symmetric_difference_m2"] < 1e-16
    assert two["structural_family"] is True
    assert two["positive_components_volume_disjoint"]
    # Changing alias metadata cannot supply or alter the material reference.
    alias = copy.deepcopy(entries["3005pt2"])
    alias["base_part_id"] = "invented_base"
    alias["part_id"] = "not_a_known_recipe"
    other = rc.source_primitive_reference(root, alias, structural_family=True)
    assert rc.structural_family_summary(other)["physical_geometry_family_key"] == rc.structural_family_summary(two)["physical_geometry_family_key"]


def test_structural_family_preserves_composed_mirror_translation_and_inertia(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3005pt2"])
    copy_source_tree(root, entry, tmp_path)
    wrapper = tmp_path/"source/ldraw/parts/wrapped.dat"
    wrapper.write_text("0 BFC CERTIFY CCW\n1 16 20 10 30 -1 0 0 0 1 0 0 0 1 3005pt2.dat\n")
    entry["part_id"] = "wrapped"
    entry["source"] = {"path": "source/ldraw/parts/wrapped.dat", "sha256": rc.digest(wrapper)}
    original = rc.convert_source_only(root, entries["3005pt2"], structural_family=True)
    transformed = rc.convert_source_only(tmp_path, entry, structural_family=True)
    assert transformed["validation"]["geometry"]["status"] == "passed_sampled"
    assert transformed["validation"]["material_probes"]["status"] == "passed"
    mirror, offset = np.diag([-1., 1., 1.]), np.asarray(rc.FRAME) @ np.array([20., 10., 30.])*rc.LDU
    old, new = original["inertial"], transformed["inertial"]
    assert new["mass_kg"] == pytest.approx(old["mass_kg"], rel=1e-12)
    np.testing.assert_allclose(new["center_of_mass_m"], mirror @ old["center_of_mass_m"]+offset, atol=1e-14)
    def tensor(inertial):
        axes = rc.rotation(inertial["principal_axes_wxyz"])
        return axes @ np.diag(inertial["diagonal_kg_m2"]) @ axes.T
    np.testing.assert_allclose(tensor(new), mirror @ tensor(old) @ mirror.T, rtol=1e-10, atol=1e-20)
    before = np.asarray(original["appearance"]["surface_triangles_m"])
    after = np.asarray(transformed["appearance"]["surface_triangles_m"])
    # Reflection reverses face orientation, not vertex positions or colour.
    np.testing.assert_allclose(np.sort(after.reshape(-1, 3), axis=0), np.sort((before @ mirror.T+offset).reshape(-1, 3), axis=0), atol=1e-14)
    assert transformed["appearance"]["surface_colours_ldraw"] == original["appearance"]["surface_colours_ldraw"]
    wrapper.write_text("1 16 20 10 30 1 .25 0 0 1 0 0 0 1 3005pt2.dat\n")
    entry["source"]["sha256"] = rc.digest(wrapper)
    with pytest.raises(rc.UnsupportedPart, match="sheared radial"):
        rc.convert_source_only(tmp_path, entry, structural_family=True)


def test_structural_family_still_rejects_real_sticker(source_catalog):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart, match="sticker appearance requires a separate physical-layer"):
        rc.source_primitive_reference(root, entries["3001d03"], structural_family=True)


def test_structural_family_rejects_changed_known_primitive(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = entries["3005pt2"]
    copy_source_tree(root, entry, tmp_path)
    (tmp_path/"source/ldraw/p/stud.dat").write_text("0 Changed primitive; cannot borrow former material semantics\n")
    with pytest.raises(rc.UnsupportedPart, match="constructive primitive identity"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True)


def test_source_closure_index_counts_actual_graph_and_missing_dependency(tmp_path):
    parts, primitives = tmp_path/"source/ldraw/parts", tmp_path/"source/ldraw/p"
    parts.mkdir(parents=True)
    primitives.mkdir(parents=True)
    (primitives/"stud.dat").write_text("0 primitive fixture\n")
    (primitives/"box5.dat").write_text("0 primitive fixture\n")
    path = parts/"fixture.dat"
    path.write_text("1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n0 BFC INVERTNEXT\n1 16 0 8 0 6 0 0 0 -4 0 0 0 6 box5.dat\n")
    entry = {"part_id": "fixture", "source": {"path": "source/ldraw/parts/fixture.dat", "sha256": rc.digest(path)}}
    index = rc.SourceClosureIndex(tmp_path)
    row = index.classify(entry)
    assert row["status"] == "pending"  # grammar is explicitly NOT admission
    assert row["grammar"]["studs"] == row["grammar"]["cavities"] == 1
    assert len(index.nodes) == 3
    assert len(row["closure_sha256"]) == 64
    changed = copy.deepcopy(entry)
    changed["source"]["sha256"] = "0"*64
    with pytest.raises(rc.UnsupportedPart, match="root source hash"):
        index.classify(changed)
    (primitives/"box5.dat").unlink()
    with pytest.raises(rc.UnsupportedPart, match="missing LDraw dependency"):
        rc.SourceClosureIndex(tmp_path).classify(entry)


def test_driver_structural_scan_is_not_physics_admission_and_resumes(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    catalog_root = tmp_path/"canonical"
    parts, primitives = catalog_root/"source/ldraw/parts", catalog_root/"source/ldraw/p"
    parts.mkdir(parents=True)
    primitives.mkdir(parents=True)
    (primitives/"stud.dat").write_text("0 fake primitive\n")
    (primitives/"box5.dat").write_text("0 fake primitive\n")
    sources = {"candidate": "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n0 BFC INVERTNEXT\n1 16 0 8 0 6 0 0 0 -4 0 0 0 6 box5.dat\n",
               "nostud": "0 no standard stud\n", "broken": "1 16 0 0 0 1 0 0 0 1 0 0 0 1 missing.dat\n"}
    entries = []
    for name, text in sources.items():
        path = parts/f"{name}.dat"
        path.write_text(text)
        entries.append({"part_id": name, "status": "imported", "source": {
            "path": str(path.relative_to(catalog_root)), "sha256": rc.digest(path)}})
    rc.atomic_json(catalog_root/"catalog.json", {"parts": entries})
    rc.atomic_json(tmp_path/"solids/catalog.json", {"parts": []})
    output = tmp_path/"scan"
    command = [sys.executable, str(root/"scripts/migrate_rust_catalog.py"),
        "--catalog", str(catalog_root/"catalog.json"), "--solid-root", str(tmp_path/"solids"),
        "--output", str(output), "--structural-family", "--scan-structural-families", "--scan-workers", "1"]
    for _ in range(2):
        run = subprocess.run(command, env=dict(os.environ, PYTHONPATH=str(root/"src")), capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stderr
    report = json.loads((output/"structural-scan.json").read_text())
    assert report["phase"] == "complete"
    assert report["source_only_denominator"] == report["total_catalog_denominator"] == 3
    assert report["entry_status_counts"] == {"structure_rejected": 1, "unsupported_grammar": 1, "closure_failed": 1}
    assert report["unique_physical_geometry_families"] == report["rust_imports_checked"] == report["physics_checks_passed"] == 0
    assert report["canonical_pointer_changed"] is False
    assert not (output/"parts").exists()
    receipt = json.loads((output/"structural-receipts/candidate.json").read_text())
    assert "primitive identity" in receipt["result"]["reason"]


def test_actual_sticker_thickness_is_not_discarded_as_print(source_catalog):
    root, entries = source_catalog
    entry = entries["3001d03"]
    assert entry["decoration"] == "sticker"
    triangles, colours = rc.source_surface(root, entry)
    # Actual source has a 0.1mm-thick sticker outside +X wall, unlike planar
    # print. Neither alias/base-part ID nor a sub-tolerance thickness authorizes
    # silently discarding that source geometry.
    assert triangles[:, :, 0].max() == pytest.approx(.0161)
    printed = triangles[np.asarray(colours) != "16"]
    np.testing.assert_allclose(printed[:, :, 0], .0161, atol=1e-14)
    with pytest.raises(rc.UnsupportedPart, match="unexplained or nonplanar shell"):
        rc.convert_source_only(root, entry)


def test_base_alias_and_print_label_are_not_geometry_authority(source_catalog):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3024p01"])
    entry["part_id"] = "unproven_print_alias"
    entry["base_part_id"] = "3024"
    with pytest.raises(rc.UnsupportedPart, match="no guarded direct-source"):
        rc.convert_source_only(root, entry)


@pytest.mark.parametrize("part_id,cells", [("3003p01", 25), ("3067ap08", 11), ("302226", 25),
                                          ("3005pt2", 6), ("u8002a", 9), ("6180p01", 257),
                                          ("3002p11", 43), ("302101", 43), ("3066p01", 9),
                                          ("772p01", 7), ("60235p01", 56), ("6179p01", 153),
                                          ("42534", 853), ("700", 1037), ("92538", 169),
                                          ("383201", 169), ("4243824", 165), ("303223", 269),
                                          ("4181142", 97), ("379501", 97), ("u8001a", 7),
                                          ("u8003a", 11), ("u8004a", 13), ("6178p01", 907),
                                          ("6205p01", 1231), ("88646p03", 105), ("60189p01", 54),
                                          ("60237p01", 55), ("65551p01", 54), ("65552p01", 54)])
def test_actual_structural_family_representative_geometry_and_rust04(source_catalog, part_id, cells):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    assert part_id not in rc.SOURCE_ONLY_PARTS
    part = rc.convert_source_only(root, entries[part_id], structural_family=True)
    assert len(part["shapes"]) == cells
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["validation"]["material_reference"]["structural_family"]
    assert part["appearance"]["source"] == entries[part_id]["source"]
    assert part["inertial"]["measured"] is False
    assert part["material"]["density_kg_m3"] == 1050.
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert result["body_mass_properties"][0]["name"] == part_id+"#1"
    # The bounding hull is not an allowed replacement, even when Rust could
    # load it. All representatives have source cavities which must stay air.
    reference = rc.source_primitive_reference(root, entries[part_id], structural_family=True)
    hull = {"kind": "convex_hull", "vertices_m": np.vstack([rc.shape_points(c) for c in part["shapes"]]).tolist(),
            "pose": copy.deepcopy(rc.IDENTITY)}
    assert rc.validate_geometry([hull], reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, [hull])["status"] == "failed"


def test_braille_source_stud_positions_not_erased_by_equal_shape_counts(source_catalog):
    root, entries = source_catalog
    keys, centers, masses = set(), [], []
    for part_id in ("60189p01", "65551p01", "65552p01"):
        reference = rc.source_primitive_reference(root, entries[part_id], structural_family=True)
        summary = rc.structural_family_summary(reference)
        keys.add(summary["physical_geometry_family_key"])
        assert summary["convex_cells"] == 54
        assert summary["positive_studs"] == 1 and summary["positive_tubes"] == 3
        inertial = rc.nominal_solid_inertial(rc.constructive_cells(reference))
        centers.append(inertial["center_of_mass_m"])
        masses.append(inertial["mass_kg"])
    # Equal counts and equal total material volume do not authorize replacing
    # DOTS1/2/3 with one stud layout. Their source-frame COM differs as it should.
    assert len(keys) == 3
    assert len(np.unique(np.round(centers, 12), axis=0)) == 3
    np.testing.assert_allclose(masses, masses[0], rtol=1e-12)


def test_actual_all_closure_structural_scan_if_requested(source_catalog):
    value = os.environ.get("RUST_CATALOG_STRUCTURAL_SCAN")
    if not value:
        pytest.skip("set RUST_CATALOG_STRUCTURAL_SCAN to verify complete source-only scan evidence")
    root, entries = source_catalog
    directory = Path(value)
    report = json.loads((directory/"structural-scan.json").read_text())
    assert report["phase"] == "complete"
    assert report["source_catalog_sha256"] == rc.digest(root/"catalog.json")
    assert report["source_only_denominator"] == sum(not e.get("mjcf") for e in entries.values())
    assert report["total_catalog_denominator"] == len(entries)
    assert len(report["entries"]) == len({r["part_id"] for r in report["entries"]}) == report["source_only_denominator"]
    assert sum(report["entry_status_counts"].values()) == report["source_only_denominator"]
    assert report["rust_imports_checked"] == report["physics_checks_passed"] == 0
    assert not report["canonical_pointer_changed"]
    grouped = {part_id for f in report["families"].values() for part_id in f["entry_ids"]}
    proved = {r["part_id"] for r in report["entries"] if r["status"] == "structure_proved"}
    assert grouped == proved
    assert len(report["families"]) == report["unique_physical_geometry_families"] > 0
    for path, checksum in report["source_dependency_sha256"].items():
        assert rc.digest(rc.within(root, path)) == checksum
    for row in report["entries"]:
        if row["status"] in ("structure_proved", "structure_rejected"):
            receipt = json.loads((directory/"structural-receipts"/f"{row['part_id']}.json").read_text())
            assert receipt["fingerprint"] == report["configuration_fingerprint"]
            assert receipt["closure_sha256"] == row["closure_sha256"]
            assert receipt["result"]["status"] == row["status"]
    sticker = next(r for r in report["entries"] if r["part_id"] == "3001d03")
    assert sticker["reason"] == "unsupported_sticker_material_contract"


def test_actual_3001_rust04_recheck_keeps_03_failure_historical():
    value = os.environ.get("RUST_CATALOG_V1_REFERENCE")
    if not value:
        pytest.skip("set RUST_CATALOG_V1_REFERENCE to immutable release-007")
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root = Path(value)
    asset = root/"parts/3001/part.json"
    old_check = root/"parts/3001/rust-check.json"
    before = rc.digest(asset), rc.digest(old_check)
    historical = json.loads(old_check.read_text())
    assert historical["engine_version"] == "0.3.0"
    assert historical["drop_status"] == "failed"
    result = rc.rust_drop_check(json.loads(asset.read_text()))
    assert result["engine_version"] == "0.4.0"
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert (rc.digest(asset), rc.digest(old_check)) == before


@pytest.mark.parametrize("part_id", sorted(rc.SOURCE_ONLY_PARTS-{"3001d03"}))
def test_actual_source_part_rust_04_load_drop(source_catalog, part_id):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0", "this experiment requires explicit Rust0.4"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries[part_id])
    result = rc.rust_drop_check(part)
    assert result["engine_version"] == "0.4.0"
    assert result["import_status"] == "passed"
    assert result["drop_status"] == "passed", result
    assert result["finite"] and result["settled"]
    assert result["table_support_error_m"] < 1e-4
