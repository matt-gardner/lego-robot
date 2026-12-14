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
    path.write_text(original)
    entry["source"]["sha256"] = rc.digest(path)
    monkeypatch.setitem(rc.CONSTRUCTIVE_ROOTS, entry["part_id"], entry["source"]["sha256"])
    (tmp_path/"source/ldraw/p/stud.dat").unlink()
    with pytest.raises(rc.UnsupportedPart, match="missing LDraw dependency"):
        rc.convert_source_only(tmp_path, entry)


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
