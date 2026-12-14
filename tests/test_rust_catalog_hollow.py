"""Optional radial components do not weaken the exact hollow-shell contract."""
import copy
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from so101 import rust_catalog as rc


@pytest.fixture(scope="module")
def source_catalog():
    value = os.environ.get("RUST_CATALOG_SOURCE")
    if not value:
        pytest.skip("set RUST_CATALOG_SOURCE for actual hollow-shell source controls")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


def shell_fixture():
    # Independently specified CAD shell with no studs, tubes or radial profile.
    outer = [[-.004, -.003, -.002], [.004, .003, 0.]]
    cavity = [[-.002, -.001, -.002], [.002, .001, -.001]]
    reference = {"outer_bounds_m": outer, "cavity_bounds_m": cavity,
                 "features": [], "source_radial_profile_xz": []}
    reference["triangles"] = rc._closed_shell_triangles(rc._shell_faces(outer, cavity))
    bounds = [([-.004, -.003, -.001], [.004, .003, 0.]),
              ([-.004, -.003, -.002], [-.002, .003, -.001]),
              ([.002, -.003, -.002], [.004, .003, -.001]),
              ([-.002, -.003, -.002], [.002, -.001, -.001]),
              ([-.002, .001, -.002], [.002, .003, -.001])]
    shapes = [{"kind": "convex_hull", "vertices_m": [list(p) for p in itertools.product(*zip(lo, hi))],
               "pose": copy.deepcopy(rc.IDENTITY)} for lo, hi in bounds]
    return reference, shapes


def test_independent_zero_radial_shell_material_void_mass_and_filled_hull_control():
    reference, shapes = shell_fixture()
    assert rc.surface_edge_incidence(reference["triangles"])["all_edges_incident_twice"]
    assert rc.constructive_contains(reference, [[0., 0., -.0015], [0., 0., -.0005], [-.003, 0., -.0015]]) == [False, True, True]
    assert rc.validate_geometry(shapes, reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, shapes)["status"] == "passed"
    inertia = rc.nominal_solid_inertial(shapes)
    volume = .008*.006*.002-.004*.002*.001
    assert inertia["mass_kg"] == pytest.approx(1050*volume, rel=1e-12)
    fill = {"kind": "convex_hull", "vertices_m": np.vstack([rc.shape_points(s) for s in shapes]).tolist(),
            "pose": copy.deepcopy(rc.IDENTITY)}
    assert rc.validate_geometry([fill], reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, [fill])["status"] == "failed"


def test_actual_tube_only_source_requires_separate_opt_in_and_preserves_bore(source_catalog):
    root, entries = source_catalog
    entry = entries["3068ap01"]
    assert not entry.get("mjcf")
    index = rc.SourceClosureIndex(root)
    assert index.classify(entry)["reason"] == "no_positive_standard_stud"
    assert index.classify(entry, hollow_shell_family=True)["status"] == "pending"  # never admission
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entry, structural_family=True)
    with pytest.raises(rc.UnsupportedPart, match="requires explicit structural-family"):
        rc.source_primitive_reference(root, entry, hollow_shell_family=True)
    reference = rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True)
    summary = rc.structural_family_summary(reference)
    assert reference["hollow_shell_family"] and reference["optional_radial_components"]
    assert summary["positive_studs"] == 0 and summary["positive_tubes"] == 1
    assert summary["convex_cells"] == 21
    shapes = rc.constructive_cells(reference)
    geometry = rc.validate_geometry(shapes, reference["triangles"])
    assert geometry["status"] == "passed_sampled", geometry["failures"]
    assert geometry["tolerance_m"] == .00011
    assert rc.source_material_probes(reference, shapes)["status"] == "passed"
    # Fill just the actual bore, not the whole shell. This preserves all outer
    # dimensions while violating material membership and hole topology.
    feature = reference["features"][0]
    profile = np.asarray(reference["source_radial_profile_xz"])*feature["inner_radius_ldu"]
    local = np.array([[x, y, z] for y in (-4., 0.) for x, z in profile])
    fill = rc.shape_from_hull(local @ np.asarray(feature["basis_m_per_ldu"]).T+np.asarray(feature["origin_m"]))
    assert rc.validate_geometry(shapes+[fill], reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, shapes+[fill])["status"] == "failed"


def test_actual_source_only_zero_component_alias_requires_its_real_closure(source_catalog):
    root, entries = source_catalog
    entry = entries["3070"]
    assert not entry.get("mjcf")
    with pytest.raises(rc.UnsupportedPart):
        rc.convert_source_only(root, entry, structural_family=True)
    part = rc.convert_source_only(root, entry, structural_family=True, hollow_shell_family=True)
    assert len(part["shapes"]) == 5
    assert part["provenance"]["source"] == entry["source"]
    assert part["provenance"]["canonical_xml_sha256"] is None
    assert any(r["child"] == "source/ldraw/parts/3070a.dat" for r in part["provenance"]["references"])
    assert part["validation"]["material_reference"]["features"] == []
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["material_probes"]["status"] == "passed"


def test_actual_zero_component_canonical_source_is_control_not_source_only_coverage(source_catalog):
    root, entries = source_catalog
    # Existing canonical XML means this is an independent source-geometry
    # control, NOT a newly converted source-only catalog ID or a physics pass.
    entry = copy.deepcopy(entries["3070a"])
    assert entry.pop("mjcf")
    reference = rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True)
    assert reference["features"] == [] and reference["source_radial_profile_xz"] == []
    paths = {d["path"] for d in reference["source_dependencies"]}
    assert not paths & {"source/ldraw/p/stud.dat", "source/ldraw/p/stud4.dat", "source/ldraw/p/4-4cyli.dat"}
    assert rc.structural_family_summary(reference)["convex_cells"] == 5
    assert rc.validate_geometry(rc.constructive_cells(reference), reference["triangles"])["status"] == "passed_sampled"


@pytest.mark.parametrize("part_id", ["3070bp00", "10132", "10353", "11203p01"])
def test_actual_groove_motor_animal_and_inverted_features_not_ignored(source_catalog, part_id):
    root, entries = source_catalog
    entry = copy.deepcopy(entries[part_id])
    assert not entry.get("mjcf")
    # A friendly description/category/base ID is not a geometry permission.
    entry.update({"description": "Plain tile without groove", "family": "tile", "base_part_id": "3070a"})
    with pytest.raises(rc.UnsupportedPart, match="shell|underside"):
        rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True)


def test_additional_rib_and_missing_cavity_cannot_borrow_plain_shell(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3070a"])
    entry.pop("mjcf")
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = tmp_path/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)
    path = tmp_path/entry["source"]["path"]
    original = path.read_text()
    # New axis-aligned face inside the cavity: same whole-part bounds, but
    # unexplained physical surface. It must not be discarded as decoration.
    path.write_text(original+"\n4 16 0 5 -2 0 7 -2 0 7 2 0 5 2\n")
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="unexplained or nonplanar shell"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True)
    path.write_text(original.replace("0 BFC INVERTNEXT", "0 cavity inversion deliberately removed"))
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="exactly one inverted box5 cavity"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True)


def test_optional_components_do_not_bypass_source_sticker_or_texture_identity(source_catalog, tmp_path):
    root, entries = source_catalog
    wrong = copy.deepcopy(entries["3068ap01"])
    wrong["source"]["sha256"] = "0"*64
    with pytest.raises(rc.UnsupportedPart, match="hash mismatch"):
        rc.source_primitive_reference(root, wrong, structural_family=True, hollow_shell_family=True)
    with pytest.raises(rc.UnsupportedPart, match="sticker appearance requires"):
        rc.source_primitive_reference(root, entries["3001d03"], structural_family=True, hollow_shell_family=True)
    entry = copy.deepcopy(entries["3070a"])
    entry.pop("mjcf")
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = tmp_path/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)
    path = tmp_path/entry["source"]["path"]
    path.write_text(path.read_text()+"\n0 !TEXMAP START PLANAR -10 0 -10 10 0 -10 -10 0 10 fixture.png\n0 !TEXMAP END\n")
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="separate UV/texture preservation"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True)


@pytest.mark.parametrize("part_id,cells,tubes", [("3068ap01", 21, 1), ("3070", 5, 0), ("32340", 5, 0), ("88326", 5, 0)])
def test_actual_hollow_representative_rust04_after_structural_proof(source_catalog, part_id, cells, tubes):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries[part_id], structural_family=True, hollow_shell_family=True)
    assert len(part["shapes"]) == cells
    features = part["validation"]["material_reference"]["features"]
    assert len(features) == tubes and all(f["inner_radius_ldu"] for f in features)
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["appearance"]["source"] == entries[part_id]["source"]
    assert part["inertial"]["measured"] is False and part["material"]["density_kg_m3"] == 1050.
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert result["body_mass_properties"][0]["name"] == part_id+"#1"


def test_actual_optional_component_scan_keeps_old_proofs_and_all_rejections_if_requested():
    new_value, old_value = os.environ.get("RUST_CATALOG_HOLLOW_SCAN"), os.environ.get("RUST_CATALOG_STRUCTURAL_SCAN")
    if not new_value or not old_value:
        pytest.skip("set both scan paths to verify exact optional-component proof delta")
    new_dir = Path(new_value)
    new = json.loads((new_dir/"structural-scan.json").read_text())
    old = json.loads((Path(old_value)/"structural-scan.json").read_text())
    assert new["phase"] == "complete" and new["hollow_shell_family"] is True
    assert new["source_only_denominator"] == old["source_only_denominator"] == len(new["entries"])
    assert new["source_catalog_sha256"] == old["source_catalog_sha256"]
    assert new["source_dependency_sha256"] == old["source_dependency_sha256"]
    previous = {r["part_id"] for r in old["entries"] if r["status"] == "structure_proved"}
    proved = {r["part_id"] for r in new["entries"] if r["status"] == "structure_proved"}
    assert previous < proved
    assert {"3068ap01", "3070", "32340", "88326"} <= proved-previous
    assert new["rust_imports_checked"] == new["physics_checks_passed"] == 0
    assert new["canonical_pointer_changed"] is False
    assert sum(new["entry_status_counts"].values()) == new["source_only_denominator"]
    grouped = {part_id for f in new["families"].values() for part_id in f["entry_ids"]}
    assert grouped == proved
    for row in new["entries"]:
        if row["status"] in ("structure_proved", "structure_rejected"):
            receipt = json.loads((new_dir/"structural-receipts"/f"{row['part_id']}.json").read_text())
            assert receipt["fingerprint"] == new["configuration_fingerprint"]
            assert receipt["closure_sha256"] == row["closure_sha256"]
            assert receipt["result"]["status"] == row["status"]
    rows = {r["part_id"]: r for r in new["entries"]}
    assert rows["3070bp00"]["status"] == rows["10132"]["status"] == rows["10353"]["status"] == "structure_rejected"
    assert rows["3001d03"]["reason"] == "unsupported_sticker_material_contract"
    assert "120.0s wall budget" in rows["87079pxe"]["reason"]  # retained, not guessed faithful/unfaithful


def test_hollow_cli_requires_explicit_parent_grammar(tmp_path):
    script = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    run = subprocess.run([sys.executable, str(script), "--catalog", str(tmp_path/"catalog.json"),
        "--solid-root", str(tmp_path/"solids"), "--output", str(tmp_path/"output"), "--hollow-shell-family"],
        capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "--hollow-shell-family requires --structural-family" in run.stderr
