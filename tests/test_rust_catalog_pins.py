"""A stud3 underside pin is source-proved solid material, not a top stud or bore."""
import copy
import itertools
import json
import math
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
        pytest.skip("set RUST_CATALOG_SOURCE for actual underside-pin source controls")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


def pin_fixture():
    outer = [[-.008, -.004, -.0096], [.008, .004, 0.]]
    cavity = [[-.0064, -.0024, -.0096], [.0064, .0024, -.0016]]
    profile = np.array([[math.cos(a), math.sin(a)] for a in np.arange(16)*2*math.pi/16])
    feature = {"role": "underside_pin", "origin_m": [0., 0., -.0016],
        "basis_m_per_ldu": (np.asarray(rc.FRAME) @ np.diag([1., -5., 1.])*rc.LDU).tolist(),
        "outer_radius_ldu": 4., "inner_radius_ldu": 0.}
    reference = {"outer_bounds_m": outer, "cavity_bounds_m": cavity, "features": [feature],
                 "source_radial_profile_xz": profile.tolist()}
    reference["triangles"] = np.concatenate([rc._closed_shell_triangles(rc._shell_faces(outer, cavity)),
                                               rc._closed_radial_primitive(profile, feature)])
    # Independently enumerated shell slabs and one full polygonal pin prism.
    bounds = [([-.008, -.004, -.0016], [.008, .004, 0.]),
              ([-.008, -.004, -.0096], [-.0064, .004, -.0016]),
              ([.0064, -.004, -.0096], [.008, .004, -.0016]),
              ([-.0064, -.004, -.0096], [.0064, -.0024, -.0016]),
              ([-.0064, .0024, -.0096], [.0064, .004, -.0016])]
    candidates = [{"kind": "convex_hull", "vertices_m": [list(p) for p in itertools.product(*zip(lo, hi))],
                   "pose": copy.deepcopy(rc.IDENTITY)} for lo, hi in bounds]
    pin = np.array([[x*.0016, y*.0016, z] for z in (-.0096, -.0016) for x, y in profile])
    candidates.append({"kind": "convex_hull", "vertices_m": pin.tolist(), "pose": copy.deepcopy(rc.IDENTITY)})
    return reference, candidates


def test_independent_solid_pin_material_air_witness_closure_and_polygonal_mass():
    reference, candidates = pin_fixture()
    assert rc.surface_edge_incidence(reference["triangles"])["all_edges_incident_twice"]
    assert rc.constructive_contains(reference, [[0., 0., -.0056], [.003, .001, -.0056], [-.0072, 0., -.0056]]) == [True, False, True]
    assert rc.validate_geometry(candidates, reference["triangles"])["status"] == "passed_sampled"
    audit = rc.source_material_probes(reference, candidates)
    assert audit["status"] == "passed", audit
    air = next(p for p in audit["probes"] if p["label"] == "cavity_air")
    assert not np.allclose(air["point_m"], [0., 0., -.0056])
    assert air["source_constructive_material"] is air["candidate_material"] is False
    assert abs(air["closed_reference_winding"]) < 1e-8
    core = next(p for p in audit["probes"] if p["label"].endswith("pin_core_material"))
    assert core["source_constructive_material"] is core["candidate_material"] is True
    pin_volume = 16/2*math.sin(2*math.pi/16)*.0016**2*.008
    shell_volume = .016*.008*.0096-.0128*.0048*.008
    assert rc.nominal_solid_inertial(candidates)["mass_kg"] == pytest.approx(1050*(pin_volume+shell_volume), rel=1e-12)


@pytest.mark.parametrize("mutation", ["missing_pin", "hollowed_solid_pin", "misplaced_pin", "shortened_pin", "filled_cavity"])
def test_missing_hollowed_misplaced_pin_and_filled_cavity_are_rejected(mutation):
    reference, candidates = pin_fixture()
    if mutation == "missing_pin":
        candidates.pop()
    elif mutation == "hollowed_solid_pin":
        hollow = copy.deepcopy(reference)
        hollow["features"][0]["inner_radius_ldu"] = 2.
        candidates = rc.constructive_cells(hollow)
    elif mutation == "misplaced_pin":
        candidates[-1]["pose"]["xyz"] = [.002, 0., 0.]
    elif mutation == "shortened_pin":
        shorter = copy.deepcopy(reference)
        shorter["features"][0]["basis_m_per_ldu"] = (np.asarray(rc.FRAME) @ np.diag([1., -2.5, 1.])*rc.LDU).tolist()
        candidates = rc.constructive_cells(shorter)
    else:
        candidates = [{"kind": "convex_hull", "vertices_m": np.vstack([rc.shape_points(c) for c in candidates]).tolist(),
                       "pose": copy.deepcopy(rc.IDENTITY)}]
    report = rc.validate_geometry(candidates, reference["triangles"])
    assert report["status"] == "failed"
    if mutation != "shortened_pin":
        assert rc.source_material_probes(reference, candidates)["status"] == "failed"


@pytest.mark.parametrize("part_id,pins,studs,stepped,cells", [("2431p02", 3, 0, True, 12),
    ("3004p01", 1, 2, False, 8), ("101", 2, 3, False, 10)])
def test_actual_pin_sources_require_opt_in_and_keep_actual_role_and_cavity(source_catalog, part_id, pins, studs, stepped, cells):
    root, entries = source_catalog
    entry = entries[part_id]
    assert not entry.get("mjcf")
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=stepped)
    with pytest.raises(rc.UnsupportedPart, match="requires explicit structural and hollow-shell"):
        rc.source_primitive_reference(root, entry, underside_pin_family=True)
    reference = rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True,
                                             stepped_shell_family=stepped, underside_pin_family=True)
    summary = rc.structural_family_summary(reference)
    assert summary["positive_underside_pins"] == pins and summary["positive_studs"] == studs
    assert summary["positive_tubes"] == 0 and summary["convex_cells"] == cells
    assert summary["closed_material_components"]["all_edges_incident_twice"]
    for feature in reference["features"]:
        if feature.get("role") == "underside_pin":
            assert feature["primitive_sha256"] == rc.UNDERSIDE_PIN_PRIMITIVE[1]
            assert feature["attachment_surface"] == "cavity_ceiling"
            assert feature["outer_radius_ldu"] == 4. and feature["inner_radius_ldu"] == 0.
            assert feature["origin_m"][2] == pytest.approx(reference["cavity_bounds_m"][1][2], abs=1e-12)
    shapes = rc.constructive_cells(reference)
    assert rc.validate_geometry(shapes, reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, shapes)["status"] == "passed"


def test_closure_grammar_pin_counts_are_mode_specific_not_top_studs(source_catalog):
    root, entries = source_catalog
    index = rc.SourceClosureIndex(root)
    old = index.classify(entries["3004p01"], hollow_shell_family=True)
    new = index.classify(entries["3004p01"], hollow_shell_family=True, underside_pin_family=True)
    again = index.classify(entries["3004p01"], hollow_shell_family=True)
    assert old["closure_sha256"] == new["closure_sha256"]
    assert old["grammar"]["studs"] == new["grammar"]["studs"] == 2
    assert old["grammar"]["underside_pins"] == again["grammar"]["underside_pins"] == 0
    assert new["grammar"]["underside_pins"] == 1
    assert new["grammar"]["residual_triangles"] < old["grammar"]["residual_triangles"]
    assert old["status"] == new["status"] == "pending"  # never a geometry or physics pass


def copy_tree(root, entry, target):
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = target/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)


def test_actual_pin_mirror_translation_and_inertia_are_not_recentered(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3004p01"])
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/wrapped.dat"
    path.write_text("1 16 20 10 30 -1 0 0 0 1 0 0 0 1 3004p01.dat\n")
    entry["part_id"] = "wrapped_pin"
    entry["source"] = {"path": "source/ldraw/parts/wrapped.dat", "sha256": rc.digest(path)}
    original = rc.convert_source_only(root, entries["3004p01"], structural_family=True, hollow_shell_family=True, underside_pin_family=True)
    transformed = rc.convert_source_only(tmp_path, entry, structural_family=True, hollow_shell_family=True, underside_pin_family=True)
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
    assert transformed["appearance"]["source"] == entry["source"]
    assert transformed["appearance"]["surface_colours_ldraw"] == original["appearance"]["surface_colours_ldraw"]


@pytest.mark.parametrize("mutation", ["wrong_attachment", "escapes_wall", "extends_up", "negative_pin", "changed_primitive"])
def test_actual_bad_pin_attachment_transform_sign_or_hash_is_rejected(source_catalog, tmp_path, mutation):
    root, entries = source_catalog
    entry = entries["3004p01"]
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/s/3004s01.dat"
    line = "1 16 0 4 0 1 0 0 0 -5 0 0 0 1 stud3.dat"
    original = path.read_text()
    assert line in original
    if mutation == "changed_primitive":
        primitive = tmp_path/rc.UNDERSIDE_PIN_PRIMITIVE[0]
        primitive.write_text(primitive.read_text()+"\n0 modified source identity\n")
    else:
        replacement = {"wrong_attachment": "1 16 0 0 0 1 0 0 0 -5 0 0 0 1 stud3.dat",
            "escapes_wall": "1 16 30 4 0 1 0 0 0 -5 0 0 0 1 stud3.dat",
            "extends_up": "1 16 0 4 0 1 0 0 0 5 0 0 0 1 stud3.dat",
            "negative_pin": "0 BFC INVERTNEXT\n"+line}[mutation]
        path.write_text(original.replace(line, replacement))
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True, underside_pin_family=True)


def test_shorter_actual_pin_is_preserved_not_stretched_to_cavity_base(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = entries["3004p01"]
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/s/3004s01.dat"
    original = path.read_text()
    path.write_text(original.replace("0 -5 0 0 0 1 stud3.dat", "0 -4 0 0 0 1 stud3.dat"))
    reference = rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True, underside_pin_family=True)
    pin = next(f for f in reference["features"] if f.get("role") == "underside_pin")
    end = np.asarray(pin["origin_m"])+np.asarray(pin["basis_m_per_ldu"]) @ [0., -4., 0.]
    assert end[2] > reference["cavity_bounds_m"][0][2]+.001
    shapes = rc.constructive_cells(reference)
    assert rc.validate_geometry(shapes, reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, shapes)["status"] == "passed"


@pytest.mark.parametrize("part_id", ["3068bp00", "10132", "10353", "11203p01", "2431p00"])
def test_cut_ceiling_nonrectangular_and_unproved_print_closure_stay_unsupported(source_catalog, part_id):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries[part_id], structural_family=True, hollow_shell_family=True,
                                      stepped_shell_family=True, underside_pin_family=True)


def test_pin_flag_does_not_implicitly_enable_grooves(source_catalog):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries["2431p02"], structural_family=True, hollow_shell_family=True, underside_pin_family=True)


@pytest.mark.parametrize("part_id,cells,pins", [("3004p01", 8, 1), ("3622p01", 10, 2),
    ("3008p01", 20, 7), ("101", 10, 2), ("2431p02", 12, 3), ("92593py0", 10, 3),
    ("3023bp00", 8, 1), ("3666py0", 16, 5), ("3460py0", 20, 7), ("3010p02", 12, 3),
    ("3009p01", 16, 5), ("4162p01", 16, 7), ("3710p01", 12, 3), ("6636p01", 14, 5), ("63864p01", 11, 2)])
def test_actual_pin_rust04_representative_after_source_proof(source_catalog, part_id, cells, pins):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries[part_id], structural_family=True, hollow_shell_family=True,
                                  stepped_shell_family=True, underside_pin_family=True)
    assert len(part["shapes"]) == cells
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["geometry"]["tolerance_m"] == .00011
    assert part["validation"]["material_probes"]["status"] == "passed"
    reference = part["validation"]["material_reference"]
    assert reference["positive_underside_pins"] == pins
    assert all(f["inner_radius_ldu"] == 0. for f in reference["features"] if f.get("role") == "underside_pin")
    assert part["appearance"]["source"] == entries[part_id]["source"]
    assert part["inertial"]["measured"] is False
    if part_id == "3622p01":
        # A valid body COM lies between its pins in empty cavity space. Never
        # replace the legitimate AABB guard with a material-containment rule.
        assert rc.constructive_contains(reference, [part["inertial"]["center_of_mass_m"]]) == [False]
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert result["body_mass_properties"][0]["name"] == part_id+"#1"


def test_actual_pin_scan_preserves_old_keys_and_checks_worker_exits_if_requested():
    value, old_value = os.environ.get("RUST_CATALOG_PIN_SCAN"), os.environ.get("RUST_CATALOG_STEPPED_SCAN")
    if not value or not old_value:
        pytest.skip("set pin and previous stepped scan paths for proof/worker evidence checks")
    directory = Path(value)
    new = json.loads((directory/"structural-scan.json").read_text())
    old = json.loads((Path(old_value)/"structural-scan.json").read_text())
    assert new["phase"] == "complete" and new["underside_pin_family"]
    assert new["source_catalog_sha256"] == old["source_catalog_sha256"]
    assert new["source_dependency_sha256"] == old["source_dependency_sha256"]
    old_rows = {r["part_id"]: r for r in old["entries"] if r["status"] == "structure_proved"}
    rows = {r["part_id"]: r for r in new["entries"]}
    for part_id, row in old_rows.items():
        assert rows[part_id]["status"] == "structure_proved"
        assert rows[part_id]["structure"]["physical_geometry_family_key"] == row["structure"]["physical_geometry_family_key"]
    assert new["rust_imports_checked"] == new["physics_checks_passed"] == 0
    assert not new["canonical_pointer_changed"]
    assert sum(new["entry_status_counts"].values()) == new["source_only_denominator"] == len(rows)
    proved = {r["part_id"] for r in new["entries"] if r["status"] == "structure_proved"}
    assert proved == {part_id for f in new["families"].values() for part_id in f["entry_ids"]}
    for row in new["entries"]:
        if row["status"] in ("structure_proved", "structure_rejected"):
            receipt = json.loads((directory/"structural-receipts"/f"{row['part_id']}.json").read_text())
            assert receipt["fingerprint"] == new["configuration_fingerprint"]
            assert receipt["closure_sha256"] == row["closure_sha256"]
            assert receipt["worker"]["exitcode"] == 0
            assert receipt["worker"]["response_written"] is True
    assert rows["2431p02"]["status"] == "structure_proved"
    assert rows["2431p00"]["status"] == "structure_rejected"  # exact printed-face discrepancy retained
    assert rows["3068bp00"]["status"] == "unsupported_grammar"  # distinct inverted-box4 ceiling is NOT reinterpreted
    assert rows["10132"]["status"] == rows["10353"]["status"] == "structure_rejected"


def test_pin_cli_requires_both_explicit_parent_grammars(tmp_path):
    script = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    run = subprocess.run([sys.executable, str(script), "--catalog", str(tmp_path/"catalog.json"),
        "--solid-root", str(tmp_path/"solids"), "--output", str(tmp_path/"output"), "--underside-pin-family"],
        capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "--underside-pin-family requires --structural-family --hollow-shell-family" in run.stderr
