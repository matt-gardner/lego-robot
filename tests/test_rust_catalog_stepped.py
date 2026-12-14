"""Exact tile grooves are explicit geometry, not an accepted error margin."""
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
        pytest.skip("set RUST_CATALOG_SOURCE for real stepped-shell source controls")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


def stepped_fixture():
    layers = [[[-.0036, -.0036, -.0032], [.0036, .0036, -.0028]],
              [[-.004, -.004, -.0028], [.004, .004, 0.]]]
    cavity = [[-.0024, -.0024, -.0032], [.0024, .0024, -.0016]]
    faces, layers = rc._stepped_shell_faces(layers, cavity)
    reference = {"outer_bounds_m": [[-.004, -.004, -.0032], [.004, .004, 0.]],
        "cavity_bounds_m": cavity, "outer_layers_m": layers, "features": [],
        "source_radial_profile_xz": [], "triangles": rc._closed_shell_triangles(faces)}
    # Independently enumerated CAD slabs: lower four walls, upper four walls,
    # full roof. Neither a whole-part hull nor a copy of the face triangulation.
    bounds = [([-.0036, -.0036, -.0032], [-.0024, .0036, -.0028]),
              ([.0024, -.0036, -.0032], [.0036, .0036, -.0028]),
              ([-.0024, -.0036, -.0032], [.0024, -.0024, -.0028]),
              ([-.0024, .0024, -.0032], [.0024, .0036, -.0028]),
              ([-.004, -.004, -.0028], [-.0024, .004, -.0016]),
              ([.0024, -.004, -.0028], [.004, .004, -.0016]),
              ([-.0024, -.004, -.0028], [.0024, -.0024, -.0016]),
              ([-.0024, .0024, -.0028], [.0024, .004, -.0016]),
              ([-.004, -.004, -.0016], [.004, .004, 0.])]
    candidates = [{"kind": "convex_hull", "vertices_m": [list(p) for p in itertools.product(*zip(lo, hi))],
                   "pose": copy.deepcopy(rc.IDENTITY)} for lo, hi in bounds]
    return reference, candidates


def test_independent_stepped_cad_closed_void_shoulder_and_exact_nominal_mass():
    reference, candidates = stepped_fixture()
    assert rc.surface_edge_incidence(reference["triangles"])["all_edges_incident_twice"]
    assert rc.constructive_contains(reference, [[.0038, 0., -.003], [.0038, 0., -.002], [0., 0., -.002]]) == [False, True, False]
    result = rc.validate_geometry(candidates, reference["triangles"])
    assert result["status"] == "passed_sampled", result["failures"]
    assert result["tolerance_m"] == .00011
    audit = rc.source_material_probes(reference, candidates)
    assert audit["status"] == "passed", audit
    assert {p["label"]: p["expected_material"] for p in audit["probes"]}["groove_inset_air"] is False
    volume = .008*.008*.0028+.0072*.0072*.0004-.0048*.0048*.0016
    assert rc.nominal_solid_inertial(candidates)["mass_kg"] == pytest.approx(1050*volume, rel=1e-12)


def test_filled_groove_and_wrong_shoulder_height_fail_without_bbox_change():
    reference, _ = stepped_fixture()
    filled = copy.deepcopy(reference)
    filled["outer_layers_m"] = None  # The forbidden plain box-minus-cavity replacement.
    cells = rc.constructive_cells(filled)
    report = rc.validate_geometry(cells, reference["triangles"])
    assert report["status"] == "failed"
    assert max(a["maximum_sampled_boundary_error_m"] for a in report["axes"].values()) > .00011
    assert rc.source_material_probes(reference, cells)["status"] == "failed"
    wrong = copy.deepcopy(reference)
    wrong["outer_layers_m"][0][1][2] = wrong["outer_layers_m"][1][0][2] = -.0024
    assert rc.validate_geometry(rc.constructive_cells(wrong), reference["triangles"])["status"] == "failed"


@pytest.mark.parametrize("mutation", ["layer_gap", "off_center", "no_y_inset", "cavity_hits_wall"])
def test_stepped_contract_rejects_nonmatching_layer_geometry(mutation):
    reference, _ = stepped_fixture()
    layers, cavity = copy.deepcopy(reference["outer_layers_m"]), copy.deepcopy(reference["cavity_bounds_m"])
    if mutation == "layer_gap":
        layers[0][1][2] -= .0002
    elif mutation == "off_center":
        layers[0][0][0] += .0001
        layers[0][1][0] += .0001
    elif mutation == "no_y_inset":
        layers[0][0][1], layers[0][1][1] = -.004, .004
    else:
        cavity[0][0] = layers[0][0][0]
    with pytest.raises(rc.UnsupportedPart):
        rc._stepped_shell_faces(layers, cavity)


@pytest.mark.parametrize("part_id,cells,tubes", [("3070bp00", 9, 0), ("3069bp01", 9, 0), ("10202p00", 409, 25)])
def test_actual_step_source_coverage_closed_material_and_retained_old_rejection(source_catalog, part_id, cells, tubes):
    root, entries = source_catalog
    entry = entries[part_id]
    assert not entry.get("mjcf")
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True)
    with pytest.raises(rc.UnsupportedPart, match="requires explicit structural and hollow-shell"):
        rc.source_primitive_reference(root, entry, stepped_shell_family=True)
    reference = rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    assert reference["stepped_shell_used"] and reference["plain_shell_rejection"]
    assert len(reference["source_outer_wall_instances"]) == 2
    assert all(w["primitive_sha256"] == rc.STEPPED_WALL_PRIMITIVE[1] for w in reference["source_outer_wall_instances"])
    assert len(reference["features"]) == tubes
    assert reference["shell_surface_symmetric_difference_m2"] < 1e-16
    summary = rc.structural_family_summary(reference)
    assert summary["convex_cells"] == cells and summary["closed_material_components"]["all_edges_incident_twice"]
    shapes = rc.constructive_cells(reference)
    assert rc.validate_geometry(shapes, reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, shapes)["status"] == "passed"
    # Erasing just the actual underside step (not even the bore) must fail.
    unstepped = copy.deepcopy(reference)
    unstepped["outer_layers_m"] = None
    assert rc.validate_geometry(rc.constructive_cells(unstepped), reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, rc.constructive_cells(unstepped))["status"] == "failed"


def test_actual_stepped_tube_bore_is_not_filled_by_groove_support(source_catalog):
    root, entries = source_catalog
    reference = rc.source_primitive_reference(root, entries["10202p00"], structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    cells = rc.constructive_cells(reference)
    feature = reference["features"][0]
    profile = np.asarray(reference["source_radial_profile_xz"])*feature["inner_radius_ldu"]
    local = np.array([[x, y, z] for y in (-4., 0.) for x, z in profile])
    fill = rc.shape_from_hull(local @ np.asarray(feature["basis_m_per_ldu"]).T+np.asarray(feature["origin_m"]))
    assert rc.validate_geometry(cells+[fill], reference["triangles"])["status"] == "failed"
    audit = rc.source_material_probes(reference, cells+[fill])
    assert audit["status"] == "failed"
    assert next(p for p in audit["probes"] if p["label"] == "feature_0_bore_air")["candidate_material"]


@pytest.mark.parametrize("part_id", ["2431p00", "3068bp00", "10132", "10353", "11203p01"])
def test_unknown_pin_cut_ceiling_motor_animal_and_inverted_features_stay_unsupported(source_catalog, part_id):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries[part_id], structural_family=True, hollow_shell_family=True, stepped_shell_family=True)


@pytest.mark.parametrize("part_id", ["3068ap01", "3070", "3003p01"])
def test_plain_first_fallback_preserves_existing_material_keys(source_catalog, part_id):
    root, entries = source_catalog
    old = rc.source_primitive_reference(root, entries[part_id], structural_family=True, hollow_shell_family=True)
    new = rc.source_primitive_reference(root, entries[part_id], structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    assert new["outer_layers_m"] is None and not new["stepped_shell_used"]
    assert rc.structural_family_summary(old)["physical_geometry_family_key"] == rc.structural_family_summary(new)["physical_geometry_family_key"]


def test_stepped_cli_requires_both_explicit_parent_grammars(tmp_path):
    script = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    run = subprocess.run([sys.executable, str(script), "--catalog", str(tmp_path/"catalog.json"),
        "--solid-root", str(tmp_path/"solids"), "--output", str(tmp_path/"output"),
        "--structural-family", "--stepped-shell-family"], capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "--stepped-shell-family requires --structural-family --hollow-shell-family" in run.stderr


def test_actual_stepped_scan_preserves_old_keys_and_confirms_every_worker_exit_if_requested():
    value, old_value = os.environ.get("RUST_CATALOG_STEPPED_SCAN"), os.environ.get("RUST_CATALOG_HOLLOW_SCAN")
    if not value or not old_value:
        pytest.skip("set both scan paths to verify exact stepped proof delta and worker lifecycle")
    directory = Path(value)
    new = json.loads((directory/"structural-scan.json").read_text())
    old = json.loads((Path(old_value)/"structural-scan.json").read_text())
    assert new["phase"] == "complete" and new["stepped_shell_family"]
    assert new["worker_transport"] == "subprocess_exec"
    assert new["source_catalog_sha256"] == old["source_catalog_sha256"]
    assert new["source_dependency_sha256"] == old["source_dependency_sha256"]
    previous = {r["part_id"]: r for r in old["entries"] if r["status"] == "structure_proved"}
    rows = {r["part_id"]: r for r in new["entries"]}
    for part_id, row in previous.items():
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
            assert receipt["result"]["status"] == row["status"]
            assert receipt["worker"]["exitcode"] == 0
            assert receipt["worker"]["response_written"] is True
    assert rows["3005pwm"]["status"] == "structure_proved"  # old response existed but old child exit stalled
    assert rows["2431p00"]["status"] == rows["10132"]["status"] == "structure_rejected"
    # Its actual inner walls use inverted box4, not the required box5 cavity;
    # the all-closure grammar correctly rejects it before a bounded proof.
    assert rows["3068bp00"]["status"] == "unsupported_grammar"
    assert rows["3068bp00"]["reason"] == "requires_exactly_one_inverted_box5_cavity"
    assert all("wall budget" not in r.get("reason", "") for r in new["entries"])


@pytest.mark.parametrize("part_id,cells", [("3070bp00", 9), ("3069bp01", 9), ("26603p01", 41),
                                          ("87079p01", 57), ("10202p00", 409), ("4974", 1689), ("69729p00", 89)])
def test_actual_stepped_rust04_representative_after_exact_source_proof(source_catalog, part_id, cells):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries[part_id], structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    assert len(part["shapes"]) == cells
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["geometry"]["tolerance_m"] == .00011
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["validation"]["material_reference"]["stepped_shell_used"]
    probe = next(p for p in part["validation"]["material_probes"]["probes"] if p["label"] == "groove_inset_air")
    assert probe["expected_material"] is probe["candidate_material"] is False
    assert part["appearance"]["source"] == entries[part_id]["source"]
    assert part["inertial"]["measured"] is False
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert result["body_mass_properties"][0]["name"] == part_id+"#1"


def test_first_scan_lifecycle_failure_is_retained_and_never_promoted_if_requested():
    value = os.environ.get("RUST_CATALOG_STEPPED_FAILED_SCAN")
    if not value:
        pytest.skip("set failed first scan path to verify retained lifecycle-failure evidence")
    directory = Path(value)
    report = json.loads((directory/"structural-scan.json").read_text())
    row = next(r for r in report["entries"] if r["part_id"] == "3005pwm")
    assert row["status"] == "structure_rejected" and "120.0s wall budget" in row["reason"]
    raw_response = json.loads((directory/".worker-3005pwm.json").read_text())
    assert raw_response["ok"] is True  # computation finished, but child exit was NOT confirmed
    assert raw_response["structure"]["convex_cells"] == 6
    receipt = json.loads((directory/"structural-receipts/3005pwm.json").read_text())
    assert receipt["result"]["status"] == "structure_rejected"  # never accepted from response alone


def copy_tree(root, entry, target):
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = target/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)


def test_actual_step_preserves_composed_reflection_translation_and_source_colours(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3070bp00"])
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/wrapped.dat"
    path.write_text("1 16 20 10 30 -1 0 0 0 1 0 0 0 1 3070bp00.dat\n")
    entry["part_id"] = "wrapped_step"
    entry["source"] = {"path": "source/ldraw/parts/wrapped.dat", "sha256": rc.digest(path)}
    part = rc.convert_source_only(tmp_path, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["provenance"]["source"] == entry["source"]
    mirror, offset = np.diag([-1., 1., 1.]), np.asarray(rc.FRAME) @ np.array([20., 10., 30.])*rc.LDU
    original = rc.source_primitive_reference(root, entries["3070bp00"], structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    points = np.array([[.0038, 0., -.003], [.0038, 0., -.002], [0., 0., -.002]])
    assert rc.constructive_contains(original, points) == rc.constructive_contains(part["validation"]["material_reference"], points @ mirror.T+offset)
    before, colours = rc.source_surface(root, entries["3070bp00"])
    after = np.asarray(part["appearance"]["surface_triangles_m"])
    np.testing.assert_allclose(np.sort(after.reshape(-1, 3), axis=0), np.sort((before @ mirror.T+offset).reshape(-1, 3), axis=0), atol=1e-14)
    assert part["appearance"]["surface_colours_ldraw"] == colours
    path.write_text("1 16 20 10 30 1 .25 0 0 1 0 0 0 1 3070bp00.dat\n")
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="axis-aligned"):
        rc.convert_source_only(tmp_path, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)


def test_extra_rib_missing_patch_and_changed_wall_primitive_are_not_ignored(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3070bp00"])
    copy_tree(root, entry, tmp_path)
    path = tmp_path/entry["source"]["path"]
    original = path.read_text()
    path.write_text(original+"\n4 16 0 5 -2 0 7 -2 0 7 2 0 5 2\n")
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="unexplained or nonplanar"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    patch = next(line for line in original.splitlines() if line.split()[:1] in (["3"], ["4"]))
    path.write_text(original.replace(patch, "", 1))
    entry["source"]["sha256"] = rc.digest(path)
    with pytest.raises(rc.UnsupportedPart, match="source shell faces"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
    path.write_text(original)
    entry["source"]["sha256"] = rc.digest(path)
    primitive = tmp_path/rc.STEPPED_WALL_PRIMITIVE[0]
    primitive.write_text(primitive.read_text()+"\n0 changed identity\n")
    with pytest.raises(rc.UnsupportedPart, match="primitive identity"):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True, stepped_shell_family=True)
