"""Open cavity walls plus an explicit cut ceiling are not a relabelled box5."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from so101 import rust_catalog as rc


@pytest.fixture(scope="module")
def source_catalog():
    value = os.environ.get("RUST_CATALOG_SOURCE")
    if not value:
        pytest.skip("set RUST_CATALOG_SOURCE for actual cut-ceiling source controls")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


def cut_fixture():
    # Independent CAD stepped shell and one hollow polygonal tube.
    layers = [[[-.0076, -.0076, -.0032], [.0076, .0076, -.0028]],
              [[-.008, -.008, -.0028], [.008, .008, 0.]]]
    cavity = [[-.0064, -.0064, -.0032], [.0064, .0064, -.0016]]
    material_faces, layers = rc._stepped_shell_faces(layers, cavity)
    profile = np.array([[np.cos(a), np.sin(a)] for a in np.arange(16)*2*np.pi/16])
    feature = {"primitive": "synthetic_hollow_tube", "origin_m": [0., 0., -.0016],
        "basis_m_per_ldu": (np.asarray(rc.FRAME) @ np.diag([1., -1., 1.])*rc.LDU).tolist(),
        "outer_radius_ldu": 8., "inner_radius_ldu": 6.}
    coverage_faces, audit = rc._cut_ceiling_coverage_faces(material_faces, cavity, [feature], profile)
    reference = {"outer_bounds_m": [[-.008, -.008, -.0032], [.008, .008, 0.]],
        "cavity_bounds_m": cavity, "outer_layers_m": layers, "features": [feature],
        "source_radial_profile_xz": profile.tolist()}
    reference["triangles"] = np.concatenate([rc._closed_shell_triangles(material_faces),
                                               rc._closed_radial_primitive(profile, feature)])
    return reference, material_faces, coverage_faces, audit


def test_cut_coverage_is_exact_material_annulus_not_filled_outer_disc():
    reference, material_faces, coverage_faces, audit = cut_fixture()
    residual = rc._closed_shell_triangles(coverage_faces)
    assert rc._prove_shell_face_coverage(residual, coverage_faces) < 1e-16
    with pytest.raises(rc.UnsupportedPart, match="source shell faces"):
        rc._prove_shell_face_coverage(residual, material_faces)
    ceiling = next(poly for axis, plane, sign, poly in coverage_faces if axis == 2 and sign == -1 and abs(plane+.0016) < 1e-12)
    assert ceiling.contains(Point(.000111, .000111))  # actual material ceiling inside the bore
    assert not ceiling.contains(Point(.0028, .000111))  # material continues into attached tube; not an exterior face
    assert audit["source_ceiling_face_fabricated"] is False
    assert audit["attachment_regions"][0]["material_region"] == "faceted_annulus_outer_minus_inner"
    assert rc.surface_edge_incidence(reference["triangles"])["all_edges_incident_twice"]
    cells = rc.constructive_cells(reference)
    assert rc.validate_geometry(cells, reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, cells)["status"] == "passed"


def test_missing_bore_ceiling_disc_or_added_interface_face_cannot_be_excused_as_attachment():
    reference, material_faces, coverage_faces, _ = cut_fixture()
    residual = rc._closed_shell_triangles(coverage_faces)
    inner = Polygon(np.asarray(reference["source_radial_profile_xz"])*6*rc.LDU)
    remove = np.array([np.max(abs(t[:, 2]+.0016)) < 1e-12 and inner.contains(Point(t[:, :2].mean(0))) for t in residual])
    assert remove.any()
    with pytest.raises(rc.UnsupportedPart, match="source shell faces"):
        rc._prove_shell_face_coverage(residual[~remove], coverage_faces)
    # Adding an uncut rectangular ceiling would hide the distinct source join.
    with pytest.raises(rc.UnsupportedPart, match="source shell faces"):
        rc._prove_shell_face_coverage(rc._closed_shell_triangles(material_faces), coverage_faces)
    wrong = copy.deepcopy(reference["features"])
    wrong[0].update({"inner_radius_ldu": 0., "role": "underside_pin"})
    filled_disc_faces, _ = rc._cut_ceiling_coverage_faces(material_faces, reference["cavity_bounds_m"], wrong,
                                                        np.asarray(reference["source_radial_profile_xz"]))
    with pytest.raises(rc.UnsupportedPart, match="source shell faces"):
        rc._prove_shell_face_coverage(residual, filled_disc_faces)


def test_cut_ceiling_requires_actual_positive_attachment_not_just_open_walls():
    reference, material_faces, _, _ = cut_fixture()
    with pytest.raises(rc.UnsupportedPart, match="actual known positive cavity attachments"):
        rc._cut_ceiling_coverage_faces(material_faces, reference["cavity_bounds_m"], [], np.asarray(reference["source_radial_profile_xz"]))


def test_actual_open_walls_and_explicit_cut_ceiling_are_source_proved_not_relabelled(source_catalog):
    root, entries = source_catalog
    entry = entries["3068bp00"]
    assert not entry.get("mjcf")
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True,
                                      stepped_shell_family=True, underside_pin_family=True)
    with pytest.raises(rc.UnsupportedPart, match="requires explicit structural and hollow-shell"):
        rc.source_primitive_reference(root, entry, cut_ceiling_family=True)
    reference = rc.source_primitive_reference(root, entry, structural_family=True, hollow_shell_family=True,
        stepped_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)
    assert reference["cut_ceiling_used"]
    assert reference["cavity_source_convention"] == "open_box4_with_explicit_attachment_cut_ceiling"
    wall = reference["observed_open_cavity_walls"]
    assert wall["primitive"] == "source/ldraw/p/box4.dat" and wall["source_ceiling_face_present_in_primitive"] is False
    assert wall["source_bfc_inverted"] and wall["observed_open_ends"]
    assert "source/ldraw/p/box5.dat" not in {d["path"] for d in reference["source_dependencies"]}
    assert reference["shell_surface_symmetric_difference_m2"] < 1e-16
    summary = rc.structural_family_summary(reference)
    assert summary["convex_cells"] == 25 and summary["closed_material_components"]["all_edges_incident_twice"]
    assert rc.validate_geometry(rc.constructive_cells(reference), reference["triangles"])["status"] == "passed_sampled"
    assert rc.source_material_probes(reference, rc.constructive_cells(reference))["status"] == "passed"


@pytest.mark.parametrize("mutation", ["missing_tube", "filled_bore", "misplaced_tube"])
def test_actual_cut_interface_still_requires_the_real_hollow_tube_material(source_catalog, mutation):
    root, entries = source_catalog
    reference = rc.source_primitive_reference(root, entries["3068bp00"], structural_family=True, hollow_shell_family=True,
        stepped_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)
    cells = rc.constructive_cells(reference)
    assert len(cells) == 25 and len(reference["features"]) == 1
    if mutation == "missing_tube":
        cells = cells[:9]
    elif mutation == "misplaced_tube":
        for cell in cells[9:]:
            cell["pose"]["xyz"] = [.002, 0., 0.]
    else:
        feature = reference["features"][0]
        profile = np.asarray(reference["source_radial_profile_xz"])*feature["inner_radius_ldu"]
        local = np.array([[x, y, z] for y in (-4., 0.) for x, z in profile])
        cells.append(rc.shape_from_hull(local @ np.asarray(feature["basis_m_per_ldu"]).T+np.asarray(feature["origin_m"])))
    assert rc.validate_geometry(cells, reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, cells)["status"] == "failed"


@pytest.mark.parametrize("part_id", ["3004p01", "2431p02", "3068ap01", "3070"])
def test_existing_box5_recipe_and_geometry_key_do_not_change(source_catalog, part_id):
    root, entries = source_catalog
    flags = dict(structural_family=True, hollow_shell_family=True, stepped_shell_family=True, underside_pin_family=True)
    old = rc.source_primitive_reference(root, entries[part_id], **flags)
    new = rc.source_primitive_reference(root, entries[part_id], cut_ceiling_family=True, **flags)
    assert not new["cut_ceiling_used"]
    assert new["cavity_source_convention"] == "inverted_box5_with_source_ceiling_face"
    assert rc.structural_family_summary(old)["physical_geometry_family_key"] == rc.structural_family_summary(new)["physical_geometry_family_key"]


def test_closure_grammar_records_open_walls_separately_and_never_renames_them_box5(source_catalog):
    root, entries = source_catalog
    index = rc.SourceClosureIndex(root)
    old = index.classify(entries["3068bp00"], hollow_shell_family=True, underside_pin_family=True)
    new = index.classify(entries["3068bp00"], hollow_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)
    assert old["status"] == "unsupported_grammar"
    assert old["reason"] == "requires_exactly_one_inverted_box5_cavity"
    assert new["grammar"]["cavities"] == old["grammar"]["cavities"] == 0
    assert new["grammar"]["open_wall_cavities"] == 1
    assert new["status"] == "pending"  # a source candidate, NOT a material/geometry/Rust pass
    assert old["closure_sha256"] == new["closure_sha256"]


def copy_tree(root, entry, target):
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = target/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)


@pytest.mark.parametrize("mutation", ["missing_bore_disc", "missing_background", "larger_gap", "filled_interface", "wrong_tube_pose", "wrong_cavity_pose", "changed_wall_hash", "extra_rib"])
def test_actual_source_interface_defects_and_wrong_transforms_stay_rejected(source_catalog, tmp_path, mutation):
    root, entries = source_catalog
    entry = entries["3068bp00"]
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/s/3068bs01.dat"
    original = path.read_text()
    if mutation == "changed_wall_hash":
        wall = tmp_path/rc.STEPPED_WALL_PRIMITIVE[0]
        wall.write_text(wall.read_text()+"\n0 modified wall identity\n")
    else:
        disc = "1 16 0 4 0 6 0 0 0 -1 0 0 0 6 4-4disc.dat"
        ndis = "1 16 0 4 0 8 0 0 0 -1 0 0 0 8 4-4ndis.dat"
        replacements = {"missing_bore_disc": (disc, "0 bore ceiling deliberately missing"),
            "missing_background": (ndis, "0 outside ceiling deliberately missing"),
            "larger_gap": (ndis, "1 16 0 4 0 9 0 0 0 -1 0 0 0 9 4-4ndis.dat"),
            "filled_interface": (ndis, ndis+"\n1 16 0 4 0 2 0 0 0 -1 0 0 0 2 4-4ring3.dat"),
            "wrong_tube_pose": ("1 16 0 4 0 1 0 0 0 -1 0 0 0 1 stud4.dat", "1 16 6 4 0 1 0 0 0 -1 0 0 0 1 stud4.dat"),
            "wrong_cavity_pose": ("0 4 0 16 0 0 0 4 0 0 0 16 box4.dat", "0 4 0 16 0 0 0 4 1 0 0 16 box4.dat"),
            "extra_rib": (ndis, ndis+"\n4 16 0 5 -2 0 7 -2 0 7 2 0 5 2")}
        before, after = replacements[mutation]
        assert before in original
        path.write_text(original.replace(before, after))
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(tmp_path, entry, structural_family=True, hollow_shell_family=True,
            stepped_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)


def test_actual_cut_interface_mirror_translation_and_inertia_are_preserved(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["3068bp00"])
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/wrapped.dat"
    path.write_text("1 16 20 10 30 -1 0 0 0 1 0 0 0 1 3068bp00.dat\n")
    entry["part_id"] = "wrapped_cut_ceiling"
    entry["source"] = {"path": "source/ldraw/parts/wrapped.dat", "sha256": rc.digest(path)}
    flags = dict(structural_family=True, hollow_shell_family=True, stepped_shell_family=True,
                 underside_pin_family=True, cut_ceiling_family=True)
    original = rc.convert_source_only(root, entries["3068bp00"], **flags)
    transformed = rc.convert_source_only(tmp_path, entry, **flags)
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
    assert transformed["appearance"]["surface_colours_ldraw"] == original["appearance"]["surface_colours_ldraw"]


@pytest.mark.parametrize("part_id", ["2431p00", "10132", "10353", "11203p01"])
def test_other_source_limits_and_unproved_print_closure_do_not_get_overridden(source_catalog, part_id):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries[part_id], structural_family=True, hollow_shell_family=True,
            stepped_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)


def test_actual_cut_ceiling_rust04_representative_after_source_proof(source_catalog):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries["3068bp00"], structural_family=True,
        hollow_shell_family=True, stepped_shell_family=True, underside_pin_family=True, cut_ceiling_family=True)
    assert len(part["shapes"]) == 25
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["geometry"]["tolerance_m"] == .00011
    assert part["validation"]["material_probes"]["status"] == "passed"
    reference = part["validation"]["material_reference"]
    assert reference["cut_ceiling_used"]
    assert reference["source_ceiling_coverage"]["source_ceiling_face_fabricated"] is False
    assert part["appearance"]["source"] == entries["3068bp00"]["source"]
    assert part["inertial"]["measured"] is False
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == "passed", result
    assert result["body_mass_properties"][0]["name"] == "3068bp00#1"


def test_actual_cut_scan_preserves_old_keys_and_checks_worker_exits_if_requested():
    value, old_value = os.environ.get("RUST_CATALOG_CUT_SCAN"), os.environ.get("RUST_CATALOG_PIN_SCAN")
    if not value or not old_value:
        pytest.skip("set cut and previous pin scan paths for proof/worker evidence checks")
    directory = Path(value)
    new = json.loads((directory/"structural-scan.json").read_text())
    old = json.loads((Path(old_value)/"structural-scan.json").read_text())
    assert new["phase"] == "complete" and new["cut_ceiling_family"]
    assert new["source_catalog_sha256"] == old["source_catalog_sha256"]
    assert new["source_dependency_sha256"] == old["source_dependency_sha256"]
    assert len(new["source_dependency_sha256"]) == 30105
    rows = {r["part_id"]: r for r in new["entries"]}
    old_proved = {r["part_id"]: r for r in old["entries"] if r["status"] == "structure_proved"}
    assert len(rows) == new["source_only_denominator"] == 19447
    assert len(old_proved) == 1225
    for part_id, row in old_proved.items():
        assert rows[part_id]["status"] == "structure_proved"
        assert rows[part_id]["structure"]["physical_geometry_family_key"] == row["structure"]["physical_geometry_family_key"]
    proved = {r["part_id"] for r in rows.values() if r["status"] == "structure_proved"}
    assert len(proved) == 1471 and len(new["families"]) == 60
    assert proved == {part_id for f in new["families"].values() for part_id in f["entry_ids"]}
    added = proved-old_proved.keys()
    assert len(added) == 246
    assert {rows[p]["structure"]["physical_geometry_family_key"] for p in added} == {
        "3e72012718bb25956ebc47f96e39c3697e359782cf696019ad7fbeca80bb7a2b"}
    assert new["rust_imports_checked"] == new["physics_checks_passed"] == 0
    assert not new["canonical_pointer_changed"]
    attempts = 0
    for row in rows.values():
        if row["status"] in ("structure_proved", "structure_rejected"):
            attempts += 1
            receipt = json.loads((directory/"structural-receipts"/f"{row['part_id']}.json").read_text())
            assert receipt["fingerprint"] == new["configuration_fingerprint"]
            assert receipt["closure_sha256"] == row["closure_sha256"]
            assert receipt["worker"]["exitcode"] == 0
            assert receipt["worker"]["response_written"] is True
    assert attempts == 2635
    assert rows["3068bp00"]["grammar"]["cavities"] == 0
    assert rows["3068bp00"]["grammar"]["open_wall_cavities"] == 1
    assert rows["3068bp01"]["status"] == rows["2431p00"]["status"] == "structure_rejected"


def test_cut_cli_requires_explicit_parent_grammars(tmp_path):
    script = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    run = subprocess.run([sys.executable, str(script), "--catalog", str(tmp_path/"catalog.json"),
        "--solid-root", str(tmp_path/"solids"), "--output", str(tmp_path/"output"), "--cut-ceiling-family"],
        capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "--cut-ceiling-family requires --structural-family --hollow-shell-family" in run.stderr
