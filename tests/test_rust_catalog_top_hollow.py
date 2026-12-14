"""Distinct source-faceted hollow TOP stud2, blind bore with a real roof floor."""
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
from shapely.geometry import Polygon, box
import shapely

from so101 import rust_catalog as rc

FLAGS = dict(structural_family=True, hollow_shell_family=True, stepped_shell_family=True,
             underside_pin_family=True, cut_ceiling_family=True)


@pytest.fixture(scope="module")
def source_catalog():
    value = os.environ.get("RUST_CATALOG_SOURCE")
    if not value:
        pytest.skip("set RUST_CATALOG_SOURCE for actual hollow top-stud controls")
    root = Path(value)
    return root, {e["part_id"]: e for e in json.loads((root/"catalog.json").read_text())["parts"]}


def top_fixture():
    outer = [[-.008, -.004, -.0032], [.008, .004, 0.]]
    cavity = [[-.0064, -.0024, -.0032], [.0064, .0024, -.0016]]
    profile = np.array([[math.cos(a), math.sin(a)] for a in np.arange(16)*2*math.pi/16])
    feature = {"role": "top_hollow_stud", "attachment_surface": "outer_roof", "origin_m": [0., 0., 0.],
        "basis_m_per_ldu": (np.asarray(rc.FRAME)*rc.LDU).tolist(),
        "outer_radius_ldu": 6., "inner_radius_ldu": 4.}
    reference = {"outer_bounds_m": outer, "cavity_bounds_m": cavity, "features": [feature],
                 "source_radial_profile_xz": profile.tolist()}
    reference["triangles"] = np.concatenate([rc._closed_shell_triangles(rc._shell_faces(outer, cavity)),
                                               rc._closed_radial_primitive(profile, feature)])
    # Independently enumerated CAD slabs and 16 annular prisms. No production
    # constructive_cells calls to define the expected source material.
    bounds = [([-.008, -.004, -.0016], [.008, .004, 0.]),
              ([-.008, -.004, -.0032], [-.0064, .004, -.0016]),
              ([.0064, -.004, -.0032], [.008, .004, -.0016]),
              ([-.0064, -.004, -.0032], [.0064, -.0024, -.0016]),
              ([-.0064, .0024, -.0032], [.0064, .004, -.0016])]
    candidates = [{"kind": "convex_hull", "vertices_m": [list(p) for p in itertools.product(*zip(lo, hi))],
                   "pose": copy.deepcopy(rc.IDENTITY)} for lo, hi in bounds]
    for i in range(16):
        polygon = [profile[i]*.0024, profile[(i+1) % 16]*.0024,
                   profile[(i+1) % 16]*.0016, profile[i]*.0016]
        candidates.append({"kind": "convex_hull", "vertices_m": [[x, y, z] for z in (0., .0016) for x, y in polygon],
                           "pose": copy.deepcopy(rc.IDENTITY)})
    return reference, candidates


def test_independent_hollow_top_stud_CAD_material_bore_floor_closure_mass_and_COM():
    reference, candidates = top_fixture()
    assert rc.surface_edge_incidence(reference["triangles"])["all_edges_incident_twice"]
    assert rc.constructive_contains(reference, [[.0001, .0001, .0008], [.002, .0001, .0008],
        [.0001, .0001, -.0008], [.0001, .0001, -.0024], [.0001, .0001, .0017]]) == [False, True, True, False, False]
    assert rc.validate_geometry(candidates, reference["triangles"])["status"] == "passed_sampled"
    probes = rc.source_material_probes(reference, candidates)
    assert probes["status"] == "passed", probes
    assert any(p["label"].endswith("top_bore_floor_material") and p["expected_material"] for p in probes["probes"])
    shell_volume = .016*.008*.0032-.0128*.0048*.0016
    stud_volume = 8*math.sin(2*math.pi/16)*(.0024**2-.0016**2)*.0016
    inertial = rc.nominal_solid_inertial(candidates)
    assert inertial["mass_kg"] == pytest.approx((shell_volume+stud_volume)*1050, rel=1e-12)
    shell_first_z = (.016*.008*.0032*(-.0016)-.0128*.0048*.0016*(-.0024))
    assert inertial["center_of_mass_m"][2] == pytest.approx((shell_first_z+stud_volume*.0008)/(shell_volume+stud_volume), abs=1e-15)


@pytest.mark.parametrize("mutation", ["missing_stud", "filled_bore", "capped_bore", "moved_stud", "missing_floor", "filled_cavity"])
def test_independent_candidate_defects_never_borrow_top_hollow_proof(mutation):
    reference, candidates = top_fixture()
    if mutation == "missing_stud":
        candidates = candidates[:5]
    elif mutation in ("filled_bore", "capped_bore"):
        lo, hi = (0., .0016) if mutation == "filled_bore" else (.0012, .0016)
        candidates.append(rc.shape_from_hull([[x*.0016, y*.0016, z]
            for z in (lo, hi) for x, y in reference["source_radial_profile_xz"]]))
    elif mutation == "moved_stud":
        for cell in candidates[5:]:
            cell["pose"]["xyz"] = [.003, 0., 0.]
    elif mutation == "missing_floor":
        candidates.pop(0)
    else:
        candidates.append(rc.shape_from_hull(list(itertools.product((-.0064, .0064), (-.0024, .0024), (-.0032, -.0016)))))
    if mutation == "missing_stud":
        with pytest.raises(rc.UnsupportedPart, match="solid/source bounds disagree"):
            rc.validate_geometry(candidates, reference["triangles"])
    else:
        assert rc.validate_geometry(candidates, reference["triangles"])["status"] == "failed"
    assert rc.source_material_probes(reference, candidates)["status"] == "failed"


@pytest.mark.parametrize("part_id,cells,pins,tubes,cut", [("134", 22, 1, 0, False),
    ("3794", 22, 1, 0, False), ("23893", 41, 0, 1, True)])
def test_actual_hollow_top_sources_need_distinct_opt_in_and_keep_real_join(source_catalog, part_id, cells, pins, tubes, cut):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries[part_id], **FLAGS)
    with pytest.raises(rc.UnsupportedPart, match="requires explicit structural and hollow-shell"):
        rc.source_primitive_reference(root, entries[part_id], top_hollow_stud_family=True)
    reference = rc.source_primitive_reference(root, entries[part_id], top_hollow_stud_family=True, **FLAGS)
    summary = rc.structural_family_summary(reference)
    assert summary["convex_cells"] == cells and summary["positive_studs"] == 0
    assert summary["positive_top_hollow_studs"] == 1 and summary["positive_underside_pins"] == pins
    assert summary["positive_tubes"] == tubes and reference["cut_ceiling_used"] is cut
    assert summary["closed_material_components"]["all_edges_incident_twice"]
    feature = next(f for f in reference["features"] if f.get("role") == "top_hollow_stud")
    assert feature["primitive_sha256"] == rc.TOP_HOLLOW_STUD_PRIMITIVE[1]
    assert feature["outer_radius_ldu"] == 6. and feature["inner_radius_ldu"] == 4.
    assert feature["axis_bounds_ldu"] == [-4., 0.] and feature["attachment_surface"] == "outer_roof"
    assert feature["origin_m"][2] == pytest.approx(reference["outer_bounds_m"][1][2], abs=1e-12)
    if cut:
        # The outer TOP stud never cuts the inner cavity ceiling, even though
        # both have a nonzero inner radius. Only actual stud4 does so here.
        assert len(reference["source_ceiling_coverage"]["attachment_regions"]) == 1
        assert reference["source_ceiling_coverage"]["attachment_regions"][0]["primitive"].endswith("/stud4.dat")
    part = rc.convert_source_only(root, entries[part_id], top_hollow_stud_family=True, **FLAGS)
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["geometry"]["tolerance_m"] == .00011
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["appearance"]["source"] == entries[part_id]["source"]
    assert part["provenance"]["licenses"] == entries[part_id].get("licenses", [])
    assert part["inertial"]["measured"] is False


def copy_tree(root, entry, target):
    for dependency in rc.provenance_tree(root, entry)["dependencies"]:
        path = target/dependency["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/dependency["path"], path)


@pytest.mark.parametrize("mutation", ["missing_roof", "missing_bore_floor", "filled_open_bore", "wrong_attachment",
    "underside", "downward_at_roof", "escaped", "sheared", "noncircular", "negative", "zero_radius", "duplicate_overlap",
    "changed_primitive", "changed_ring", "extra_rib"])
def test_actual_source_hollow_top_join_transform_sign_identity_defects_reject(source_catalog, tmp_path, mutation):
    root, entries = source_catalog
    entry = entries["134"]
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/3794a.dat"
    original = path.read_text()
    stud = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud2.dat"
    if mutation in ("changed_primitive", "changed_ring"):
        primitive = rc.TOP_HOLLOW_STUD_PRIMITIVE[0] if mutation == "changed_primitive" else rc.TOP_HOLLOW_STUD_RING[0]
        changed = tmp_path/primitive
        changed.write_text(changed.read_text()+"\n0 modified identity\n")
    elif mutation in ("missing_roof", "missing_bore_floor"):
        target = tmp_path/"source/ldraw/p/box4.dat"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/"source/ldraw/p/box4.dat", target)
        original = original.replace("0 -8 0 0 0 10 box5.dat", "0 -8 0 0 0 10 box4.dat")
        if mutation == "missing_bore_floor":
            profile = np.asarray(top_fixture()[0]["source_radial_profile_xz"])*4
            region = box(-20, -10, 20, 10).difference(Polygon(profile))
            for triangle in shapely.constrained_delaunay_triangles(region).geoms:
                xyz = [[float(x), 0., float(z)] for x, z in list(triangle.exterior.coords)[:3]]
                original += "\n3 16 "+" ".join(str(v) for p in xyz for v in p)
        path.write_text(original)
    else:
        replacements = {
            "filled_open_bore": stud+"\n1 16 0 -4 0 4 0 0 0 1 0 0 0 4 4-4disc.dat",
            "wrong_attachment": "1 16 0 -1 0 1 0 0 0 1 0 0 0 1 stud2.dat",
            "underside": "1 16 0 4 0 1 0 0 0 -1 0 0 0 1 stud2.dat",
            "downward_at_roof": "1 16 0 0 0 1 0 0 0 -1 0 0 0 1 stud2.dat",
            "noncircular": "1 16 0 0 0 2 0 0 0 1 0 0 0 1 stud2.dat",
            "duplicate_overlap": stud+"\n"+stud,
            "escaped": "1 16 30 0 0 1 0 0 0 1 0 0 0 1 stud2.dat",
            "sheared": "1 16 0 0 0 1 .1 0 0 1 0 0 0 1 stud2.dat",
            "negative": "0 BFC INVERTNEXT\n"+stud,
            "zero_radius": "1 16 0 0 0 0 0 0 0 1 0 0 0 0 stud2.dat",
            "extra_rib": stud+"\n4 16 0 5 -2 0 7 -2 0 7 2 0 5 2"}
        assert stud in original
        path.write_text(original.replace(stud, replacements[mutation]))
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(tmp_path, entry, top_hollow_stud_family=True, **FLAGS)


def test_actual_hollow_top_dimensions_follow_source_affine_not_nominal_size(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = entries["134"]
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/3794a.dat"
    before = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud2.dat"
    after = "1 16 0 0 0 1.2 0 0 0 2 0 0 0 1.2 stud2.dat"
    original = path.read_text()
    assert before in original
    path.write_text(original.replace(before, after))
    old = rc.convert_source_only(root, entry, top_hollow_stud_family=True, **FLAGS)
    new = rc.convert_source_only(tmp_path, entry, top_hollow_stud_family=True, **FLAGS)
    assert new["validation"]["geometry"]["status"] == "passed_sampled"
    assert new["validation"]["material_probes"]["status"] == "passed"
    reference = new["validation"]["material_reference"]
    stud = next(f for f in reference["features"] if f.get("role") == "top_hollow_stud")
    np.testing.assert_allclose(stud["basis_m_per_ldu"], np.asarray(rc.FRAME) @ np.diag([1.2, 2., 1.2])*rc.LDU, atol=1e-16)
    profile = Polygon(reference["source_radial_profile_xz"])
    old_volume = profile.area*(6.**2-4.**2)*4.*rc.LDU**3
    expected_extra_mass = old_volume*(1.2**2*2.-1.)*1050.
    assert new["inertial"]["mass_kg"]-old["inertial"]["mass_kg"] == pytest.approx(expected_extra_mass, rel=1e-11)


def test_hollow_top_grammar_is_pending_separate_and_mode_cached(source_catalog):
    root, entries = source_catalog
    index = rc.SourceClosureIndex(root)
    old = index.classify(entries["134"], hollow_shell_family=True, underside_pin_family=True)
    new = index.classify(entries["134"], hollow_shell_family=True, underside_pin_family=True, top_hollow_stud_family=True)
    again = index.classify(entries["134"], hollow_shell_family=True, underside_pin_family=True)
    assert old["closure_sha256"] == new["closure_sha256"]
    assert old == again
    assert new["status"] == "pending"  # never source material/geometry/Rust admission
    assert old["grammar"]["top_hollow_studs"] == 0 and new["grammar"]["top_hollow_studs"] == 1
    assert new["grammar"]["studs"] == new["grammar"]["tubes"] == 0
    assert new["grammar"]["underside_pins"] == 1
    assert new["grammar"]["residual_triangles"] < old["grammar"]["residual_triangles"]


def test_actual_hollow_top_mirror_translation_inertia_and_appearance(source_catalog, tmp_path):
    root, entries = source_catalog
    entry = copy.deepcopy(entries["134"])
    copy_tree(root, entry, tmp_path)
    path = tmp_path/"source/ldraw/parts/wrapped.dat"
    path.write_text("1 16 20 10 30 -1 0 0 0 1 0 0 0 1 134.dat\n")
    entry["part_id"] = "wrapped_top_hollow"
    entry["source"] = {"path": "source/ldraw/parts/wrapped.dat", "sha256": rc.digest(path)}
    old = rc.convert_source_only(root, entries["134"], top_hollow_stud_family=True, **FLAGS)
    new = rc.convert_source_only(tmp_path, entry, top_hollow_stud_family=True, **FLAGS)
    assert new["validation"]["geometry"]["status"] == "passed_sampled"
    assert new["validation"]["material_probes"]["status"] == "passed"
    mirror, offset = np.diag([-1., 1., 1.]), np.asarray(rc.FRAME) @ np.array([20., 10., 30.])*rc.LDU
    a, b = old["inertial"], new["inertial"]
    assert b["mass_kg"] == pytest.approx(a["mass_kg"], rel=1e-12)
    np.testing.assert_allclose(b["center_of_mass_m"], mirror @ a["center_of_mass_m"]+offset, atol=1e-14)
    def tensor(inertial):
        axes = rc.rotation(inertial["principal_axes_wxyz"])
        return axes @ np.diag(inertial["diagonal_kg_m2"]) @ axes.T
    np.testing.assert_allclose(tensor(b), mirror @ tensor(a) @ mirror.T, rtol=1e-10, atol=1e-20)
    assert new["appearance"]["surface_colours_ldraw"] == old["appearance"]["surface_colours_ldraw"]


@pytest.mark.parametrize("part_id", ["2431p00", "3068bp01", "10132", "10353", "11203p01", "19729p00"])
def test_no_print_or_nonrectangular_or_protruding_tube_override(source_catalog, part_id):
    root, entries = source_catalog
    with pytest.raises(rc.UnsupportedPart):
        rc.source_primitive_reference(root, entries[part_id], top_hollow_stud_family=True, **FLAGS)


def test_all_prior_cut_proofs_keys_and_face_rejections_unchanged_if_requested(source_catalog):
    value = os.environ.get("RUST_CATALOG_CUT_SCAN")
    if not value:
        pytest.skip("set previous cut scan for regression-only replay; not a new scan")
    root, entries = source_catalog
    previous = json.loads((Path(value)/"structural-scan.json").read_text())
    proved = [r for r in previous["entries"] if r["status"] == "structure_proved"]
    rejected = [r for r in previous["entries"] if r["reason"] == "UnsupportedPart: source shell faces do not cover the proposed material shell"]
    assert len(proved) == 1471 and len(rejected) == 117
    for row in proved:
        for enabled in (False, True):
            reference = rc.source_primitive_reference(root, entries[row["part_id"]], top_hollow_stud_family=enabled, **FLAGS)
            assert rc.structural_family_summary(reference)["physical_geometry_family_key"] == row["structure"]["physical_geometry_family_key"], row["part_id"]
    for row in rejected:
        with pytest.raises(rc.UnsupportedPart):
            rc.source_primitive_reference(root, entries[row["part_id"]], top_hollow_stud_family=True, **FLAGS)


@pytest.mark.parametrize("part_id,cells,studs", [("134", 22, 1), ("23893", 41, 1), ("103c", 37, 2)])
def test_actual_blind_top_hollow_rust04_after_source_proof(source_catalog, part_id, cells, studs):
    legophys = pytest.importorskip("legophys")
    assert legophys.__version__ == "0.4.0"
    root, entries = source_catalog
    part = rc.convert_source_only(root, entries[part_id], top_hollow_stud_family=True, **FLAGS)
    assert len(part["shapes"]) == cells
    assert part["validation"]["geometry"]["status"] == "passed_sampled"
    assert part["validation"]["geometry"]["tolerance_m"] == .00011
    assert part["validation"]["material_probes"]["status"] == "passed"
    assert part["validation"]["material_reference"]["positive_top_hollow_studs"] == studs
    if part_id == "103c":
        assert any(d["path"] == "source/ldraw/parts/3751.dat" for d in part["provenance"]["dependencies"])
    assert part["appearance"]["source"] == entries[part_id]["source"]
    result = rc.rust_drop_check(part)
    assert result["import_status"] == result["drop_status"] == result["mass_inertia_import_status"] == "passed", result
    assert result["engine_binary_sha256"] == "a84140d31df80ab7aea0ecea7f6270753ec715b8e69b4cc51797691c8dca2177"
    assert result["body_mass_properties"][0]["name"] == part_id+"#1"


def test_actual_top_hollow_scan_and_worker_receipts_if_requested():
    value, old_value = os.environ.get("RUST_CATALOG_TOP_HOLLOW_SCAN"), os.environ.get("RUST_CATALOG_CUT_SCAN")
    if not value or not old_value:
        pytest.skip("set new top-hollow and previous cut scan paths for regression/proof/worker audit")
    directory = Path(value)
    new = json.loads((directory/"structural-scan.json").read_text())
    old = json.loads((Path(old_value)/"structural-scan.json").read_text())
    assert new["phase"] == "complete" and new["top_hollow_stud_family"]
    assert new["source_catalog_sha256"] == old["source_catalog_sha256"]
    assert new["source_dependency_sha256"] == old["source_dependency_sha256"]
    assert len(new["source_dependency_sha256"]) == 30105
    rows = {r["part_id"]: r for r in new["entries"]}
    old_rows = {r["part_id"]: r for r in old["entries"]}
    assert len(rows) == new["source_only_denominator"] == 19447
    prior = {p for p, r in old_rows.items() if r["status"] == "structure_proved"}
    assert len(prior) == 1471
    for part_id in prior:
        assert rows[part_id]["status"] == "structure_proved"
        assert rows[part_id]["structure"]["physical_geometry_family_key"] == old_rows[part_id]["structure"]["physical_geometry_family_key"]
    quarantined = [p for p, r in old_rows.items() if r["reason"] == "UnsupportedPart: source shell faces do not cover the proposed material shell"]
    assert len(quarantined) == 117
    for part_id in quarantined:
        assert rows[part_id]["status"] == "structure_rejected"
    proved = {p for p, r in rows.items() if r["status"] == "structure_proved"}
    assert len(proved) == 1480 and len(new["families"]) == 63
    assert len(proved-prior) == 9
    assert proved == {p for f in new["families"].values() for p in f["entry_ids"]}
    assert all(rows[p]["structure"]["positive_top_hollow_studs"] > 0 for p in proved-prior)
    assert new["rust_imports_checked"] == new["physics_checks_passed"] == 0
    assert not new["canonical_pointer_changed"]
    attempts = 0
    for row in rows.values():
        if row["status"] in ("structure_proved", "structure_rejected"):
            attempts += 1
            receipt = json.loads((directory/"structural-receipts"/f"{row['part_id']}.json").read_text())
            assert receipt["fingerprint"] == new["configuration_fingerprint"]
            assert receipt["closure_sha256"] == row["closure_sha256"]
            assert receipt["worker"]["exitcode"] == 0 and receipt["worker"]["response_written"] is True
    assert attempts == new["entry_status_counts"]["structure_proved"]+new["entry_status_counts"]["structure_rejected"] == 2636
    assert rows["134"]["status"] == rows["23893"]["status"] == "structure_proved"
    assert rows["2431p00"]["status"] == rows["3068bp01"]["status"] == rows["19729p00"]["status"] == "structure_rejected"


def test_top_hollow_cli_requires_explicit_parent_modes(tmp_path):
    script = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    run = subprocess.run([sys.executable, str(script), "--catalog", str(tmp_path/"catalog.json"),
        "--solid-root", str(tmp_path/"solids"), "--output", str(tmp_path/"output"), "--top-hollow-stud-family"],
        capture_output=True, text=True, timeout=30)
    assert run.returncode != 0
    assert "--top-hollow-stud-family requires --structural-family --hollow-shell-family" in run.stderr
