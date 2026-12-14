"""CPU-only grader/identity/split checks; no MuJoCo dynamics or GL."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from so101.rust_demonstrations import (
    Rules, family_split, grade_episode, validate_transition, write_new,
    verify_runtime, canonical,
)


def fixture():
    def state(tick):
        return {"tick": tick, "time_s": tick*.1,
                "body_poses_xyz_wxyz": [[.2, 0, .02, 1, 0, 0, 0]],
                "body_velocities_m_s_rad_s": [[0]*6],
                "joint_positions_rad": [0]*6, "joint_velocities_rad_s": [0]*6,
                "arm_poses_xyz_wxyz": [[.2, 0, .02, 1, 0, 0, 0]]*6,
                "arm_velocities_m_s_rad_s": [[0]*6]*6}
    episode = {"mapping": {"body_names": ["brick_1"], "body_ids": [1]},
               "task": {"kind": "grasp_window", "target_body_name": "brick_1", "target_body_id": 1},
               "settlement": {"settled": True}, "grading_rules": asdict(Rules())}
    rows = [{"index": i, "dt_s": .1, "pre": state(i), "post": state(i+1),
             "action": {"kind": "joint_position_target", "units": "radian", "joint_targets_rad": [0]*6, "ticks": 1},
             "diagnostics": {"target_body_id": 1, "jaw_loads_n": [.1, .1],
                 "all_native_ticks_checked": True, "substep_max_overlap_m": 0.,
                 "substep_max_static_overlap_m": 0.}}
            for i in range(15)]
    return episode, rows


def test_hold_is_not_lift_or_admission():
    episode, rows = fixture()
    result = grade_episode(episode, rows)
    assert result["physical_pass"]
    assert result["pinch_contact"] and result["hold_observed"]
    assert not result["full_task_success"]
    assert not result["unsupported_lift_verified"]
    assert result["benchmark_only"]
    episode["task"]["kind"] = "lift"
    result = grade_episode(episode, rows)
    assert not result["physical_pass"]
    assert "unsupported_lift_force_evidence_unavailable" in result["reasons"]


def test_wrong_piece_fails():
    episode, rows = fixture()
    rows[-1]["diagnostics"]["target_body_id"] = 2
    assert "wrong_target_identity" in grade_episode(episode, rows)["reasons"]
    episode["task"]["target_body_name"] = "brick_2"
    assert grade_episode(episode, rows)["reasons"] == ["wrong_target_identity"]


@pytest.mark.parametrize("field,reason", [
    ("substep_max_overlap_m", "body_arm_self_or_obstacle_overlap"),
    ("substep_max_static_overlap_m", "table_or_static_obstacle_overlap"),
])
def test_wall_fixed_jaw_or_self_penetration_fails(field, reason):
    episode, rows = fixture()
    rows[0]["diagnostics"][field] = .002
    result = grade_episode(episode, rows)
    assert not result["physical_pass"]
    assert reason in result["reasons"]


def test_nohold_and_unilateral_fails():
    episode, rows = fixture()
    for row in rows:
        row["diagnostics"]["jaw_loads_n"] = [.1, 0.]
    result = grade_episode(episode, rows)
    assert not result["hold_observed"]
    assert "no_bilateral_low_relative_motion_hold" in result["reasons"]


def test_slipping_bilateral_contacts_are_not_hold():
    episode, rows = fixture()
    for i, row in enumerate(rows):
        row["pre"]["body_poses_xyz_wxyz"][0][0] += .005*i
        row["post"]["body_poses_xyz_wxyz"][0][0] += .005*(i+1)
    assert not grade_episode(episode, rows)["physical_pass"]


def test_unsettled_or_unchecked_fails_closed():
    episode, rows = fixture()
    episode["settlement"]["settled"] = False
    rows[0]["diagnostics"]["all_native_ticks_checked"] = False
    result = grade_episode(episode, rows)
    assert "initial_scene_not_settled" in result["reasons"]
    assert "incomplete_substep_overlap_evidence" in result["reasons"]


def test_transition_alignment_units_and_complete_state():
    episode, rows = fixture()
    validate_transition(rows[0], episode["mapping"])
    for mutation in (lambda r: r["action"].update(units="degrees"),
                     lambda r: r["post"].update(tick=3),
                     lambda r: r["post"].update(joint_velocities_rad_s=[0]*5),
                     lambda r: r["action"].update(joint_targets_rad=[float("nan")]*6)):
        row = deepcopy(rows[0]); mutation(row)
        with pytest.raises(ValueError):
            validate_transition(row, episode["mapping"])
    with pytest.raises(ValueError, match="continuity"):
        validate_transition(rows[1], episode["mapping"], rows[0]["pre"])


def test_family_split_never_leaks_siblings_and_is_order_independent():
    episodes = [{"episode_id": f"{i}-{j}", "family_id": f"pile-{i}"}
                for i in range(20) for j in range(3)]
    a = family_split(episodes)
    assert a == family_split(list(reversed(episodes)))
    assert not set(a["families"]["train"]) & set(a["families"]["validation"])
    assert sum(v["episodes"] for v in a["counts"].values()) == 60
    for i in range(20):
        assert any(all(f"{i}-{j}" in group for j in range(3)) for group in a["episodes"].values())
    with pytest.raises(ValueError, match="duplicate"):
        family_split(episodes + [episodes[0]])


def test_small_split_does_not_fabricate_holdout():
    result = family_split([{"episode_id": "one", "family_id": "one"}], validation_fraction=0.)
    assert result["counts"]["validation"] == {"episodes": 0, "families": 0}
    assert result["empty_holdout_warning"]


def test_immutable_publication_and_json_finite(tmp_path):
    path = tmp_path / "episode.json"
    write_new(path, {"value": 1})
    with pytest.raises(FileExistsError):
        write_new(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}
    with pytest.raises(ValueError):
        canonical({"nan": float("nan")})


def test_runtime_rejects_wrong_build_before_native_restore(monkeypatch):
    monkeypatch.setattr("so101.rust_demonstrations.runtime_identity", lambda: {
        "package_version": "0.3.0", "native_sha256": "actual", "machine": "aarch64"})
    episode = {"physics": {"package_version": "0.3.0", "native_sha256": "other", "machine": "aarch64"}}
    with pytest.raises(ValueError, match="native_sha256"):
        verify_runtime(episode)


def test_optional_native_transition_and_fail_atomic_reset(tmp_path):
    legophys = pytest.importorskip("legophys")
    world = legophys.World.primitive_3001()
    world.add([0, 0, .03], [1, 0, 0, 0])
    snapshot = bytes(world.save())
    before = world.poses()
    world.step(4)
    assert world.tick == 4
    world.reset(snapshot)
    assert world.tick == 0
    assert world.poses() == before
    with pytest.raises(ValueError):
        world.reset(b"LEGOPHYS\x00\x02invalid")
    assert world.poses() == before


def test_exact_threshold_not_rejected_by_float_sum():
    episode, rows = fixture()
    # First action initializes the relative-position baseline; the following ten
    # 0.1s intervals must meet exactly 1s, not fail at 0.9999999999999999.
    result = grade_episode(episode, rows[:11])
    assert result["physical_pass"]


def native_tick_fixture():
    episode, rows = fixture()
    episode["grading_evidence"] = "native-tick-v1"
    for row in rows:
        row["diagnostics"]["tick_evidence"] = [{
            "tick": row["post"]["tick"], "target_body_id": 1,
            "relative_position_m": [0., 0., 0.],
            "relative_quaternion_wxyz": [1., 0., 0., 0.],
            "jaw_loads_n": [.1, .1], "target_z_m": .02,
            "max_overlap_m": 0., "max_static_overlap_m": 0.}]
    return episode, rows


def test_native_tick_hold_and_interior_transient_nohold():
    episode, rows = native_tick_fixture()
    assert grade_episode(episode, rows)["physical_pass"]
    # End-of-action loads remain bilateral, but native evidence loses one jaw
    # every other tick. Endpoint-only grading must not manufacture a hold.
    for row in rows[::2]:
        row["diagnostics"]["tick_evidence"][0]["jaw_loads_n"] = [0., .1]
    assert not grade_episode(episode, rows)["hold_observed"]


def test_missing_or_wrong_native_tick_evidence_rejected():
    episode, rows = native_tick_fixture()
    rows[0]["diagnostics"]["tick_evidence"] = []
    assert "incomplete_native_tick_hold_evidence" in grade_episode(episode, rows)["reasons"]
    del rows[0]["diagnostics"]["tick_evidence"]
    assert "missing_native_tick_hold_evidence" in grade_episode(episode, rows)["reasons"]


def test_native_tick_wall_overlap_fails_even_if_frame_aggregate_forged():
    episode, rows = native_tick_fixture()
    rows[0]["diagnostics"]["tick_evidence"][0]["max_static_overlap_m"] = .002
    assert "table_or_static_obstacle_overlap" in grade_episode(episode, rows)["reasons"]


def test_relative_rotation_is_motion_even_when_origin_is_stationary():
    import math
    episode, rows = native_tick_fixture()
    for index, row in enumerate(rows):
        angle = .2*index
        row["diagnostics"]["tick_evidence"][0]["relative_quaternion_wxyz"] = [math.cos(angle/2), 0., 0., math.sin(angle/2)]
    assert not grade_episode(episode, rows)["hold_observed"]


def test_published_same_build_transition_replay_when_requested():
    import os
    location = os.environ.get("LEGO_RUST_DEMO_EPISODE")
    if not location:
        pytest.skip("set LEGO_RUST_DEMO_EPISODE to a same-build episode for replay integration")
    from so101.rust_demonstrations import restore_episode, capture_state
    folder = Path(location)
    episode = json.loads((folder / "episode.json").read_text())
    world = restore_episode(folder)
    assert capture_state(world) == episode["initial_state"]
    with (folder / "frames.jsonl").open() as stream:
        for _, line in zip(range(4), stream):
            row = json.loads(line)
            assert capture_state(world) == row["pre"]
            world.control(row["action"]["joint_targets_rad"])
            world.step(row["action"]["ticks"])
            assert capture_state(world) == row["post"]


def test_preflight_rejects_unsettled_or_deep_static_reset(monkeypatch):
    from so101.rust_demonstrations import initial_preflight
    evidence = {"max_overlap_m": 0., "max_static_overlap_m": 0.}
    monkeypatch.setattr("so101.rust_demonstrations.diagnostics", lambda *a: evidence.copy())
    assert initial_preflight(None, 1, {"settled": True})["passed"]
    assert not initial_preflight(None, 1, {"settled": False})["passed"]
    evidence.update(max_overlap_m=.03, max_static_overlap_m=.03)
    result = initial_preflight(None, 1, {"settled": True})
    assert not result["passed"]
    assert "initial_table_or_static_obstacle_overlap" in result["reasons"]


def test_nonfinite_overlap_evidence_fails_closed():
    episode, rows = native_tick_fixture()
    rows[0]["diagnostics"]["substep_max_overlap_m"] = float("nan")
    assert "invalid_substep_overlap_evidence" in grade_episode(episode, rows)["reasons"]
    rows[0]["diagnostics"]["tick_evidence"][0]["max_overlap_m"] = float("nan")
    assert "nonfinite_tick_evidence" in grade_episode(episode, rows)["reasons"]


def test_audit_positive_subset_excludes_failure_and_preflight_rejection(tmp_path):
    from so101.rust_demonstrations import summarize_run, digest
    for identifier, category, failed in (("good", "episodes", False), ("bad", "episodes", True),
                                         ("rejected", "preflight-rejections", True)):
        episode, rows = native_tick_fixture()
        episode.update(episode_id=identifier, family_id=f"family-{identifier}")
        if failed:
            for row in rows:
                row["diagnostics"]["tick_evidence"][0]["jaw_loads_n"] = [0., 0.]
        if category == "preflight-rejections":
            rows = []
            episode["collection_status"] = "preflight_rejected"
            episode["settlement"]["settled"] = False
        folder = tmp_path / category / identifier
        folder.mkdir(parents=True)
        write_new(folder / "episode.json", episode)
        (folder / "frames.jsonl").write_text("".join(canonical(row)+"\n" for row in rows))
        qualification = grade_episode(episode, rows)
        qualification.update(episode_sha256=digest(folder / "episode.json"),
                             frames_sha256=digest(folder / "frames.jsonl"))
        write_new(folder / "qualification.json", qualification)
    summary = summarize_run(tmp_path, validation_fraction=0.)
    assert summary["completed_episodes"] == 3
    assert summary["physical_pass"] == 1
    assert summary["preflight_rejected_attempts"] == 1
    subset = json.loads(next(tmp_path.glob("benchmark-subset-*.json")).read_text())
    assert subset["positive_sft_candidates"] == {"train": ["good"], "validation": []}
    assert subset["failed_attempts_for_evaluation_recovery"]["train"] == ["bad"]
    assert subset["preflight_rejected_not_usable_tasks"] == ["rejected"]
    assert not subset["admitted"]
    # Audit detects corruption, rather than silently accepting changed training data.
    (tmp_path / "episodes/good/frames.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        summarize_run(tmp_path)


def test_fresh_simple_task_producer_never_steps_mujoco_when_requested(tmp_path, monkeypatch):
    import os
    template = os.environ.get("LEGO_RUST_SIMPLE_TEMPLATE")
    part = os.environ.get("LEGO_RUST_SIMPLE_PART")
    assets = os.environ.get("LEGO_RUST_SIMPLE_ASSETS")
    if not all((template, part, assets)):
        pytest.skip("set LEGO_RUST_SIMPLE_TEMPLATE/PART/ASSETS for catalog-cell FK/IK integration")
    import mujoco as mj
    import xml.etree.ElementTree as ET
    from so101.rust_demonstrations import prepare_simple_task
    def forbidden(*args, **kwargs):
        raise AssertionError("MuJoCo dynamics is retired")
    monkeypatch.setattr(mj, "mj_step", forbidden)
    first = prepare_simple_task(Path(template), Path(part), Path(assets), tmp_path / "a", 0)
    second = prepare_simple_task(Path(template), Path(part), Path(assets), tmp_path / "b", 0)
    a, b = json.loads(first.read_text()), json.loads(second.read_text())
    assert a["scene_family_id"] == b["scene_family_id"]
    assert a["rows"] == b["rows"]
    assert len(a["rows"]) == 110
    assert a["task_generation"]["minimum_planned_clearance_m"] >= .0005
    assert a["task_generation"]["geometry_height_correction_m"] > 0
    assert a["task_generation"]["planned_clearance_reports"][0]["minimum_clearance_m"] < 0
    assert len(a["rows"][0]["pre_qpos"]) == 13
    assert {row["phase"] for row in a["rows"]} >= {"approach", "descend", "close", "hold", "test_lift", "lift_hold"}
    xml = ET.parse(Path(a["entry"]["root"]) / "model.xml")
    assert len(xml.findall(".//freejoint")) == 1
    assert not any((body.get("name") or "").startswith("brick_") for body in xml.findall(".//body"))
    assert len([geom for geom in xml.findall(".//geom") if "target_0__solid_" in (geom.get("name") or "")]) == 64
    cells = [geom for geom in xml.findall(".//geom") if "target_0__solid_" in (geom.get("name") or "")]
    assert all(geom.get("group") == "2" and geom.get("contype") == "1" and geom.get("conaffinity") == "1" for geom in cells)
    assert a["task_generation"]["visual_collision_roles"]["representation"] == "shared exact catalog cells, not original CAD"
    third = prepare_simple_task(Path(template), Path(part), Path(assets), tmp_path / "c", 1)
    c = json.loads(third.read_text())
    assert a["scene_family_id"] != c["scene_family_id"]
    assert a["task_generation"]["spawn_origin_m"] != c["task_generation"]["spawn_origin_m"]


def test_quarantine_excludes_positive_without_rewriting_original(tmp_path):
    from so101.rust_demonstrations import quarantine_episode, summarize_run, digest
    episode, rows = native_tick_fixture()
    episode.update(episode_id="candidate", family_id="independent-family")
    folder = tmp_path / "episodes/candidate"
    folder.mkdir(parents=True)
    write_new(folder / "episode.json", episode)
    (folder / "frames.jsonl").write_text("".join(canonical(row)+"\n" for row in rows))
    qualification = grade_episode(episode, rows)
    qualification.update(episode_sha256=digest(folder / "episode.json"), frames_sha256=digest(folder / "frames.jsonl"))
    write_new(folder / "qualification.json", qualification)
    original = digest(folder / "qualification.json")
    assert summarize_run(tmp_path, validation_fraction=0.)["positive_sft_candidates"]["train"] == ["candidate"]
    first = quarantine_episode(tmp_path, "candidate", "targeted solver evidence requires investigation")
    assert first == quarantine_episode(tmp_path, "candidate", "targeted solver evidence requires investigation")
    summary = summarize_run(tmp_path, validation_fraction=0.)
    assert summary["positive_sft_candidates"] == {"train": [], "validation": []}
    assert summary["quarantined_episode_ids"] == ["candidate"]
    assert summary["physical_pass"] == 1  # Outcome preserved, consumption excluded.
    assert digest(folder / "qualification.json") == original
