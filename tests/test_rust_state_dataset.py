"""CPU-only consumer boundary tests; producer owns physical-grader unit tests."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from so101.rust_state_dataset import (
    RustStateCorpus, LIMITED_SCOPE, MANIFEST_SCOPE, digest, visual_contract,
)


def write(path, value):
    path.write_text(json.dumps(value))


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    root = tmp_path/"dataset"; root.mkdir()
    grader = tmp_path/"grader.py"; grader.write_text("# immutable test grader identity\n")
    basegrade = {"benchmark_only": True, "physical_pass": True, "hold_observed": True, "pinch_contact": True,
                 "unsupported_lift_verified": False, "full_task_success": False,
                 "reasons": [], "metrics": {"recorded_transitions": 1, "longest_hold_s": 1.0}}
    def validate(row, mapping, previous):
        if row["action"]["units"] != "radian":
            raise ValueError("rad units required")
        if previous is not None and row["pre"] != previous:
            raise ValueError("continuity")
    producer = SimpleNamespace(__file__=str(grader), validate_transition=validate,
                               grade_episode=lambda episode, rows: copy.deepcopy(basegrade))
    monkeypatch.setitem(sys.modules, "so101.rust_demonstrations", producer)
    mapping = {"body_names": ["brick"], "body_ids": [1], "static_body_id": 0,
               "qpos_offsets": [6], "joint_names": [f"j{i}" for i in range(6)],
               "link_names": [f"link{i}" for i in range(6)]}
    manifest = {"schema": "rust-demonstrations-v1", "benchmark_only": True, "admitted": False,
                "audit_grader_sha256": digest(grader), "success_scope": MANIFEST_SCOPE,
                "positive_sft_candidates": {"train": ["train"], "validation": ["val"]},
                "failed_attempts_for_evaluation_recovery": {"train": [], "validation": []},
                "preflight_rejected_not_usable_tasks": [],
                "source_family_split": {"episodes": {"train": ["train"], "validation": ["val"]},
                                        "families": {"train": ["family-a"], "validation": ["family-b"]}},
                "paths": {}, "artifacts": {}}
    def state(tick):
        return {"tick": tick, "time_s": tick*.001,
                "body_poses_xyz_wxyz": [[.1, .2, .03, 1, 0, 0, 0]],
                "body_velocities_m_s_rad_s": [[0]*6], "joint_positions_rad": [float(tick)]*6,
                "joint_velocities_rad_s": [0]*6, "arm_poses_xyz_wxyz": [[0, 0, 0, 1, 0, 0, 0]]*6,
                "arm_velocities_m_s_rad_s": [[0]*6]*6}
    episodes, rows, qualifications = {}, {}, {}
    for eid, family in (("train", "family-a"), ("val", "family-b")):
        folder = root/"episodes"/eid; folder.mkdir(parents=True)
        snapshot = folder/"initial.snapshot"; snapshot.write_bytes(bytes.fromhex("4c45474f504859530003")+b"fixture")
        episodes[eid] = {"schema": "rust-demonstrations-v1", "episode_id": eid, "family_id": family,
             "benchmark_only": True, "mapping": copy.deepcopy(mapping),
             "task": {"kind": "grasp_window", "target_body_id": 1, "target_body_name": "brick"},
             "physics": {"package_version": "0.3.0", "native_sha256": "linux-build", "machine": "aarch64",
                         "snapshot_abi_hex": "4c45474f504859530003", "dt_s": .001},
             "scene": {"xml_sha256": "scene-sha-"+family, "assets": [{"path": "/foreign/robot.stl", "sha256": "mesh-sha"}]},
             "camera": {"kind": "pinhole", "width": 640, "height": 480,
                        "position_m": [0., 0., 0.], "right": [1., 0., 0.], "up": [0., 1., 0.],
                        "forward": [0., 0., 1.], "fovy_deg": 45.,
                        "intrinsic_matrix": [[579.4112549695428, 0, 320.], [0, 579.4112549695428, 240.], [0, 0, 1.]],
                        "pixel_convention": "u right, v down; optical forward is +depth"}, "visual_mapping": {"geoms": ["brick"]},
             "initial_snapshot": {"path": "initial.snapshot", "sha256": digest(snapshot)},
             "initial_state": state(0), "grading_evidence": "native-tick-v1",
             "frames_path": "frames.jsonl", "qualification_path": "qualification.json"}
        rows[eid] = [{"index": 0, "pre": state(0), "post": state(1), "dt_s": .001,
                      "action": {"kind": "joint_position_target", "units": "radian", "ticks": 1,
                                 "joint_targets_rad": [.2]*6}}]
        qualifications[eid] = {**copy.deepcopy(basegrade), "hold_evidence": "native-tick-v1"}
    path = root/"subset.json"
    def publish():
        for eid in episodes:
            folder = root/"episodes"/eid
            write(folder/"episode.json", episodes[eid])
            (folder/"frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows[eid])+"\n")
            qualifications[eid].update(episode_sha256=digest(folder/"episode.json"), frames_sha256=digest(folder/"frames.jsonl"))
            write(folder/"qualification.json", qualifications[eid])
            manifest["paths"][eid] = f"episodes/{eid}/episode.json"
            manifest["artifacts"][eid] = {name: {"path": f"episodes/{eid}/{name}", "sha256": digest(folder/name)}
                for name in ("episode.json", "frames.jsonl", "qualification.json", "initial.snapshot")}
        write(path, manifest)
        return digest(path)
    publish()
    return SimpleNamespace(root=root, path=path, manifest=manifest, episodes=episodes, rows=rows,
                           qualifications=qualifications, producer=producer, publish=publish)


def load(dataset):
    return RustStateCorpus(dataset.path, digest(dataset.path), scope=LIMITED_SCOPE)


def test_state_first_conversion_requires_exact_visual_identity_and_preserves_rad(dataset):
    corpus = load(dataset)
    corpus.require_train_validation()
    contract = visual_contract(dataset.episodes["train"])
    row = corpus.kinematic_rows("train", expected_visual_contract=contract)[0]
    np.testing.assert_array_equal(row["qpos"][:6], [0]*6)
    np.testing.assert_array_equal(row["qpos"][6:], [.1, .2, .03, 1, 0, 0, 0])
    assert row["joint_targets_rad"] == [.2]*6 and row["benchmark_only"]
    assert "NOT newly stepped" in row["provenance"]
    for key in ("camera", "mapping", "visual_mapping", "scene_xml_sha256", "assets"):
        changed = copy.deepcopy(contract); changed[key] = "different"
        with pytest.raises(ValueError, match="identity mismatch"):
            corpus.kinematic_rows("train", expected_visual_contract=changed)


def test_empty_positive_holdout_blocks_even_with_nonempty_frozen_family_holdout(dataset):
    dataset.manifest["positive_sft_candidates"]["validation"] = []
    dataset.manifest["failed_attempts_for_evaluation_recovery"]["validation"] = ["val"]
    dataset.publish()
    corpus = load(dataset)
    with pytest.raises(ValueError, match="positive TRAIN.*VALIDATION"):
        corpus.require_train_validation()
    with pytest.raises(ValueError, match="not an audited positive"):
        corpus.kinematic_rows("val", expected_visual_contract={})


@pytest.mark.parametrize("key", ["preflight_rejected_not_usable_tasks", "quarantined_episode_ids", "exclusions"])
def test_positive_excluded_sources_fail_closed(dataset, key):
    dataset.manifest[key] = {"train": "quarantine"} if key == "exclusions" else ["train"]
    dataset.publish()
    with pytest.raises(ValueError, match="failed/preflight/quarantined/excluded"):
        load(dataset)


def test_failed_attempt_cannot_be_renamed_positive(dataset):
    dataset.manifest["failed_attempts_for_evaluation_recovery"]["train"] = ["train"]
    dataset.publish()
    with pytest.raises(ValueError, match="failed/preflight"):
        load(dataset)


def test_hash_pins_and_grader_identity_are_not_optional(dataset):
    with pytest.raises(ValueError, match="manifest SHA256"):
        RustStateCorpus(dataset.path, "wrong", scope=LIMITED_SCOPE)
    path = dataset.root/"episodes/train/frames.jsonl"
    path.write_text(path.read_text()+"\n")
    with pytest.raises(ValueError, match="Artifact SHA256"):
        load(dataset)
    dataset.publish()
    Path(dataset.producer.__file__).write_text("# changed independently pinned grader\n")
    with pytest.raises(ValueError, match="grader source SHA256"):
        load(dataset)


@pytest.mark.parametrize("scope", ["unsupported_lift", "full_grasp"])
def test_limited_hold_cannot_be_promoted_to_full_grasp(dataset, scope):
    with pytest.raises(ValueError, match="NOT unsupported lift/full grasp"):
        RustStateCorpus(dataset.path, digest(dataset.path), scope=scope)


def test_original_and_regrade_must_both_pass_without_disagreement(dataset):
    dataset.qualifications["train"]["physical_pass"] = False
    dataset.publish()
    with pytest.raises(ValueError, match="Original qualification AND independent regrade"):
        load(dataset)
    dataset.qualifications["train"]["physical_pass"] = True
    dataset.qualifications["train"]["metrics"]["longest_hold_s"] = 1.5
    dataset.publish()
    with pytest.raises(ValueError, match="qualification disagreement"):
        load(dataset)


def test_family_leak_and_transition_provenance_rejected(dataset):
    dataset.manifest["source_family_split"]["families"]["validation"] = ["family-a"]
    dataset.publish()
    with pytest.raises(ValueError, match="family holdout leakage"):
        load(dataset)
    dataset.manifest["source_family_split"]["families"]["validation"] = ["family-b"]
    dataset.rows["train"][0]["action"]["units"] = "degree"
    dataset.publish()
    with pytest.raises(ValueError, match="rad units"):
        load(dataset)


def test_cross_build_native_reset_refused_before_deserializing_snapshot(dataset, monkeypatch):
    corpus = load(dataset)
    monkeypatch.setitem(sys.modules, "legophys", SimpleNamespace(__version__="0.2.0"))
    monkeypatch.setitem(sys.modules, "legophys._native", SimpleNamespace(__file__=dataset.producer.__file__))
    with pytest.raises(ValueError, match="exact package/build/machine"):
        corpus.restore_native("train")


def test_manifest_paths_cannot_escape_pinned_root(dataset):
    dataset.manifest["artifacts"]["train"]["frames.jsonl"]["path"] = "../frames.jsonl"
    write(dataset.path, dataset.manifest)
    with pytest.raises(ValueError, match="without traversal"):
        load(dataset)


def test_nonexistent_positive_and_renamed_scene_family_leak_fail(dataset):
    dataset.manifest["positive_sft_candidates"]["validation"] = ["nonexistent"]
    dataset.publish()
    with pytest.raises(ValueError, match="missing from frozen split"):
        load(dataset)
    dataset.manifest["positive_sft_candidates"]["validation"] = ["val"]
    dataset.episodes["val"]["scene"]["xml_sha256"] = dataset.episodes["train"]["scene"]["xml_sha256"]
    dataset.publish()
    with pytest.raises(ValueError, match="Identical scene content"):
        load(dataset)


def test_jsonl_nonfinite_values_and_camera_one_ulp_equivalence(dataset):
    corpus = load(dataset)
    contract = visual_contract(copy.deepcopy(dataset.episodes["train"]))
    contract["camera"]["intrinsic_matrix"][0][0] = 579.4112549695427
    result = corpus.kinematic_rows("train", expected_visual_contract=contract)[0]
    evidence = result["camera_calibration_equivalence"]
    assert 0 < evidence["max_abs_delta"] <= 1e-12
    assert evidence["changed_fields"][0]["field"] == "camera.intrinsic_matrix[0][0]"
    assert evidence["recorded_camera_canonical_sha256"] != evidence["actual_camera_canonical_sha256"]
    dataset.rows["train"][0]["diagnostics"] = {"unused_nonfinite": float("nan")}
    dataset.publish()
    with pytest.raises(ValueError, match="Nonfinite JSON"):
        load(dataset)


@pytest.mark.parametrize("field,value", [("width", True), ("height", 480.), ("fovy_deg", "45"),
    ("position_m", [0., 0., 1e-9]), ("right", [1., 0., float("nan")]),
    ("intrinsic_matrix", [[579.41125497, 0, 320.], [0, 579.4112549695428, 240.], [0, 0, 1.]])])
def test_camera_equivalence_rejects_type_coercion_nonfinite_and_real_changes(dataset, field, value):
    corpus = load(dataset)
    contract = visual_contract(copy.deepcopy(dataset.episodes["train"]))
    contract["camera"][field] = value
    with pytest.raises(ValueError, match="identity mismatch"):
        corpus.kinematic_rows("train", expected_visual_contract=contract)
