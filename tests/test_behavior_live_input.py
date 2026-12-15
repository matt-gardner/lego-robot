"""Pure packaging/structure tests, NOT image preparation, replay or learning.

Optional real fixture checks SHA256 of existing immutable exports/source JSON and
compares packaging to those provided rows. No native replay/physical regrading,
renderer/provider, tensors, model/optimizer, MPS or GPU calls are made.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import os

import pytest

from so101.behavior_live_input import (
    ACTOR_KEYS, BehaviorInputError, RENDER_INPUT, SCHEMA,
    package_sample, validate_public_actor_payload,
)


def command():
    return dict(command_id="frozen-lm-view", scene_id="family-one", source_camera="wrist_cam",
                source_timestamp=0., phrase="view", entities=[dict(
                    entity_id="target_0", role="object", box_cxcywhr=[-.25, 1.25, .2, .1, 0.],
                    camera_depth_m=None)])


def state(index, sentinel=998877.):
    return dict(tick=index*200, time_s=index/10,
        joint_positions_rad=[index/100 + axis/1000 for axis in range(6)],
        joint_velocities_rad_s=[axis/10000 for axis in range(6)],
        body_poses_xyz_wxyz=[[sentinel+index, 0., 0., 1., 0., 0., 0.]],
        body_velocities_m_s_rad_s=[[sentinel, 0., 0., 0., 0., 0.]],
        arm_poses_xyz_wxyz=[[sentinel+axis, 0., 0., 1., 0., 0., 0.] for axis in range(6)],
        arm_velocities_m_s_rad_s=[[sentinel, 0., 0., 0., 0., 0.] for _ in range(6)])


def rows(count=60, sentinel=998877.):
    return [dict(index=i, decision_id=1, phase="view", dt_s=.0005,
                 pre=state(i, sentinel), post=state(i+1, sentinel),
                 action=dict(kind="joint_position_target", units="radian", ticks=200,
                             joint_targets_rad=[i/1000 + axis/10000 for axis in range(6)]),
                 diagnostics={"PRIVATE_qualification_sentinel": sentinel}) for i in range(count)]


def sample(source, index=4, frozen=None):
    return dict(history=[dict(state=deepcopy(source[i]["pre"]),
                             previous_command_rad=deepcopy(source[i-1]["action"]["joint_targets_rad"]),
                             source_row=i, previous_command_source_row=i-1) for i in range(index-3,index+1)],
                action_targets_rad=[deepcopy(row["action"]["joint_targets_rad"]) for row in source[index:index+50]],
                target_source_rows=list(range(index,index+50)), render_input=RENDER_INPUT,
                normalized=False, training_ready=False, command=deepcopy(frozen if frozen is not None else command()),
                family_id="family-one", split="train")


def package(value=None, source=None, frozen=None):
    source = rows() if source is None else source
    frozen = command() if frozen is None else frozen
    return package_sample(sample(source, frozen=frozen) if value is None else value, source,
                          frozen_command=frozen, family_id="family-one", split="train")


def test_exact_history_real_previous_commands_full50_and_disjoint_namespaces():
    source = rows()
    value = sample(source)
    result = package(value, source)
    assert set(result) == {"private_render_requests", "public_actor_payload", "supervision", "reference_metadata"}
    public = result["public_actor_payload"]
    assert set(public) == ACTOR_KEYS
    assert public["joint_positions_rad"] == [source[i]["pre"]["joint_positions_rad"] for i in range(1,5)]
    assert public["joint_velocities_rad_s"] == [source[i]["pre"]["joint_velocities_rad_s"] for i in range(1,5)]
    assert public["previous_commands_rad"] == [source[i]["action"]["joint_targets_rad"] for i in range(4)]
    assert public["previous_commands_rad"][0] != public["joint_positions_rad"][0]
    assert result["supervision"] == {"action_targets_rad": [source[i]["action"]["joint_targets_rad"] for i in range(4,54)]}
    assert public["RGB"] is None
    assert result["private_render_requests"] == [dict(source_row=i, state=source[i]["pre"]) for i in range(1,5)]
    meta = result["reference_metadata"]
    assert meta["schema"] == SCHEMA and meta["provided_row_links_checked"] is True
    assert [r["source_row"] for r in meta["history_lineage"]] == [1,2,3,4]
    assert [r["previous_command_source_row"] for r in meta["history_lineage"]] == [0,1,2,3]
    assert meta["target_source_rows"] == list(range(4,54))
    for key in ("normalized", "admitted", "training_ready", "RGB_join_performed", "rendered",
                "model_boundary_probed", "source_files_authenticated", "native_replay_verified",
                "calibration_verified", "semantic_nonexposure_attested"):
        assert meta[key] is False
    assert "PROVIDED" in meta["validation_scope"]


@pytest.mark.parametrize("depth_mode", ["none", "missing", "present"])
def test_frozen_command_depth_and_offscreen_centers_preserved_without_reprojection(depth_mode):
    frozen = command()
    entity = frozen["entities"][0]
    if depth_mode == "missing":
        del entity["camera_depth_m"]
    elif depth_mode == "present":
        entity["camera_depth_m"] = .23456789012345678
    result = package(frozen=frozen)
    assert result["public_actor_payload"]["command"] == frozen
    assert result["public_actor_payload"]["command"]["entities"][0]["box_cxcywhr"][:2] == [-.25,1.25]
    assert set(result["public_actor_payload"]["command"]["entities"][0]) == set(entity)
    if depth_mode == "none":
        assert result["public_actor_payload"]["command"]["entities"][0]["camera_depth_m"] is None


def test_frozen_command_unchanged_across_distinct_history_windows():
    source, frozen = rows(), command()
    early = package(sample(source, index=4, frozen=frozen), source, frozen)
    late = package(sample(source, index=10, frozen=frozen), source, frozen)
    assert early["public_actor_payload"]["command"] == late["public_actor_payload"]["command"] == frozen
    assert early["public_actor_payload"]["joint_positions_rad"] != late["public_actor_payload"]["joint_positions_rad"]
    assert late["reference_metadata"]["target_source_rows"] == list(range(10,60))
    assert late["public_actor_payload"]["previous_commands_rad"] == [source[i]["action"]["joint_targets_rad"] for i in range(6,10)]


def test_deep_input_immutability_and_no_alias_between_outputs_and_inputs():
    source, frozen = rows(), command()
    value = sample(source, frozen=frozen)
    before = deepcopy((value,source,frozen))
    result = package(value, source, frozen)
    assert (value,source,frozen) == before
    result["private_render_requests"][0]["state"]["joint_positions_rad"][0] = 111111.
    result["public_actor_payload"]["previous_commands_rad"][0][0] = 222222.
    result["public_actor_payload"]["command"]["entities"][0]["box_cxcywhr"][0] = 333333.
    result["supervision"]["action_targets_rad"][0][0] = 444444.
    result["reference_metadata"]["target_source_rows"][0] = 555555
    assert (value,source,frozen) == before
    assert result["public_actor_payload"]["joint_positions_rad"][0][0] == before[1][1]["pre"]["joint_positions_rad"][0]
    assert result["supervision"]["action_targets_rad"][0][0] != result["public_actor_payload"]["previous_commands_rad"][0][0]
    # Mutating inputs after packaging does not rewrite a fresh package either.
    second = package(value,source,frozen)
    source[1]["pre"]["body_poses_xyz_wxyz"][0][0] = -999.
    frozen["entities"][0]["camera_depth_m"] = .3
    value["action_targets_rad"][0][0] = -999.
    assert second["private_render_requests"][0]["state"]["body_poses_xyz_wxyz"][0][0] == 998878.
    assert second["public_actor_payload"]["command"]["entities"][0]["camera_depth_m"] is None
    assert second["supervision"]["action_targets_rad"][0][0] == .004


def test_conspicuous_private_body_arm_velocity_sentinels_only_in_render_channel():
    first, second = package(source=rows(sentinel=998877.)), package(source=rows(sentinel=887766.))
    assert first["public_actor_payload"] == second["public_actor_payload"]
    assert first["supervision"] == second["supervision"]
    assert first["private_render_requests"] != second["private_render_requests"]
    for key in ("public_actor_payload", "supervision", "reference_metadata"):
        assert "998877" not in json.dumps(first[key])
        assert "PRIVATE_qualification_sentinel" not in json.dumps(first[key])
    assert first["private_render_requests"][0]["state"]["body_velocities_m_s_rad_s"][0][0] == 998877.
    assert first["private_render_requests"][0]["state"]["arm_poses_xyz_wxyz"][0][0] == 998877.
    # Structural separation is not an assertion of honest semantic source data.
    assert first["reference_metadata"]["semantic_nonexposure_attested"] is False


@pytest.mark.parametrize("key", ["state", "qpos", "history_state", "history_action", "body_poses_xyz_wxyz",
    "arm_poses_xyz_wxyz", "target_body_origin_world_m", "target_com_world_m", "camera_xyz_m",
    "entity_box", "entity_visibility", "entity_depth_m", "entity_depth_valid", "entity_camera_position",
    "command_boxes", "dynamic_bbox", "qualification", "action_targets_rad", "future_box", "image", "path",
    "admitted", "provenance_verified"])
def test_strict_actor_namespace_rejects_all_legacy_private_and_target_leakage(key):
    public = package()["public_actor_payload"]
    public[key] = [999999.]
    with pytest.raises(BehaviorInputError, match="namespace"):
        validate_public_actor_payload(public)


@pytest.mark.parametrize("key", ["target_body_origin_world_m", "target_com_world_m", "camera_xyz_m", "entity_box", "provenance_verified"])
def test_unknown_nested_command_entity_fields_never_silently_filtered(key):
    frozen = command()
    frozen["entities"][0][key] = [999999.]
    with pytest.raises(BehaviorInputError, match="namespace"):
        package(frozen=frozen)


@pytest.mark.parametrize("rgb", ["wrist/000000.png", {"path":"cached.png"}, b"PNG", [[[1,2,3]]]])
def test_no_rgb_join_or_stored_png_fallback_at_packaging_layer(rgb):
    public = package()["public_actor_payload"]
    public["RGB"] = rgb
    with pytest.raises(BehaviorInputError, match="future live join"):
        validate_public_actor_payload(public)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, "0.1", None])
def test_nonfinite_or_coerced_public_history_and_targets_rejected(bad):
    public = package()["public_actor_payload"]
    public["joint_positions_rad"][0][0] = bad
    with pytest.raises(BehaviorInputError):
        validate_public_actor_payload(public)
    value = sample(rows())
    value["action_targets_rad"][0][0] = bad
    with pytest.raises(BehaviorInputError):
        package(value)


@pytest.mark.parametrize("field", ["normalized", "training_ready", "admitted", "provenance_verified", "native_replay_verified"])
def test_input_readiness_normalization_and_provenance_misclaims_rejected(field):
    value = sample(rows())
    value[field] = True
    with pytest.raises(BehaviorInputError):
        package(value)


def test_claim_flags_cannot_be_passed_to_packager_as_authority():
    with pytest.raises(TypeError):
        package_sample(sample(rows()), rows(), frozen_command=command(), family_id="family-one",
                       split="train", source_files_authenticated=True)


@pytest.mark.parametrize("field", ["state", "action", "command_boxes", "images"])
def test_legacy_frame_dicts_not_flattened_into_public_sample(field):
    value = sample(rows())
    value[field] = [123.]
    with pytest.raises(BehaviorInputError, match="namespace"):
        package(value)


def test_legacy_source_row_or_unknown_private_state_rejected_not_filtered():
    source = rows()
    source[0]["command_boxes"] = [[.1]*5]
    with pytest.raises(BehaviorInputError, match="namespace"):
        package(source=source)
    source = rows()
    source[0]["pre"]["target_com_world_m"] = [1.,2.,3.]
    with pytest.raises(BehaviorInputError, match="namespace"):
        package(source=source)


@pytest.mark.parametrize("change", ["short_history", "long_history", "missing_prev", "measured_bootstrap",
    "previous_row", "history_row", "bool_row", "target_row_repeat", "target_row_gap", "early_start",
    "tail_padding", "short_target", "short_vector", "target_substitution", "state_substitution", "discontinuity"])
def test_no_history_bootstrap_tail_padding_clipping_or_false_lineage(change):
    source = rows()
    value = sample(source)
    if change == "short_history": value["history"].pop()
    elif change == "long_history": value["history"].append(deepcopy(value["history"][-1]))
    elif change == "missing_prev": del value["history"][0]["previous_command_rad"]
    elif change == "measured_bootstrap": value["history"][0]["previous_command_rad"] = value["history"][0]["state"]["joint_positions_rad"][:]
    elif change == "previous_row": value["history"][0]["previous_command_source_row"] = 1
    elif change == "history_row": value["history"][0]["source_row"] = 0
    elif change == "bool_row": value["history"][0]["source_row"] = True
    elif change == "target_row_repeat": value["target_source_rows"][-1] -= 1
    elif change == "target_row_gap": value["target_source_rows"][1] += 1
    elif change == "early_start": value["target_source_rows"] = list(range(3,53))
    elif change == "tail_padding": source = source[:53]
    elif change == "short_target": value["action_targets_rad"].pop()
    elif change == "short_vector": value["action_targets_rad"][0].pop()
    elif change == "target_substitution": value["action_targets_rad"][-1] = value["action_targets_rad"][-2][:]
    elif change == "state_substitution": value["history"][0]["state"]["joint_positions_rad"][0] += .1
    elif change == "discontinuity": source[0]["post"]["joint_positions_rad"][0] += .1
    with pytest.raises(BehaviorInputError):
        package(value,source)


def test_full50_identical_legitimate_commands_are_not_rejected_as_padding():
    source = rows()
    for row in source:
        row["action"]["joint_targets_rad"] = [.123]*6
    result = package(source=source)
    assert result["supervision"]["action_targets_rad"] == [[.123]*6 for _ in range(50)]
    assert result["reference_metadata"]["target_source_rows"] == list(range(4,54))


@pytest.mark.parametrize("change", ["family", "split", "scene", "camera", "frozen_command", "missing_command",
                                    "history_unknown", "private_pose_shape", "action_units", "ticks", "time"])
def test_reference_command_schema_and_transition_negatives(change):
    source, frozen = rows(), command()
    value = sample(source, frozen=frozen)
    if change == "family": value["family_id"] = "other"
    elif change == "split": value["split"] = "validation"
    elif change == "scene":
        frozen["scene_id"] = "other"
        value["command"] = deepcopy(frozen)
    elif change == "camera":
        frozen["source_camera"] = "overview"
        value["command"] = deepcopy(frozen)
    elif change == "frozen_command": value["command"]["entities"][0]["box_cxcywhr"][0] += .01
    elif change == "missing_command": del value["command"]
    elif change == "history_unknown": value["history"][0]["bbox"] = [1,2,3,4]
    elif change == "private_pose_shape": source[0]["pre"]["body_poses_xyz_wxyz"][0].pop()
    elif change == "action_units": source[0]["action"]["units"] = "degree"
    elif change == "ticks": source[0]["action"]["ticks"] += 1
    elif change == "time": source[0]["post"]["time_s"] = source[0]["pre"]["time_s"]
    with pytest.raises(BehaviorInputError):
        package(value,source,frozen)


def test_no_file_or_renderer_provider_execution(monkeypatch):
    # Warm the existing BaseCommand schema import (its package imports cv2/NumPy).
    first = package()
    def forbidden(*args, **kwargs):
        raise AssertionError("No file/provider execution belongs in pure packaging")
    monkeypatch.setattr("builtins.open", forbidden)
    assert package() == first


@pytest.mark.parametrize("world,folder,phrase,contract_sha,row_count,sample_count", [
    ("seed-102", "command-002", "grasp",
     "973b9c2b43c7e20db7bb9d3370a3486518d0084b4b086c99944721048ec5f88a", 114, 61),
    ("seed-102", "command-003", "place",
     "2ba11bef735a44115ba91bb871b222b7badb2006e7855a435f736cfac8ceaa32", 55, 2),
    ("seed-102-segment003", "command-001", "push",
     "b915946c12685bdaf0dcff69eb18074d7ef087677f89b9a3ed36794a9219114a", 56, 3),
])
def test_actual_manipulation_exports_exact_structure_and_no_private_actor_fields(
        world, folder, phrase, contract_sha, row_count, sample_count):
    default = "/Library/MgardnerWeb/private/data/lego-robot-data"
    root = Path(os.environ.get("BEHAVIOR_LIVE_FIXTURE_DATA", default)) / "outputs/rust-lm-behavior-v2" / world
    contract_path = root / folder / "consumer-contract-v1/contract.json"
    if not contract_path.is_file():
        pytest.skip("Optional immutable manipulation export unavailable; no native replay implied")
    observed = {}

    def pinned(path, sha):
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, str(path)
        observed[path] = sha
        return raw

    contract = json.loads(pinned(contract_path, contract_sha))
    qualification = json.loads(pinned(root / folder / "qualification.json", contract["qualification"]["sha256"]))
    record = json.loads(pinned(root / folder / "command.json", contract["command"]["sha256"]))
    scene = json.loads(pinned(root / "scene.json", contract["source_scene"]["sha256"]))
    assert record["command"]["phrase"] == phrase
    assert qualification["status"] == "success"
    assert contract["training_ready_starts"] == 0 and contract["admitted"] is False
    assert contract["samples"]["path"] == "state-target-contract.jsonl"
    samples = [json.loads(line) for line in pinned(
        contract_path.parent / "state-target-contract.jsonl", contract["samples"]["sha256"]).splitlines()]
    source = []
    for info in qualification["source_frames"]:
        path = (root / info["path"]).resolve()
        assert path.is_relative_to(root.resolve()) and path.name == "frames.jsonl"
        source.extend(json.loads(line) for line in pinned(path, info["sha256"]).splitlines())
    assert len(source) == row_count
    assert len(samples) == contract["structural_full50_starts"] == sample_count
    before_source = deepcopy(source)
    before_record = deepcopy(record)
    for value in samples:
        before_sample = deepcopy(value)
        result = package_sample(value, source, frozen_command=record["command"],
                                family_id=scene["family_id"], split=scene["frozen_family_split"])
        public = result["public_actor_payload"]
        assert set(public) == ACTOR_KEYS and public["RGB"] is None
        assert public["command"] == record["command"]
        assert public["joint_positions_rad"] == [h["state"]["joint_positions_rad"] for h in value["history"]]
        assert public["joint_velocities_rad_s"] == [h["state"]["joint_velocities_rad_s"] for h in value["history"]]
        assert public["previous_commands_rad"] == [h["previous_command_rad"] for h in value["history"]]
        assert result["supervision"]["action_targets_rad"] == value["action_targets_rad"]
        assert result["private_render_requests"] == [
            {"source_row": h["source_row"], "state": h["state"]} for h in value["history"]]
        for flag in ("source_files_authenticated", "native_replay_verified", "training_ready", "admitted"):
            assert result["reference_metadata"][flag] is False
        for key in ("body_poses_xyz_wxyz", "camera_xyz_m", "action_targets_rad", "unrecognized_namespace"):
            malformed = deepcopy(public)
            malformed[key] = [123.]
            with pytest.raises(BehaviorInputError, match="namespace"):
                validate_public_actor_payload(malformed)
        assert value == before_sample
    assert source == before_source and record == before_record
    for path, sha in observed.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha


def test_actual_immutable_view_export_structure_and_pinned_provided_row_equality_only():
    # Optional data, not checked into git and never auto-downloaded. Linux callers
    # can point this at their own read-only DATA. Absence is an explicit skip.
    default = "/Library/MgardnerWeb/private/data/lego-robot-data"
    root = Path(os.environ.get("BEHAVIOR_LIVE_FIXTURE_DATA", default)) / "outputs/rust-lm-behavior-v2/seed-101"
    contract_path = root/"command-001/consumer-contract-v1/contract.json"
    if not contract_path.is_file():
        pytest.skip("Optional immutable VIEW export unavailable; no native replay implied")
    def pinned(path, sha):
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, str(path)
        return raw
    contract = json.loads(pinned(contract_path, "b2ecb83ca061f7b4a993ae4e787783ad898f872d57f98ebb629d2283931b56ac"))
    qualification = json.loads(pinned(root/"command-001/qualification.json", "fe936845e38561ba6e980596f61a39897feb7c6a8e46c05f0be5e6d797b58685"))
    record = json.loads(pinned(root/"command-001/command.json", "1f4815eb068bb37308329d47108713da66dffa29210e4030c7b78a1b44b32e54"))
    scene = json.loads(pinned(root/"scene.json", "1d72c4d1558b25b4cdfb46d60f6dcdb5ea994e4921c30c0d272b65b7ef95142b"))
    assert contract["schema"] == "rust-lm-live-consumer-contract-v1"
    assert contract["admitted"] is False and contract["training_ready_starts"] == 0
    assert contract["review_pngs_used"] is False
    assert contract["samples"]["path"] == "state-target-contract.jsonl"
    assert contract["samples"]["sha256"] == "f1d488f4240fc4af80975654be8d76279be02822b793f49ed9728b94dff96d17"
    samples = [json.loads(line) for line in pinned(contract_path.parent/"state-target-contract.jsonl", contract["samples"]["sha256"]).splitlines()]
    source = []
    for info in qualification["source_frames"]:
        path = (root/info["path"]).resolve()
        assert path.is_relative_to(root.resolve()) and path.name == "frames.jsonl"
        source.extend(json.loads(line) for line in pinned(path, info["sha256"]).splitlines())
    assert len(source) == 60
    assert len(samples) == contract["structural_full50_starts"] == 7
    assert qualification["consumer"]["starts"] == list(range(4,11))
    for value in samples:
        before = deepcopy(value)
        result = package_sample(value, source, frozen_command=record["command"],
                                family_id=scene["family_id"], split=scene["frozen_family_split"])
        assert value == before
        assert result["public_actor_payload"]["command"] == record["command"]
        assert result["public_actor_payload"]["command"]["entities"][0]["camera_depth_m"] is None
        assert result["supervision"]["action_targets_rad"] == value["action_targets_rad"]
        assert result["reference_metadata"]["source_files_authenticated"] is False
        assert result["reference_metadata"]["native_replay_verified"] is False
        assert result["reference_metadata"]["training_ready"] is False
    print("Immutable VIEW fixture: 7 exported samples, 60 provided transitions; SHA256-pinned JSON/row equality only; no native replay, sensor qualification or admission")
