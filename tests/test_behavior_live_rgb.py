"""CPU-only synthetic callback arrays / existing JSON fixtures, never live renders.

These tests establish structural rendezvous/binding/copy properties, NOT actual
fresh rendering, native replay, sensor/calibration/nonexposure or actor acceptance.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from so101.behavior_live_input import BehaviorInputError, RENDER_INPUT, package_sample, validate_public_actor_payload
from so101.behavior_live_rgb import (
    IDENTITY_KEYS, JOIN_SCHEMA, OBSERVATION_SCHEMA, PROFILE_SOURCE_SHA256,
    join_live_rgb, known_render_profile, validate_joined_public_observation,
)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def state(index):
    return dict(tick=index*200, time_s=index/10,
        joint_positions_rad=[index/100 + axis/1000 for axis in range(6)],
        joint_velocities_rad_s=[axis/10000 for axis in range(6)],
        body_poses_xyz_wxyz=[[998877.+index,0.,0.,1.,0.,0.,0.]],
        body_velocities_m_s_rad_s=[[887766.,0.,0.,0.,0.,0.]],
        arm_poses_xyz_wxyz=[[776655.+axis,0.,0.,1.,0.,0.,0.] for axis in range(6)],
        arm_velocities_m_s_rad_s=[[665544.,0.,0.,0.,0.,0.] for _ in range(6)])


def make_package():
    rows = [dict(index=i, decision_id=1, phase="view", dt_s=.0005,
        pre=state(i), post=state(i+1), diagnostics={"PRIVATE_qualification_sentinel":554433.},
        action=dict(kind="joint_position_target", units="radian", ticks=200,
                    joint_targets_rad=[i/1000+axis/10000 for axis in range(6)])) for i in range(60)]
    command = dict(command_id="frozen", scene_id="family-one", source_camera="wrist_cam", source_timestamp=0.,
        phrase="view", entities=[dict(entity_id="target_0",role="object",box_cxcywhr=[-.25,1.25,.2,.1,0.],camera_depth_m=None)])
    sample = dict(history=[dict(state=deepcopy(rows[i]["pre"]), source_row=i, previous_command_source_row=i-1,
                    previous_command_rad=deepcopy(rows[i-1]["action"]["joint_targets_rad"])) for i in range(1,5)],
        action_targets_rad=[deepcopy(row["action"]["joint_targets_rad"]) for row in rows[4:54]],
        target_source_rows=list(range(4,54)), render_input=RENDER_INPUT, normalized=False, training_ready=False,
        command=deepcopy(command),family_id="family-one",split="train")
    return package_sample(sample, rows, frozen_command=command, family_id="family-one", split="train")


class SyntheticCallback:
    def __init__(self):
        self.requests = []
        self.returned = []

    def __call__(self, request):
        self.requests.append(deepcopy(request))
        rgb = np.full((240,320,3), request["identity"]["source_row"] % 256, dtype=np.uint8)
        response = dict(rgb=rgb, identity=deepcopy(request["identity"]))
        self.returned.append(response)
        return response


def join(package=None, callback=None, profile=None):
    return join_live_rgb(make_package() if package is None else package,
                         SyntheticCallback() if callback is None else callback,
                         render_profile=known_render_profile() if profile is None else profile)


def test_exact_four_ordered_callback_requests_and_separate_versioned_public_output():
    package, callback = make_package(), SyntheticCallback()
    before = deepcopy(package)
    result = join(package,callback)
    assert package == before
    assert set(result) == {"joined_public_observation","binding_receipts","reference_metadata"}
    public = result["joined_public_observation"]
    assert public["schema"] == OBSERVATION_SCHEMA
    for key in ("joint_positions_rad","joint_velocities_rad_s","previous_commands_rad","command"):
        assert public[key] == package["public_actor_payload"][key]
    assert public["command"]["entities"][0]["camera_depth_m"] is None
    assert public["command"]["entities"][0]["box_cxcywhr"][:2] == [-.25,1.25]
    assert len(callback.requests) == len(public["RGB"]) == len(result["binding_receipts"]) == 4
    for slot,(request,receipt,pixels) in enumerate(zip(callback.requests,result["binding_receipts"],public["RGB"],strict=True)):
        assert set(request) == {"state","identity"}
        assert set(request["identity"]) == IDENTITY_KEYS
        private = package["private_render_requests"][slot]
        assert request["state"] == private["state"]
        assert request["identity"]["slot"] == slot
        assert request["identity"]["source_row"] == private["source_row"] == slot+1
        assert request["identity"]["state_canonical_sha256"] == canonical_sha(private["state"])
        assert request["identity"]["profile_sha256"] == canonical_sha(known_render_profile())
        assert receipt["identity"] == request["identity"]
        assert receipt["rgb_sha256"] == hashlib.sha256(pixels.tobytes()).hexdigest()
        assert pixels.shape == (240,320,3) and pixels.dtype == np.uint8
        assert bool((pixels == slot+1).all())
        assert pixels.flags.owndata and pixels.flags.c_contiguous and pixels.base is None
        assert not np.shares_memory(pixels,callback.returned[slot]["rgb"])
        assert "supervision" not in request and "qualification" not in request
        assert "source_sample_canonical_sha256" not in request
    assert "998877" not in json.dumps(result["reference_metadata"])
    assert "body_poses_xyz_wxyz" not in public and "action_targets_rad" not in public
    validate_joined_public_observation(public)
    # The existing packager validator has NOT been weakened to accept joined RGB.
    legacy = {key:value for key,value in public.items() if key != "schema"}
    with pytest.raises(BehaviorInputError,match="RGB must remain None"):
        validate_public_actor_payload(legacy)
    assert result["reference_metadata"]["schema"] == JOIN_SCHEMA
    for key in ("normalized","training_ready","admitted","actual_rendering_verified","actual_freshness_verified",
                "source_files_authenticated","native_replay_verified","calibration_verified",
                "semantic_nonexposure_attested","model_boundary_probed","scientific_acceptance"):
        assert result["reference_metadata"][key] is False
    assert result["reference_metadata"]["RGB_join_performed"] is True
    assert "PROVIDED" in result["reference_metadata"]["validation_scope"]


def test_every_join_invokes_all_four_again_even_for_identical_images_no_cache():
    package, callback = make_package(), SyntheticCallback()
    first, second = join(package,callback), join(package,callback)
    assert len(callback.requests) == 8
    assert [r["identity"]["slot"] for r in callback.requests] == [0,1,2,3]*2
    assert first["reference_metadata"]["join_nonce"] != second["reference_metadata"]["join_nonce"]
    for i in range(4):
        assert np.array_equal(first["joined_public_observation"]["RGB"][i],second["joined_public_observation"]["RGB"][i])
    assert first["reference_metadata"]["actual_freshness_verified"] is False
    assert second["reference_metadata"]["actual_freshness_verified"] is False


def test_reused_callback_workbuffer_noncontiguous_readonly_input_detached_immediately():
    buffer = np.zeros((240,320,3),dtype=np.uint8)
    def callback(request):
        buffer.fill(request["identity"]["slot"]+1)
        view = buffer[:,::-1,:]
        view.flags.writeable = False
        return dict(rgb=view,identity=deepcopy(request["identity"]))
    result = join(callback=callback)
    buffer.fill(99)
    for slot,rgb in enumerate(result["joined_public_observation"]["RGB"]):
        assert bool((rgb == slot+1).all())
        assert rgb.flags.owndata and rgb.flags.c_contiguous and rgb.flags.writeable
        assert not np.shares_memory(buffer,rgb)
    validate_joined_public_observation(result["joined_public_observation"])


def test_deep_input_and_output_independence():
    package, callback = make_package(), SyntheticCallback()
    before = deepcopy(package)
    result = join(package,callback)
    callback.returned[0]["rgb"].fill(200)
    callback.requests[0]["state"]["body_poses_xyz_wxyz"][0][0] = -999.
    callback.returned[0]["identity"]["slot"] = 999
    assert bool((result["joined_public_observation"]["RGB"][0] == 1).all())
    assert result["binding_receipts"][0]["identity"]["slot"] == 0
    result["joined_public_observation"]["command"]["entities"][0]["box_cxcywhr"][0] = -3.
    result["joined_public_observation"]["joint_positions_rad"][0][0] = -9.
    result["reference_metadata"]["render_profile"]["samples"] = 1
    assert package == before and known_render_profile()["samples"] == 64


@pytest.mark.parametrize("field,value",[("join_nonce","stale"),("slot",1),("slot",0.0),("source_row",2),
    ("state_canonical_sha256","0"*64),("profile_sha256","0"*64)])
def test_wrong_state_profile_nonce_order_identity_echo_rejected(field,value):
    def callback(request):
        identity = deepcopy(request["identity"])
        identity[field] = value
        return dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=identity)
    with pytest.raises(BehaviorInputError,match="identity/order/state/profile/nonce"):
        join(callback=callback)


def test_reordered_prior_slot_response_rejected():
    previous = []
    def callback(request):
        response = dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=deepcopy(request["identity"]))
        if previous: return previous[0]
        previous.append(response)
        return response
    with pytest.raises(BehaviorInputError,match="identity/order/state/profile/nonce"):
        join(callback=callback)


def test_stale_response_from_previous_join_rejected_by_nonce_not_image_variance():
    callback = SyntheticCallback()
    join(callback=callback)
    old = callback.returned[0]
    with pytest.raises(BehaviorInputError,match="identity/order/state/profile/nonce"):
        join(callback=lambda request:old)


def test_honest_flags_when_callback_relabels_cached_pixels_with_correct_identity():
    # A caller can lie about execution. Echoes/hashes cannot authenticate that.
    cached = np.zeros((240,320,3),dtype=np.uint8)
    result = join(callback=lambda request:dict(rgb=cached,identity=deepcopy(request["identity"])))
    assert len({r["rgb_sha256"] for r in result["binding_receipts"]}) == 1
    assert result["reference_metadata"]["actual_freshness_verified"] is False
    assert result["reference_metadata"]["actual_rendering_verified"] is False
    assert result["reference_metadata"]["scientific_acceptance"] is False


@pytest.mark.parametrize("field",["state","identity"])
def test_callback_request_mutation_rejected_without_mutating_original_package(field):
    package = make_package()
    before = deepcopy(package)
    def callback(request):
        if field == "state": request["state"]["body_poses_xyz_wxyz"][0][0] += 1
        else: request["identity"]["slot"] += 1
        return dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=deepcopy(request["identity"]))
    with pytest.raises(BehaviorInputError,match="mutated"):
        join(package,callback)
    assert package == before


def test_external_reference_mutation_rejected_and_not_claimed_prevented_by_sandbox():
    package = make_package()
    def callback(request):
        package["supervision"]["action_targets_rad"][0][0] += 1
        return dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=deepcopy(request["identity"]))
    with pytest.raises(BehaviorInputError,match="external reference"):
        join(package,callback)
    # Arbitrary callbacks are not sandboxed; their external side effects remain.
    assert package["supervision"]["action_targets_rad"][0][0] != .004


def test_external_profile_mutation_rejected():
    profile = known_render_profile()
    def callback(request):
        profile["samples"] = 1
        return dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=deepcopy(request["identity"]))
    with pytest.raises(BehaviorInputError,match="unchanged caller render PROFILE"):
        join(callback=callback,profile=profile)


@pytest.mark.parametrize("kind",["float","nan","object","shape","channels","path","dict","list","subclass"])
def test_returned_actual_array_shape_dtype_no_private_path_fallback(kind):
    class Subclass(np.ndarray):
        pass
    arrays = dict(float=lambda:np.zeros((240,320,3),dtype=np.float32),
        nan=lambda:np.full((240,320,3),np.nan,dtype=np.float32),
        object=lambda:np.full((240,320,3),{"PRIVATE_body_origin":999.},dtype=object),
        shape=lambda:np.zeros((320,240,3),dtype=np.uint8),
        channels=lambda:np.zeros((240,320,4),dtype=np.uint8),
        path=lambda:"stored.png",dict=lambda:{"state":{"body_poses_xyz_wxyz":[999.]}},
        list=lambda:[[[0,0,0]]],subclass=lambda:np.zeros((240,320,3),dtype=np.uint8).view(Subclass))
    def callback(request):
        return dict(rgb=arrays[kind](),identity=deepcopy(request["identity"]))
    with pytest.raises(BehaviorInputError,match="Actual RGB ndarray"):
        join(callback=callback)


@pytest.mark.parametrize("where",["response","identity"])
def test_aliased_private_fields_in_response_rejected_not_silently_filtered(where):
    def callback(request):
        response = dict(rgb=np.zeros((240,320,3),dtype=np.uint8),identity=deepcopy(request["identity"]))
        if where == "response": response["private_state"] = request["state"]
        else: response["identity"]["body_poses_xyz_wxyz"] = request["state"]["body_poses_xyz_wxyz"]
        return response
    with pytest.raises(BehaviorInputError,match="namespace"):
        join(callback=callback)


@pytest.mark.parametrize("key",list(known_render_profile()))
def test_complete_known_profile_not_just_quality_tuple_required_before_callback(key):
    callback = SyntheticCallback()
    profile = known_render_profile()
    del profile[key]
    with pytest.raises(BehaviorInputError,match="complete known effective render PROFILE"):
        join(callback=callback,profile=profile)
    assert callback.requests == []


@pytest.mark.parametrize("change",["samples","depth","seed","light","material","extra","numeric_type"])
def test_profile_changes_or_extra_runtime_claims_rejected(change):
    profile = known_render_profile()
    if change == "samples": profile["samples"] = 1
    elif change == "depth": profile["max_depth"] = 6
    elif change == "seed": profile["seed"] += 1
    elif change == "light": profile["key_origin"][0] += .1
    elif change == "material": profile["plastic_roughness"] += .1
    elif change == "extra": profile["actual_rendering_verified"] = True
    elif change == "numeric_type": profile["samples"] = 64.0
    with pytest.raises(BehaviorInputError): join(profile=profile)


def test_known_profile_source_hash_and_exact_four_overrides():
    path = Path(__file__).resolve().parents[1]/"src/so101/renderer_profiles/pile_pathtrace_v1.json"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PROFILE_SOURCE_SHA256
    original = json.loads(raw)
    effective = deepcopy(original)
    effective.update(samples=64,threads=1,width=320,height=240)
    assert effective == known_render_profile()
    assert {key for key in original if original[key] != effective[key]} == {"samples","threads","width","height"}


@pytest.mark.parametrize("change",["private_state","private_sha_only","public_q","public_qdot","previous_command",
    "command","target","lineage","reorder","short","request_extra","reference_extra","source_hash","public_extra",
    "private_public_alias","supervision_alias"])
def test_modified_cross_channel_packages_rejected_before_any_callback(change):
    package,callback = make_package(),SyntheticCallback()
    if change == "private_state": package["private_render_requests"][0]["state"]["body_poses_xyz_wxyz"][0][0] += 1
    elif change == "private_sha_only":
        package["private_render_requests"][0]["state"]["body_poses_xyz_wxyz"][0][0] += 1
        package["reference_metadata"]["history_lineage"][0]["portable_state_sha256"] = canonical_sha(package["private_render_requests"][0]["state"])
    elif change == "public_q": package["public_actor_payload"]["joint_positions_rad"][0][0] += 1
    elif change == "public_qdot": package["public_actor_payload"]["joint_velocities_rad_s"][0][0] += 1
    elif change == "previous_command": package["public_actor_payload"]["previous_commands_rad"][0][0] += 1
    elif change == "command": package["public_actor_payload"]["command"]["entities"][0]["box_cxcywhr"][0] += .01
    elif change == "target": package["supervision"]["action_targets_rad"][0][0] += 1
    elif change == "lineage": package["reference_metadata"]["history_lineage"][0]["previous_command_source_row"] += 1
    elif change == "reorder": package["private_render_requests"].reverse()
    elif change == "short": package["private_render_requests"].pop()
    elif change == "request_extra": package["private_render_requests"][0]["supervision"] = [999.]
    elif change == "reference_extra": package["reference_metadata"]["native_qualified"] = True
    elif change == "source_hash": package["reference_metadata"]["source_sample_canonical_sha256"] = "0"*64
    elif change == "public_extra": package["public_actor_payload"]["entity_camera_position"] = [999.]
    elif change == "private_public_alias": package["public_actor_payload"]["joint_positions_rad"][0] = package["private_render_requests"][0]["state"]["joint_positions_rad"]
    elif change == "supervision_alias": package["supervision"]["action_targets_rad"][0] = package["public_actor_payload"]["previous_commands_rad"][0]
    with pytest.raises(BehaviorInputError): join(package,callback)
    assert callback.requests == []


@pytest.mark.parametrize("flag",["normalized","admitted","training_ready","RGB_join_performed","rendered","model_boundary_probed",
    "source_files_authenticated","native_replay_verified","calibration_verified","semantic_nonexposure_attested"])
def test_input_claim_promotion_rejected_before_callback(flag):
    package,callback = make_package(),SyntheticCallback()
    package["reference_metadata"][flag] = True
    with pytest.raises(BehaviorInputError,match="must not promote"):
        join(package,callback)
    assert callback.requests == []


@pytest.mark.parametrize("change",["schema","private","targets","path","alias","view","dtype","rgb_none","count"])
def test_distinct_joined_validator_rejects_unknown_private_target_or_nonowned_arrays(change):
    public = join()["joined_public_observation"]
    if change == "schema": public["schema"] = "legacy"
    elif change == "private": public["body_poses_xyz_wxyz"] = [999.]
    elif change == "targets": public["action_targets_rad"] = [[999.]*6]*50
    elif change == "path": public["RGB"][0] = "stored.png"
    elif change == "alias": public["RGB"][1] = public["RGB"][0]
    elif change == "view": public["RGB"][0] = public["RGB"][0][:]
    elif change == "dtype": public["RGB"][0] = public["RGB"][0].astype(np.float32)
    elif change == "rgb_none": public["RGB"] = None
    elif change == "count": public["RGB"].pop()
    with pytest.raises(BehaviorInputError): validate_joined_public_observation(public)


def test_explicit_callback_required_no_provider_fallback():
    with pytest.raises(BehaviorInputError,match="Explicit callable"):
        join_live_rgb(make_package(),None,render_profile=known_render_profile())


@pytest.mark.parametrize("failed_slot", [0, 1, 2, 3])
def test_callback_failure_propagates_once_without_retry_fallback_or_remaining_calls(failed_slot):
    package = make_package()
    before = deepcopy(package)
    calls = []
    failure = RuntimeError("synthetic callback failure, not a rendering result")

    def callback(request):
        calls.append(request["identity"]["slot"])
        if calls[-1] == failed_slot:
            raise failure
        return dict(rgb=np.zeros((240, 320, 3), dtype=np.uint8),
                    identity=deepcopy(request["identity"]))

    with pytest.raises(RuntimeError) as caught:
        join(package, callback)
    assert caught.value is failure
    assert calls == list(range(failed_slot + 1))
    assert package == before


def test_warmed_packaging_join_and_validation_need_no_image_or_profile_file_reads(monkeypatch):
    package = make_package()  # Warm existing BaseCommand package imports first.
    profile = known_render_profile()
    callback = SyntheticCallback()

    def forbidden(*args, **kwargs):
        raise AssertionError("No file or stored-image fallback belongs in this connector")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    result = join_live_rgb(package, callback, render_profile=profile)
    validate_joined_public_observation(result["joined_public_observation"])
    assert len(callback.requests) == 4
    assert result["reference_metadata"]["actual_rendering_verified"] is False


@pytest.mark.parametrize("world,folder,contract_sha,expected",[
    ("seed-101","command-001","b2ecb83ca061f7b4a993ae4e787783ad898f872d57f98ebb629d2283931b56ac",7),
    ("seed-102","command-002","973b9c2b43c7e20db7bb9d3370a3486518d0084b4b086c99944721048ec5f88a",61),
    ("seed-102","command-003","2ba11bef735a44115ba91bb871b222b7badb2006e7855a435f736cfac8ceaa32",2),
    ("seed-102-segment003","command-001","b915946c12685bdaf0dcff69eb18074d7ef087677f89b9a3ed36794a9219114a",3),
])
def test_immutable_export_packages_mocked_join_only_no_render_or_native_replay(world,folder,contract_sha,expected):
    root = Path(os.environ.get("BEHAVIOR_LIVE_FIXTURE_DATA","/Library/MgardnerWeb/private/data/lego-robot-data"))/"outputs/rust-lm-behavior-v2"/world
    path = root/folder/"consumer-contract-v1/contract.json"
    if not path.is_file(): pytest.skip("Optional immutable fixture absent; no download/native replay")
    observed = {}
    def pinned(file,sha):
        raw = file.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == sha, str(file)
        observed[file] = sha
        return raw
    contract = json.loads(pinned(path,contract_sha))
    qualification = json.loads(pinned(root/folder/"qualification.json",contract["qualification"]["sha256"]))
    record = json.loads(pinned(root/folder/"command.json",contract["command"]["sha256"]))
    scene = json.loads(pinned(root/"scene.json",contract["source_scene"]["sha256"]))
    assert contract["samples"]["path"] == "state-target-contract.jsonl"
    assert contract["admitted"] is False and contract["training_ready_starts"] == 0
    samples = [json.loads(line) for line in pinned(path.parent/"state-target-contract.jsonl",contract["samples"]["sha256"]).splitlines()]
    source = []
    for item in qualification["source_frames"]:
        file = (root/item["path"]).resolve()
        assert file.is_relative_to(root.resolve()) and file.name == "frames.jsonl"
        source.extend(json.loads(line) for line in pinned(file,item["sha256"]).splitlines())
    assert len(samples) == contract["structural_full50_starts"] == expected
    callback = SyntheticCallback()
    for value in samples:
        package = package_sample(value,source,frozen_command=record["command"],family_id=scene["family_id"],split=scene["frozen_family_split"])
        before = deepcopy(package)
        result = join(package,callback)
        assert package == before
        public = result["joined_public_observation"]
        assert public["command"] == record["command"]
        for field in ("joint_positions_rad","joint_velocities_rad_s","previous_commands_rad"):
            assert public[field] == package["public_actor_payload"][field]
        assert result["reference_metadata"]["actual_rendering_verified"] is False
        assert result["reference_metadata"]["actual_freshness_verified"] is False
        assert result["reference_metadata"]["admitted"] is False
    assert len(callback.requests) == expected*4
    for file,sha in observed.items():
        assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
    print(f"Immutable {record['command']['phrase']} fixture: {expected} packages, {expected*4} synthetic callback invocations; structural binding only, no rendering/replay/freshness/admission claim")
