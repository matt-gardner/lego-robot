"""Model-independent, UNADMITTED, mockable CPU RGB rendezvous.

Calls a supplied callback four times per join, never caches/loads images, and
copies actual returned uint8 arrays. Identity echoes and content hashes check
PROVIDED callback structural binding ONLY: they cannot prove rendering, freshness,
source honesty, semantic nonexposure, calibration or actor/scientific acceptance.
The callback is arbitrary caller code, NOT a sandbox. No real provider is supplied
here; no renderer/FK/native/model/torch/device/preprocessing APIs are imported.

The complete known PROFILE below is stock renderer_profiles/pile_pathtrace_v1.json
at5fac98a9f638cb22dbfaf11fc0a121531265b22f with ONLY samples64/threads1/width320/
height240 overrides. Its equality is NOT camera/model/XML/variant/provider/asset/
calibration identity, nor proof that a callback used the profile or rendered.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from uuid import uuid4

import numpy as np

from so101.behavior_live_input import (
    ACTOR_KEYS, HISTORY, HORIZON, RENDER_INPUT, SCHEMA as PACKAGE_SCHEMA,
    BehaviorInputError, _integer, _keys, _matrix, _same, _sha, _state, _text,
    validate_public_actor_payload,
)


JOIN_SCHEMA = "unadmitted-behavior-live-rgb-rendezvous-v1"
OBSERVATION_SCHEMA = "unadmitted-behavior-public-rgb-observation-v1"
PROFILE_SOURCE = "src/so101/renderer_profiles/pile_pathtrace_v1.json"
PROFILE_SOURCE_COMMIT = "5fac98a9f638cb22dbfaf11fc0a121531265b22f"
PROFILE_SOURCE_SHA256 = "0ec54982c6b94be11281a283018bac9394e27fc7ad070aefb263cd4d0f0fcc79"
_PROFILE_JSON = '''{"version":"pile-pathtrace-v1","threads":1,"samples":64,"seed":1108,
"width":320,"height":240,"max_depth":12,"plastic_roughness":0.09,"plastic_ior":1.49,
"table_roughness":0.25,"table_linear_rgb":[0.48,0.46,0.42],"environment_radiance":0.2,
"key_origin":[-0.25,-0.3,0.65],"key_half_size":0.3,"key_radiance":4.0,"exposure_gain":1.5}'''
PACKAGE_KEYS = frozenset(("private_render_requests", "public_actor_payload", "supervision", "reference_metadata"))
FALSE_PACKAGE_FLAGS = frozenset(("normalized", "admitted", "training_ready", "RGB_join_performed",
    "rendered", "model_boundary_probed", "source_files_authenticated", "native_replay_verified",
    "calibration_verified", "semantic_nonexposure_attested"))
PACKAGE_METADATA_KEYS = FALSE_PACKAGE_FLAGS | frozenset(("schema", "family_id", "split", "validation_scope",
    "provided_row_links_checked", "source_sample_canonical_sha256", "history_lineage", "target_source_rows"))
IDENTITY_KEYS = frozenset(("join_nonce", "slot", "source_row", "state_canonical_sha256", "profile_sha256"))
_PACKAGE_VALIDATION_SCOPE = "structural equality to PROVIDED rows/command only; not source authentication, physical or sensor qualification"


def known_render_profile():
    """Independent value copy; not complete runtime identity or execution proof."""
    return json.loads(_PROFILE_JSON)


def _mutable_ids(value):
    """Detect modified package channels sharing mutable dictionaries/lists."""
    found = set()
    def visit(item):
        if type(item) not in (dict, list):
            return
        if id(item) in found:
            return
        found.add(id(item))
        for child in (item.values() if type(item) is dict else item):
            visit(child)
    visit(value)
    return found


def _hex_sha(value, name):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise BehaviorInputError(f"{name}: lowercase SHA256 required")


def _validate_package(package):
    """Check internal equality, not authenticated origin or original source rows."""
    _keys(package, PACKAGE_KEYS, "exact package_sample output")
    channel_ids = [_mutable_ids(package[key]) for key in sorted(PACKAGE_KEYS)]
    for i, ids in enumerate(channel_ids):
        if any(ids & other for other in channel_ids[:i]):
            raise BehaviorInputError("Cross-channel mutable alias: public/private/target/reference channels must be separate")
    public = package["public_actor_payload"]
    validate_public_actor_payload(public)  # Existing RGB=None validator unchanged.
    meta = package["reference_metadata"]
    _keys(meta, PACKAGE_METADATA_KEYS, "package reference metadata")
    for flag in FALSE_PACKAGE_FLAGS:
        if meta[flag] is not False:
            raise BehaviorInputError(f"Package must not promote {flag}")
    if meta["schema"] != PACKAGE_SCHEMA or meta["validation_scope"] != _PACKAGE_VALIDATION_SCOPE or meta["provided_row_links_checked"] is not True:
        raise BehaviorInputError("Exact package scope/schema declaration required; no provenance authority inferred")
    _text(meta["family_id"], "family")
    if meta["split"] not in ("train", "validation") or type(meta["split"]) is not str:
        raise BehaviorInputError("Exact family split required")
    if public["command"]["scene_id"] != meta["family_id"] or public["command"]["source_camera"] != "wrist_cam":
        raise BehaviorInputError("Public frozen command/reference family-camera mismatch")
    _hex_sha(meta["source_sample_canonical_sha256"], "source sample hash")
    _keys(package["supervision"], frozenset(("action_targets_rad",)), "separate supervision")
    _matrix(package["supervision"]["action_targets_rad"], HORIZON, 6, "separate full50 targets")
    target_rows = meta["target_source_rows"]
    if type(target_rows) is not list or len(target_rows) != HORIZON:
        raise BehaviorInputError("Exact50 target row lineage required")
    for value in target_rows:
        _integer(value, "target row")
    index = target_rows[0]
    if index < HISTORY or target_rows != list(range(index, index+HORIZON)):
        raise BehaviorInputError("No clipped/padded target lineage")
    requests, lineage = package["private_render_requests"], meta["history_lineage"]
    if type(requests) is not list or type(lineage) is not list or len(requests) != HISTORY or len(lineage) != HISTORY:
        raise BehaviorInputError("Exactly four ordered render requests/lineage records required")
    history = []
    for slot, (request, binding) in enumerate(zip(requests, lineage, strict=True)):
        _keys(request, frozenset(("source_row", "state")), "private render request")
        _keys(binding, frozenset(("source_row", "previous_command_source_row", "portable_state_sha256")), "history lineage")
        row = index-HISTORY+1+slot
        for value in (request["source_row"], binding["source_row"], binding["previous_command_source_row"]):
            _integer(value, "history row")
        if request["source_row"] != row or binding["source_row"] != row or binding["previous_command_source_row"] != row-1:
            raise BehaviorInputError("Reordered or substituted request/lineage")
        _state(request["state"])
        state = request["state"]
        if _sha(state) != binding["portable_state_sha256"]:
            raise BehaviorInputError("Private state content differs from lineage hash")
        _same(public["joint_positions_rad"][slot], state["joint_positions_rad"], "public/private joint positions")
        _same(public["joint_velocities_rad_s"][slot], state["joint_velocities_rad_s"], "public/private joint velocities")
        history.append(dict(state=state, previous_command_rad=public["previous_commands_rad"][slot],
                            source_row=row, previous_command_source_row=row-1))
    reconstructed_sample = dict(history=history, action_targets_rad=package["supervision"]["action_targets_rad"],
        target_source_rows=target_rows, render_input=RENDER_INPUT, normalized=False, training_ready=False,
        command=public["command"], family_id=meta["family_id"], split=meta["split"])
    if _sha(reconstructed_sample) != meta["source_sample_canonical_sha256"]:
        raise BehaviorInputError("Cross-channel package content differs from provided sample hash")


def _rgb_array(rgb, *, owned):
    if type(rgb) is not np.ndarray or rgb.shape != (240,320,3) or rgb.dtype != np.dtype("uint8"):
        raise BehaviorInputError("Actual RGB ndarray must have shape240x320x3 and dtypeuint8; no path/object/private-field fallback")
    # uint8 already excludes NaN/Inf; explicit check documents this boundary.
    if not bool(np.isfinite(rgb).all()):
        raise BehaviorInputError("RGB must be finite")
    if owned and (not rgb.flags.owndata or not rgb.flags.c_contiguous or rgb.base is not None):
        raise BehaviorInputError("Joined RGB must be an owned contiguous independent copy")


def validate_joined_public_observation(observation):
    """Shape/namespace/owned-copy checks ONLY, not row binding or freshness proof."""
    _keys(observation, ACTOR_KEYS | frozenset(("schema",)), "versioned joined public observation")
    if observation["schema"] != OBSERVATION_SCHEMA:
        raise BehaviorInputError("Unsupported joined observation schema")
    # Known-key reconstruction, not filtering unknown legacy/private fields.
    unjoined = {key: observation[key] for key in ACTOR_KEYS}
    unjoined["RGB"] = None
    validate_public_actor_payload(unjoined)
    arrays = observation["RGB"]
    if type(arrays) is not list or len(arrays) != HISTORY:
        raise BehaviorInputError("Exactly four actual RGB arrays required")
    for slot, rgb in enumerate(arrays):
        _rgb_array(rgb, owned=True)
        if any(np.shares_memory(rgb, previous) for previous in arrays[:slot]):
            raise BehaviorInputError("Joined RGB slots must not alias each other")


def join_live_rgb(package, render_callback, *, render_profile):
    """Invoke provided callback once per request on every join; no cache or I/O.

    Callback input: {state: exact deepcopy, identity: {join_nonce, slot, source_row,
    state_canonical_sha256, profile_sha256}} ONLY. Return exactly {rgb: ndarray,
    identity: exact echo}. A fresh nonce distinguishes calls, NOT fresh rendering.
    Immediate owned copies detach even a callback's reused work buffer. Identical
    pixels may be legitimate; no content-difference-as-freshness assumption.
    Private requests, references and targets never enter the joined public object.
    """
    _same(render_profile, known_render_profile(), "complete known effective render PROFILE")
    if not callable(render_callback):
        raise BehaviorInputError("Explicit callable required; no provider/file fallback")
    _validate_package(package)
    original_hash = _sha(package)
    snapshot = deepcopy(package)
    nonce, profile_sha = uuid4().hex, _sha(render_profile)
    arrays, receipts = [], []
    for slot, private in enumerate(snapshot["private_render_requests"]):
        identity = dict(join_nonce=nonce, slot=slot, source_row=private["source_row"],
                        state_canonical_sha256=_sha(private["state"]), profile_sha256=profile_sha)
        expected_identity = deepcopy(identity)
        request = dict(state=deepcopy(private["state"]), identity=identity)
        request_hash = _sha(request)
        response = render_callback(request)
        if _sha(request) != request_hash:
            raise BehaviorInputError("Callback mutated its private request/identity")
        if _sha(package) != original_hash:
            raise BehaviorInputError("Callback changed caller package through an external reference")
        _same(render_profile, known_render_profile(), "unchanged caller render PROFILE")
        _keys(response, frozenset(("rgb", "identity")), "callback response")
        _keys(response["identity"], IDENTITY_KEYS, "callback identity echo")
        _same(response["identity"], expected_identity, "callback identity/order/state/profile/nonce")
        _rgb_array(response["rgb"], owned=False)
        rgb = np.array(response["rgb"], dtype=np.uint8, order="C", copy=True)
        _rgb_array(rgb, owned=True)
        arrays.append(rgb)
        receipts.append(dict(identity=deepcopy(expected_identity), rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                             shape=[240,320,3], dtype="uint8", owned_copy=True,
                             scope="PROVIDED callback identity echo + returned content hash only"))
    public = deepcopy(snapshot["public_actor_payload"])
    public["RGB"] = arrays
    public["schema"] = OBSERVATION_SCHEMA
    validate_joined_public_observation(public)
    return dict(joined_public_observation=public, binding_receipts=receipts,
        reference_metadata=dict(schema=JOIN_SCHEMA, normalized=False, training_ready=False, admitted=False,
            RGB_join_performed=True, callback_invocations=HISTORY, join_nonce=nonce,
            render_profile=deepcopy(render_profile), profile_sha256=profile_sha,
            profile_source=dict(path=PROFILE_SOURCE, commit=PROFILE_SOURCE_COMMIT, sha256=PROFILE_SOURCE_SHA256,
                                overrides=dict(samples=64, threads=1, width=320, height=240)),
            actual_rendering_verified=False, actual_freshness_verified=False, source_files_authenticated=False,
            native_replay_verified=False, calibration_verified=False, semantic_nonexposure_attested=False,
            model_boundary_probed=False, scientific_acceptance=False,
            validation_scope="PROVIDED callback structural binding only; nonce distinguishes join calls, not rendering/freshness/honesty; PROFILE excludes model/XML/camera/provider/variant/assets/calibration"))
