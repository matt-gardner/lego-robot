"""Pure, UNADMITTED v2 behavior packaging; NOT a trainer/model encoder.

Private render requests retain exact portable states. Public actor payloads contain
ONLY raw public joint history, actual preceding commands, the exact frozen public
BaseCommand and a None RGB placeholder for a FUTURE live join. Targets and lineage
are separate namespaces. No files/PNGs, renderer, normalization, tensors, native
World, model, optimizer or device APIs are used here.

Validation compares caller-provided samples/rows/frozen command. It does NOT
authenticate their origin, qualify sensors/calibration, prove semantic nonexposure,
replay physics, grant admission or establish fresh-image/model consumption.

BaseCommand is reused lazily, without reimplementing its geometric range rules.
Its existing control_model package __init__ also imports the NumPy/OpenCV dataset
helpers. That optional import cost is inherited; no such helper is called here,
and no torch/MuJoCo/renderer/model import or instance is needed by this module.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math


SCHEMA = "unadmitted-behavior-live-input-packaging-v1"
HISTORY = 4
HORIZON = 50
RENDER_INPUT = "exact recorded portable state, live original-quality wrist renderer"
SAMPLE_KEYS = frozenset(("history", "action_targets_rad", "target_source_rows",
                         "render_input", "normalized", "training_ready", "command",
                         "family_id", "split"))
STATE_KEYS = frozenset(("tick", "time_s", "body_poses_xyz_wxyz",
                        "body_velocities_m_s_rad_s", "joint_positions_rad",
                        "joint_velocities_rad_s", "arm_poses_xyz_wxyz",
                        "arm_velocities_m_s_rad_s"))
ROW_KEYS = frozenset(("action", "decision_id", "diagnostics", "dt_s", "index",
                      "phase", "pre", "post"))
ACTOR_KEYS = frozenset(("joint_positions_rad", "joint_velocities_rad_s",
                        "previous_commands_rad", "command", "RGB"))
COMMAND_KEYS = frozenset(("command_id", "scene_id", "source_camera",
                          "source_timestamp", "phrase", "entities"))
ENTITY_REQUIRED = frozenset(("entity_id", "role", "box_cxcywhr"))


class BehaviorInputError(ValueError):
    """Malformed, discontinuous, substituted or out-of-namespace input."""


def _keys(value, required, name, optional=frozenset()):
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - optional:
        raise BehaviorInputError(f"{name}: exact namespace required")


def _number(value, name):
    if type(value) not in (int, float):
        raise BehaviorInputError(f"{name}: finite JSON number required, not bool/coercion")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise BehaviorInputError(f"{name}: finite JSON number required")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise BehaviorInputError(f"{name}: integer >= {minimum} required")


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise BehaviorInputError(f"{name}: nonempty string required")


def _vector(value, count, name):
    if type(value) is not list or len(value) != count:
        raise BehaviorInputError(f"{name}: exact length {count} JSON list required")
    for number in value:
        _number(number, name)


def _matrix(value, rows, columns, name):
    if type(value) is not list or len(value) != rows:
        raise BehaviorInputError(f"{name}: exact shape {rows}x{columns} required")
    for row in value:
        _vector(row, columns, name)


def _canonical(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError) as error:
        raise BehaviorInputError("Only finite JSON data supported") from error


def _same(actual, expected, name):
    # Preserve JSON number representations as well as values: no coercion,
    # clipping, quaternion renormalization or zero/sign rewriting.
    if _canonical(actual) != _canonical(expected):
        raise BehaviorInputError(f"{name}: differs from provided exact reference")


def _sha(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _state(state):
    _keys(state, STATE_KEYS, "private portable state")
    _integer(state["tick"], "state tick")
    _number(state["time_s"], "state time")
    if state["time_s"] < 0:
        raise BehaviorInputError("state time must be nonnegative")
    for key in ("joint_positions_rad", "joint_velocities_rad_s"):
        _vector(state[key], 6, key)
    bodies = state["body_poses_xyz_wxyz"]
    if type(bodies) is not list or not bodies:
        raise BehaviorInputError("private body pose population must be nonempty")
    _matrix(bodies, len(bodies), 7, "private body poses")
    _matrix(state["body_velocities_m_s_rad_s"], len(bodies), 6, "private body velocities")
    _matrix(state["arm_poses_xyz_wxyz"], 6, 7, "private arm poses")
    _matrix(state["arm_velocities_m_s_rad_s"], 6, 6, "private arm velocities")


def _command(command):
    _keys(command, COMMAND_KEYS, "frozen command")
    for key in ("command_id", "scene_id", "source_camera", "phrase"):
        _text(command[key], key)
    _number(command["source_timestamp"], "command timestamp")
    if type(command["entities"]) is not list or not command["entities"]:
        raise BehaviorInputError("command entities must be a nonempty JSON list")
    for entity in command["entities"]:
        _keys(entity, ENTITY_REQUIRED, "frozen command entity", frozenset(("camera_depth_m",)))
        _text(entity["entity_id"], "entity id")
        _text(entity["role"], "entity role")
        _vector(entity["box_cxcywhr"], 5, "frozen public command box")
        if entity.get("camera_depth_m") is not None:
            _number(entity["camera_depth_m"], "frozen public command depth")
    # Existing schema validates phrase/role/cardinality/offscreen box/depth rules.
    # Its coercing return value is deliberately NOT used to rewrite the input.
    from so101.control_model.command import BaseCommand

    try:
        BaseCommand.from_dict(command)
    except (ValueError, TypeError, KeyError) as error:
        raise BehaviorInputError(f"Invalid existing BaseCommand: {error}") from error


def validate_public_actor_payload(payload):
    """Reject unknown/legacy/private fields; RGB joining is intentionally unavailable.

    This structural whitelist is not proof that caller-supplied public numbers
    were collected honestly. No private-to-public semantic attestation is made.
    """
    _keys(payload, ACTOR_KEYS, "public actor payload")
    for key in ("joint_positions_rad", "joint_velocities_rad_s", "previous_commands_rad"):
        _matrix(payload[key], HISTORY, 6, key)
    _command(payload["command"])
    if payload["RGB"] is not None:
        raise BehaviorInputError("RGB must remain None pending a separately verified future live join; no path/PNG fallback")


def _source_row(row):
    _keys(row, ROW_KEYS, "v2 source row (legacy Frame dictionaries forbidden)")
    _integer(row["decision_id"], "decision_id", 1)
    _integer(row["index"], "decision-local row index")
    _text(row["phase"], "phase")
    if type(row["diagnostics"]) is not dict:
        raise BehaviorInputError("Private diagnostics must remain a separate dictionary")
    _number(row["dt_s"], "source dt_s")
    if row["dt_s"] <= 0:
        raise BehaviorInputError("source dt_s must be positive")
    _keys(row["action"], frozenset(("kind", "units", "ticks", "joint_targets_rad")), "source action")
    action = row["action"]
    if action["kind"] != "joint_position_target" or action["units"] != "radian":
        raise BehaviorInputError("Exact raw radian position-command contract required")
    _integer(action["ticks"], "action ticks", 1)
    _vector(action["joint_targets_rad"], 6, "source command")
    _state(row["pre"])
    _state(row["post"])
    if (row["post"]["tick"] - row["pre"]["tick"] != action["ticks"]
            or row["post"]["time_s"] <= row["pre"]["time_s"]):
        raise BehaviorInputError("Source transition must advance its declared ticks/time")
    if len(row["pre"]["body_poses_xyz_wxyz"]) != len(row["post"]["body_poses_xyz_wxyz"]):
        raise BehaviorInputError("Private body population changed within source transition")


def package_sample(sample, source_rows, *, frozen_command, family_id, split):
    """Package one exact v2 export against PROVIDED rows and frozen command.

    source_rows are the complete command-local ordered transition list, not a
    cropped history or synthesized initial state. Only the required54-row window
    is inspected. Source-file hashes/admission/native replay are NOT checked here;
    the caller must separately authenticate its reference inputs. All outputs are
    deep independent copies, NOT immutable containers or a legacy trainer batch.
    """
    _keys(sample, SAMPLE_KEYS, "v2 exported sample")
    if sample["normalized"] is not False or sample["training_ready"] is not False:
        raise BehaviorInputError("Sample must explicitly remain unnormalized and not training_ready")
    if sample["render_input"] != RENDER_INPUT:
        raise BehaviorInputError("Exact live render input declaration required; no stored PNG fallback")
    _text(family_id, "expected family")
    if type(split) is not str or split not in ("train", "validation"):
        raise BehaviorInputError("Explicit frozen train/validation split required")
    _same(sample["family_id"], family_id, "family")
    _same(sample["split"], split, "split")
    _command(frozen_command)
    _command(sample["command"])
    _same(sample["command"], frozen_command, "frozen LM command")
    if frozen_command["scene_id"] != family_id or frozen_command["source_camera"] != "wrist_cam":
        raise BehaviorInputError("Frozen command must bind provided family and wrist_cam")
    history = sample["history"]
    if type(history) is not list or len(history) != HISTORY:
        raise BehaviorInputError("Exactly four history states/real previous commands required")
    targets = sample["action_targets_rad"]
    _matrix(targets, HORIZON, 6, "full real action_targets_rad")
    target_rows = sample["target_source_rows"]
    if type(target_rows) is not list or len(target_rows) != HORIZON:
        raise BehaviorInputError("Exactly50 target source rows required")
    for row in target_rows:
        _integer(row, "target source row")
    index = target_rows[0]
    if index < HISTORY or target_rows != list(range(index, index + HORIZON)):
        raise BehaviorInputError("Contiguous full50 target lineage required; no clipping/bootstrap/padding")
    if type(source_rows) is not list or len(source_rows) < index + HORIZON:
        raise BehaviorInputError("Missing complete real source-row window; no tail padding")
    first = index - HISTORY
    for ordinal in range(first, index + HORIZON):
        _source_row(source_rows[ordinal])
        if ordinal > first:
            _same(source_rows[ordinal-1]["post"], source_rows[ordinal]["pre"], "source transition continuity")
    _same(targets, [source_rows[i]["action"]["joint_targets_rad"] for i in target_rows], "50 real source actions")
    requests, positions, velocities, previous_commands, lineage = [], [], [], [], []
    for context, ordinal in zip(history, range(index-HISTORY+1, index+1), strict=True):
        _keys(context, frozenset(("state", "previous_command_rad", "source_row", "previous_command_source_row")), "history context")
        _integer(context["source_row"], "history source row")
        _integer(context["previous_command_source_row"], "previous-command source row")
        if context["source_row"] != ordinal or context["previous_command_source_row"] != ordinal-1:
            raise BehaviorInputError("Four exact history/real preceding-command source rows required")
        _same(context["state"], source_rows[ordinal]["pre"], "history private state")
        _vector(context["previous_command_rad"], 6, "previous_command_rad")
        _same(context["previous_command_rad"], source_rows[ordinal-1]["action"]["joint_targets_rad"], "actual provided previous command")
        state = context["state"]
        requests.append(dict(source_row=ordinal, state=deepcopy(state)))
        positions.append(deepcopy(state["joint_positions_rad"]))
        velocities.append(deepcopy(state["joint_velocities_rad_s"]))
        previous_commands.append(deepcopy(context["previous_command_rad"]))
        lineage.append(dict(source_row=ordinal, previous_command_source_row=ordinal-1,
                            portable_state_sha256=_sha(state)))
    public = dict(joint_positions_rad=positions, joint_velocities_rad_s=velocities,
                  previous_commands_rad=previous_commands, command=deepcopy(frozen_command), RGB=None)
    validate_public_actor_payload(public)
    return dict(
        private_render_requests=requests,
        public_actor_payload=public,
        supervision=dict(action_targets_rad=deepcopy(targets)),
        reference_metadata=dict(
            schema=SCHEMA, family_id=family_id, split=split, normalized=False,
            admitted=False, training_ready=False, RGB_join_performed=False,
            rendered=False, model_boundary_probed=False,
            source_files_authenticated=False, native_replay_verified=False,
            calibration_verified=False, semantic_nonexposure_attested=False,
            validation_scope="structural equality to PROVIDED rows/command only; not source authentication, physical or sensor qualification",
            provided_row_links_checked=True, source_sample_canonical_sha256=_sha(sample),
            history_lineage=lineage, target_source_rows=deepcopy(target_rows)),
    )
