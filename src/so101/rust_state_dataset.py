"""Pinned, state-first consumption of benchmark Rust demonstration artifacts.

This reader never grants admission, invents positives, runs a renderer, or steps
physics. Portable kinematic playback and same-build native reset are separate.
Independent physical regrading uses the producer's pinned PURE grader, not an
original controller-success bit. Full-task data remain unsupported by v1.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import platform

import numpy as np

SCHEMA = "rust-demonstrations-v1"
LIMITED_SCOPE = "approach_closure_hold"
MANIFEST_SCOPE = "numerically qualified approach/closure hold only, not unsupported lift/full task"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def parse_json(text):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant {value}")
    return json.loads(text, parse_constant=invalid)


def load_json(path):
    return parse_json(Path(path).read_text())


def contained(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Artifact paths must be relative without traversal")
    path = (root/relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact symlink escapes pinned run root")
    return path


def visual_contract(episode):
    """Content identity, not foreign host absolute asset locations."""
    assets = sorted((Path(item["path"]).name, item["sha256"]) for item in episode["scene"]["assets"])
    if len({name for name, _ in assets}) != len(assets):
        raise ValueError("Ambiguous duplicate asset basenames")
    return {"scene_xml_sha256": episode["scene"]["xml_sha256"], "assets": assets,
            "mapping": episode["mapping"], "camera": episode["camera"],
            "visual_mapping": episode["visual_mapping"]}


CAMERA_FIELDS = {"kind", "width", "height", "position_m", "right", "up", "forward",
                 "fovy_deg", "intrinsic_matrix", "pixel_convention"}
CALIBRATION_UNITS = {"position_m": "metre", "right": "dimensionless", "up": "dimensionless",
                     "forward": "dimensionless", "fovy_deg": "degree", "intrinsic_matrix": "pixel"}


def camera_equivalence(recorded, actual):
    """Numerical calibration equivalence, NOT permission to change hashes/settings.

    Only declared FLOAT calibration leaves allow abs<=1e-12 in the field's
    native units; keys, types, integers, strings and dimensions remain exact.
    Original camera values and canonical JSON digests are always retained.
    """
    for value in (recorded, actual):
        if type(value) is not dict or set(value) != CAMERA_FIELDS:
            raise ValueError("Camera identity mismatch: exact supported calibration keys required")
        if (value["kind"] != "pinhole" or type(value["kind"]) is not str
                or type(value["pixel_convention"]) is not str
                or any(type(value[k]) is not int or value[k] <= 0 for k in ("width", "height"))):
            raise ValueError("Camera identity mismatch: exact pinhole/string/integer dimension types required")
        for field in ("position_m", "right", "up", "forward"):
            if type(value[field]) is not list or len(value[field]) != 3 or any(type(x) is not float for x in value[field]):
                raise ValueError("Camera identity mismatch: expected three floating calibration coordinates")
        if type(value["fovy_deg"]) is not float or not 0 < value["fovy_deg"] < 180:
            raise ValueError("Camera identity mismatch: finite floating fovy in degrees required")
        matrix = value["intrinsic_matrix"]
        if type(matrix) is not list or len(matrix) != 3 or any(type(row) is not list or len(row) != 3 for row in matrix):
            raise ValueError("Camera identity mismatch: expected 3x3 intrinsic matrix")
    changes = []
    def compare(first, second, path, field):
        if type(first) is not type(second):
            raise ValueError(f"Camera identity mismatch: no type coercion at {path}")
        if type(first) is float:
            if not np.isfinite(first) or not np.isfinite(second):
                raise ValueError(f"Camera identity mismatch: nonfinite calibration at {path}")
            delta = abs(first-second)
            if field not in CALIBRATION_UNITS or delta > 1e-12:
                if first != second:
                    raise ValueError(f"Camera identity mismatch: calibration change exceeds 1e-12 at {path}")
            if delta:
                changes.append({"field": path, "abs_delta": delta, "units": CALIBRATION_UNITS[field]})
        elif type(first) is list:
            if len(first) != len(second):
                raise ValueError(f"Camera identity mismatch: list length at {path}")
            for i, (a, b) in enumerate(zip(first, second, strict=True)):
                compare(a, b, f"{path}[{i}]", field)
        elif type(first) not in (int, str) or first != second:
            raise ValueError(f"Camera identity mismatch: exact value/type required at {path}")
    for field in recorded:
        compare(recorded[field], actual[field], f"camera.{field}", field)
    return {"calibration_equivalent": True, "float_absolute_tolerance": 1e-12,
            "tolerance_scope": CALIBRATION_UNITS, "changed_fields": changes,
            "max_abs_delta": max((change["abs_delta"] for change in changes), default=0.),
            "recorded_camera_canonical_sha256": hashlib.sha256(canonical(recorded).encode()).hexdigest(),
            "actual_camera_canonical_sha256": hashlib.sha256(canonical(actual).encode()).hexdigest(),
            "original_camera_hashes_and_metadata_unchanged": True}


def verify_visual_contract(episode, actual):
    recorded = visual_contract(episode)
    if type(actual) is not dict or set(actual) != set(recorded):
        raise ValueError("Scene/assets/body mapping/camera/visual identity mismatch")
    for key in recorded.keys()-{"camera"}:
        if canonical(recorded[key]) != canonical(actual[key]):
            raise ValueError("Scene/assets/body mapping/camera/visual identity mismatch")
    return camera_equivalence(recorded["camera"], actual["camera"])


def validate_mapping(mapping):
    names, ids, offsets = (mapping[k] for k in ("body_names", "body_ids", "qpos_offsets"))
    if (not names or len(ids) != len(names) or len(offsets) != len(names)
            or len(set(names)) != len(names) or len(set(ids)) != len(ids)
            or any(type(i) is not int or i <= 0 for i in ids) or mapping["static_body_id"] != 0):
        raise ValueError("Invalid explicit body ID/name mapping")
    addresses = set(range(6))
    for offset in offsets:
        if type(offset) is not int or offset < 6 or addresses.intersection(range(offset, offset+7)):
            raise ValueError("Overlapping/invalid free-joint qpos offsets")
        addresses.update(range(offset, offset+7))
    for key in ("joint_names", "link_names"):
        if len(mapping[key]) != 6 or len(set(mapping[key])) != 6:
            raise ValueError("Expected six explicit joint/link names")


class RustStateCorpus:
    """Audit one exact immutable subset revision; no automatic 'latest' choice."""
    def __init__(self, manifest, expected_sha256, *, scope):
        self.path = Path(manifest).resolve()
        self.root = self.path.parent
        if digest(self.path) != expected_sha256:
            raise ValueError("Pinned subset manifest SHA256 mismatch")
        self.manifest_sha256 = expected_sha256
        self.manifest = load_json(self.path)
        m = self.manifest
        if m["schema"] != SCHEMA or m.get("benchmark_only") is not True or m.get("admitted") is not False:
            raise ValueError("Only explicitly benchmark-only, unadmitted v1 artifacts supported")
        if scope != LIMITED_SCOPE or m["success_scope"] != MANIFEST_SCOPE:
            raise ValueError("v1 positives support limited approach/closure hold, NOT unsupported lift/full grasp")
        self.scope = scope
        self.grader = importlib.import_module("so101.rust_demonstrations")
        if digest(self.grader.__file__) != m["audit_grader_sha256"]:
            raise ValueError("Independent producer grader source SHA256 mismatch")
        self.episodes, self.rows = {}, {}
        split = m["source_family_split"]
        train, val = split["episodes"]["train"], split["episodes"]["validation"]
        if len(set(train+val)) != len(train+val):
            raise ValueError("Episode leakage/duplicates across train/validation")
        if set(split["families"]["train"]) & set(split["families"]["validation"]):
            raise ValueError("Source family holdout leakage")
        self.positives = m["positive_sft_candidates"]
        positive_ids = self.positives["train"] + self.positives["validation"]
        if not set(positive_ids).issubset(set(train+val)):
            raise ValueError("Positive source missing from frozen split population")
        if len(set(positive_ids)) != len(positive_ids):
            raise ValueError("Duplicate positive episodes")
        excluded = set(m["preflight_rejected_not_usable_tasks"])
        for group in m["failed_attempts_for_evaluation_recovery"].values():
            excluded.update(group)
        excluded.update(m.get("quarantined_episode_ids", []))
        excluded.update(m.get("exclusions", {}))
        if set(positive_ids) & excluded:
            raise ValueError("Positive subset includes failed/preflight/quarantined/excluded source")
        if set(m["paths"]) != set(train+val) or set(m["artifacts"]) != set(train+val):
            raise ValueError("Pinned artifacts/paths do not cover the frozen split population")
        actual_families = {"train": set(), "validation": set()}
        actual_scenes = {"train": set(), "validation": set()}
        for episode_id in train+val:
            files = m["artifacts"][episode_id]
            for name in ("episode.json", "frames.jsonl", "qualification.json", "initial.snapshot"):
                path = contained(self.root, files[name]["path"])
                if path.name != name or digest(path) != files[name]["sha256"]:
                    raise ValueError(f"Artifact SHA256/path mismatch: {episode_id}/{name}")
            folder = contained(self.root, files["episode.json"]["path"]).parent
            if contained(self.root, m["paths"][episode_id]) != folder/"episode.json":
                raise ValueError("Manifest path disagrees with pinned artifact")
            for name in files:
                if contained(self.root, files[name]["path"]).parent != folder:
                    raise ValueError("Cross-episode artifact substitution")
            episode = load_json(folder/"episode.json")
            qualification = load_json(folder/"qualification.json")
            if episode["schema"] != SCHEMA or episode["episode_id"] != episode_id:
                raise ValueError("Episode identity mismatch")
            if episode.get("benchmark_only") is not True:
                raise ValueError("No admission or production qualification inferred")
            which = "train" if episode_id in train else "validation"
            if not episode["family_id"]:
                raise ValueError("Missing original family identity")
            actual_families[which].add(episode["family_id"])
            actual_scenes[which].add(episode["scene"]["xml_sha256"])
            if episode["family_id"] not in split["families"][which]:
                raise ValueError("Episode family disagrees with frozen split")
            self.episodes[episode_id] = {"episode": episode, "folder": folder, "qualification": qualification}
            if episode_id not in positive_ids:
                continue  # Failures are identity-audited, never silently used as positive supervision.
            if episode_id not in self.positives[which] or folder.parent.name != "episodes":
                raise ValueError("Positive membership/preflight path mismatch")
            validate_mapping(episode["mapping"])
            if (episode["task"]["kind"] != "grasp_window" or episode.get("grading_evidence") != "native-tick-v1"
                    or qualification.get("hold_evidence") != "native-tick-v1"):
                raise ValueError("Limited hold requires native-tick grasp-window evidence")
            if episode["frames_path"] != "frames.jsonl" or episode["qualification_path"] != "qualification.json":
                raise ValueError("Unsupported episode artifact aliases")
            if (qualification["episode_sha256"] != files["episode.json"]["sha256"]
                    or qualification["frames_sha256"] != files["frames.jsonl"]["sha256"]
                    or episode["initial_snapshot"]["sha256"] != files["initial.snapshot"]["sha256"]
                    or episode["initial_snapshot"]["path"] != "initial.snapshot"):
                raise ValueError("Episode/qualification internal artifact provenance mismatch")
            snapshot = (folder/"initial.snapshot").read_bytes()
            if not snapshot.startswith(bytes.fromhex(episode["physics"]["snapshot_abi_hex"])):
                raise ValueError("Snapshot ABI header mismatch")
            rows = [parse_json(line) for line in (folder/"frames.jsonl").read_text().splitlines()]
            if not rows or canonical(rows[0]["pre"]) != canonical(episode["initial_state"]):
                raise ValueError("Initial state differs from first pre-action observation")
            previous = None
            for i, row in enumerate(rows):
                if (row["index"] != i or type(row["action"]["ticks"]) is not int
                        or row["dt_s"] != episode["physics"]["dt_s"]):
                    raise ValueError("Invalid transition index, integer ticks or dt identity")
                self.grader.validate_transition(row, episode["mapping"], previous)
                previous = row["post"]
            regraded = self.grader.grade_episode(episode, rows)
            for grade in (qualification, regraded):
                if (grade.get("benchmark_only") is not True or grade.get("admitted", False) is not False
                        or grade.get("physical_pass") is not True or grade.get("hold_observed") is not True
                        or grade.get("pinch_contact") is not True or grade.get("reasons")):
                    raise ValueError("Original qualification AND independent regrade must pass limited hold")
                if grade.get("unsupported_lift_verified") or grade.get("full_task_success"):
                    raise ValueError("Unsupported broader-scope claim in limited benchmark data")
            # Producer's immutable summary compares these outcomes, not controller success.
            for field in ("physical_pass", "pinch_contact", "hold_observed", "unsupported_lift_verified", "full_task_success", "reasons", "metrics"):
                if canonical(qualification[field]) != canonical(regraded[field]):
                    raise ValueError("Original/regraded qualification disagreement; quarantine required")
            self.rows[episode_id] = rows
        if actual_scenes["train"] & actual_scenes["validation"]:
            raise ValueError("Identical scene content appears across family holdout")
        for which in actual_families:
            if actual_families[which] != set(split["families"][which]):
                raise ValueError("Family population differs from frozen split")
        self.summary = {"benchmark_only": True, "admitted": False, "scope": scope,
                        "manifest_sha256": expected_sha256,
                        "positive_counts": {k: len(v) for k,v in self.positives.items()},
                        "excluded_sources": sorted(excluded),
                        "positive_train_and_validation": all(self.positives[k] for k in ("train", "validation")),
                        "native_reset_compatibility": "not inferred from portable kinematics"}
        self.summary["positive_train_and_validation"] = bool(self.summary["positive_train_and_validation"])

    def require_train_validation(self):
        if not self.summary["positive_train_and_validation"]:
            raise ValueError("BLOCKED: limited-scope positive TRAIN and family-disjoint VALIDATION are both required")

    def _positive(self, episode_id):
        if episode_id not in self.rows:
            raise ValueError("Requested source is not an audited positive for the selected scope")
        return self.episodes[episode_id]["episode"]

    def kinematic_rows(self, episode_id, *, expected_visual_contract):
        """Portable pre-action qpos/actions only; no reset/admission/label inference.

        Caller supplies an independently measured renderer contract. Never set it
        to recorded metadata merely to silence a camera or geometry mismatch.
        Labels/images must be generated from this exact scene+camera at consumption.
        """
        episode = self._positive(episode_id)
        calibration = verify_visual_contract(episode, expected_visual_contract)
        offsets = episode["mapping"]["qpos_offsets"]
        rows = []
        for row in self.rows[episode_id]:
            state = row["pre"]
            qpos = np.zeros(max(offsets)+7, dtype=np.float64)
            qpos[:6] = state["joint_positions_rad"]
            for offset, pose in zip(offsets, state["body_poses_xyz_wxyz"], strict=True):
                qpos[offset:offset+7] = pose
            rows.append({"index": row["index"], "qpos": qpos.tolist(),
                         "joint_positions_rad": list(state["joint_positions_rad"]),
                         "joint_targets_rad": list(row["action"]["joint_targets_rad"]),
                         "ticks": row["action"]["ticks"], "physics_time_s": state["time_s"],
                         "state_id": hashlib.sha256(canonical(state).encode()).hexdigest(),
                         "scope": self.scope, "benchmark_only": True,
                         "camera_calibration_equivalence": calibration,
                         "provenance": "portable recorded Rust kinematics; NOT newly stepped local dynamics"})
        return rows

    def restore_native(self, episode_id):
        episode = self._positive(episode_id)
        import legophys
        native = importlib.import_module("legophys._native")
        expected = episode["physics"]
        if (legophys.__version__ != expected["package_version"] or digest(native.__file__) != expected["native_sha256"]
                or platform.machine() != expected["machine"]):
            raise ValueError("Native snapshot reset requires exact package/build/machine; 0.2/0.3 or cross-platform playback is not reset")
        folder = self.episodes[episode_id]["folder"]
        # Recheck at use boundary to reject data mutated after audit.
        path = folder/"initial.snapshot"
        if digest(path) != expected_snapshot_sha(episode):
            raise ValueError("Snapshot changed after audit")
        world = legophys.World.restore(path.read_bytes())
        if world.mapping() != episode["mapping"]:
            raise ValueError("Restored native body/joint mapping mismatch")
        initial = episode["initial_state"]
        if world.tick != initial["tick"] or world.time != initial["time_s"]:
            raise ValueError("Restored clock differs from recorded initial state")
        for actual, key in ((world.joints(), "joint_positions_rad"), (world.poses(), "body_poses_xyz_wxyz"),
                            (world.velocities(), "body_velocities_m_s_rad_s")):
            np.testing.assert_array_equal(actual, initial[key])
        return world  # Settlement detector history is reset; requalify before new task commands.


def expected_snapshot_sha(episode):
    return episode["initial_snapshot"]["sha256"]
