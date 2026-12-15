"""Bounded Rust state-first demonstrations; no dynamics fallback or data admission.

MJCF and historical command traces are optional *task/controller seeds*. Every
recorded transition is advanced anew by legophys. No historical state is emitted
as a Rust outcome. Kinematic records, unlike native snapshots, are portable.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time
import xml.etree.ElementTree as ET

SCHEMA = "rust-demonstrations-v1"


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_new(path: Path, value) -> None:
    """Immutable publication: never replace an existing artifact."""
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    path.chmod(0o644)


def event(root: Path, status: str, **fields) -> None:
    # Single collector owns a run; completed episode files are never mutated.
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(canonical({"status": status, "unix_time": time.time(), **fields}) + "\n")


def runtime_identity() -> dict:
    import legophys
    native = importlib.import_module("legophys._native")
    return {"package_version": legophys.__version__, "native_sha256": digest(Path(native.__file__)),
            "machine": platform.machine(), "python": platform.python_version()}


def verify_runtime(episode: dict) -> None:
    """Reject incompatible native resets before passing untrusted bytes to Rust."""
    actual = runtime_identity()
    for key in ("package_version", "native_sha256", "machine"):
        if episode["physics"][key] != actual[key]:
            raise ValueError(f"native snapshot runtime mismatch: {key}")


def restore_episode(folder: Path):
    from legophys import World
    episode = json.loads((folder / "episode.json").read_text())
    verify_runtime(episode)
    snapshot = folder / episode["initial_snapshot"]["path"]
    if digest(snapshot) != episode["initial_snapshot"]["sha256"]:
        raise ValueError("snapshot checksum mismatch")
    world = World.restore(snapshot.read_bytes())
    if world.mapping() != episode["mapping"]:
        raise ValueError("snapshot mapping mismatch")
    return world


def capture_state(world) -> dict:
    return {"tick": world.tick, "time_s": world.time,
            "body_poses_xyz_wxyz": world.poses(),
            "body_velocities_m_s_rad_s": world.velocities(),
            "joint_positions_rad": world.joints(),
            "joint_velocities_rad_s": world.joint_velocities(),
            "arm_poses_xyz_wxyz": world.arm_poses(),
            "arm_velocities_m_s_rad_s": world.arm_velocities()}


@dataclass(frozen=True)
class Rules:
    required_hold_s: float = 1.0
    min_jaw_load_n: float = 1e-5
    max_relative_speed_m_s: float = .03
    max_slip_m: float = .001
    max_overlap_m: float = .001
    max_static_overlap_m: float = .0003
    min_lift_m: float = .01


def relative_position(body, arm):
    """Body origin in wrist/fixed-jaw link frame; quaternion order wxyz."""
    import numpy as np
    w, x, y, z = arm[3:]
    rotation = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                         [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                         [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return (rotation.T @ (np.array(body[:3])-arm[:3])).tolist()


def relative_quaternion(body, arm) -> list[float]:
    aw, ax, ay, az = arm[3:]
    bw, bx, by, bz = body[3:]
    # conjugate(arm) * body, wxyz
    return [aw*bw+ax*bx+ay*by+az*bz,
            aw*bx-ax*bw-ay*bz+az*by,
            aw*by+ax*bz-ay*bw-az*bx,
            aw*bz-ax*by+ay*bx-az*bw]


def angular_delta(a, b) -> float:
    chord = min(norm_delta(a, b), norm_delta(a, [-x for x in b]))
    return 4*math.asin(min(1., chord/2))


def norm_delta(a, b) -> float:
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b, strict=True)))


def diagnostics(world, target: int) -> dict:
    """Fresh post-correction overlaps, separate from cached solver load evidence."""
    pile = world.current_contacts()
    arm = world.current_arm_contacts()
    own = world.current_self_contacts()
    maximum = max([0.] + [-row[2] for row in pile + arm + own])
    static = max([0.] + [-gap for a, b, gap in pile if a == 0 or b == 0]
                 + [-gap for _, body, gap in arm if body == 0])
    methods = world.solver_contact_methods() if hasattr(world, "solver_contact_methods") else None
    return {"target_body_id": target, "solver_contact_methods": methods,
            "contact_method_scope": "cached pile/static producers only; arm/self/body-pair limitations remain",
            "jaw_loads_n": list(world.jaw_loads(target)),
            "current_contacts": pile, "current_arm_contacts": arm,
            "current_self_contacts": own, "max_overlap_m": maximum,
            "max_static_overlap_m": static,
            "target_support_impulses_native": world.support_impulses(target),
            "support_force_validated": False,
            "force_scope": "last pre-integration solver impulse/dt; not a fresh sensor",
            "overlap_scope": "cold post-correction geometry, including fixed-jaw link4",
            "support_scope": "cached normalized solver impulses; not validated SI support force"}


def initial_preflight(world, target: int, settlement: dict, rules: Rules | None = None) -> dict:
    """Reject invalid reset tasks before executing any scripted trajectory."""
    rules = rules or Rules()
    evidence = diagnostics(world, target)
    reasons = []
    if not settlement.get("settled"):
        reasons.append("initial_scene_not_settled")
    if evidence["max_overlap_m"] > rules.max_overlap_m:
        reasons.append("initial_body_arm_self_or_obstacle_overlap")
    if evidence["max_static_overlap_m"] > rules.max_static_overlap_m:
        reasons.append("initial_table_or_static_obstacle_overlap")
    return {"passed": not reasons, "reasons": reasons, "diagnostics": evidence,
            "scope": "cold exact reset-state geometry plus cumulative sampled motion; no task commands yet"}


def validate_transition(row: dict, mapping: dict, previous: dict | None = None) -> None:
    """Fail closed for identity/unit/alignment errors before independent grading."""
    import numpy as np
    action, pre, post = row["action"], row["pre"], row["post"]
    if action["kind"] != "joint_position_target" or action["units"] != "radian":
        raise ValueError("actions must be absolute joint position targets in radians")
    if len(action["joint_targets_rad"]) != 6 or action["ticks"] <= 0:
        raise ValueError("expected six targets and positive ticks")
    if post["tick"] - pre["tick"] != action["ticks"]:
        raise ValueError("pre/post tick mismatch")
    if not math.isclose(post["time_s"]-pre["time_s"], action["ticks"]*row["dt_s"], abs_tol=1e-9):
        raise ValueError("pre/post time mismatch")
    if previous is not None and canonical(previous) != canonical(pre):
        raise ValueError("state continuity mismatch")
    for state in (pre, post):
        expected = {"body_poses_xyz_wxyz": (len(mapping["body_names"]), 7),
                    "body_velocities_m_s_rad_s": (len(mapping["body_names"]), 6),
                    "joint_positions_rad": (6,), "joint_velocities_rad_s": (6,),
                    "arm_poses_xyz_wxyz": (6, 7), "arm_velocities_m_s_rad_s": (6, 6)}
        for field, shape in expected.items():
            array = np.asarray(state[field])
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"invalid complete state field: {field}")
        for field in ("body_poses_xyz_wxyz", "arm_poses_xyz_wxyz"):
            if not np.allclose(np.linalg.norm(np.asarray(state[field])[:, 3:], axis=1), 1., atol=1e-6):
                raise ValueError("invalid state quaternion")
    if not np.isfinite(action["joint_targets_rad"]).all():
        raise ValueError("nonfinite action")


def grade_episode(episode: dict, rows: list[dict], rules: Rules | None = None) -> dict:
    """Recompute outcomes from recorded evidence, not controller 'success' flags.

    Pinch, hold and unsupported lift are intentionally separate outcomes. No
    current API validates mixed-scene support force, so full lift fails closed.
    """
    rules = rules or Rules(**episode["grading_rules"])
    mapping = episode["mapping"]
    target = episode["task"]["target_body_id"]
    ids = mapping["body_ids"]
    reasons = set(episode.get("initial_preflight", {}).get("reasons", []))
    if target not in ids or mapping["body_names"][ids.index(target)] != episode["task"]["target_body_name"]:
        return {"physical_pass": False, "reasons": ["wrong_target_identity"], "benchmark_only": True}
    target_index = ids.index(target)
    longest = held = 0.
    pinch_count = 0
    slip_peak = max_lift = overlap_peak = static_peak = 0.
    anchor = prior_relative = previous = prior_quat = None
    max_relative_speed = 0.
    baseline = rows[0]["pre"]["body_poses_xyz_wxyz"][target_index][2] if rows else 0.
    radius = next((body["radius_m"] for body in episode["settlement"].get("bodies", [])
                   if body["kind"] == "body" and body["id"] == target), .05)
    for row in rows:
        try:
            validate_transition(row, mapping, previous)
        except (ValueError, KeyError, TypeError) as exc:
            reasons.add(f"invalid_transition:{exc}")
            break
        previous = row["post"]
        diag = row["diagnostics"]
        if diag.get("target_body_id") != target:
            reasons.add("wrong_target_identity")
        if not diag.get("all_native_ticks_checked"):
            reasons.add("incomplete_substep_overlap_evidence")
        if not all(math.isfinite(diag[key]) and diag[key] >= 0 for key in
                   ("substep_max_overlap_m", "substep_max_static_overlap_m")):
            reasons.add("invalid_substep_overlap_evidence")
        overlap_peak = max(overlap_peak, diag["substep_max_overlap_m"])
        static_peak = max(static_peak, diag["substep_max_static_overlap_m"])
        post = row["post"]
        evidence = diag.get("tick_evidence")
        tick_mode = evidence is not None
        if episode.get("grading_evidence") == "native-tick-v1" and not tick_mode:
            reasons.add("missing_native_tick_hold_evidence")
        if not tick_mode:
            # Legacy smoke supports only action-rate hold evidence; preserve the
            # original population and record that limitation rather than relabel it.
            evidence = [{"tick": post["tick"], "target_body_id": target,
                "relative_position_m": relative_position(post["body_poses_xyz_wxyz"][target_index], post["arm_poses_xyz_wxyz"][4]),
                "relative_quaternion_wxyz": relative_quaternion(post["body_poses_xyz_wxyz"][target_index], post["arm_poses_xyz_wxyz"][4]),
                "jaw_loads_n": diag["jaw_loads_n"], "target_z_m": post["body_poses_xyz_wxyz"][target_index][2],
                "max_overlap_m": diag["substep_max_overlap_m"], "max_static_overlap_m": diag["substep_max_static_overlap_m"]}]
        if tick_mode and (len(evidence) != row["action"]["ticks"] or
                          [item["tick"] for item in evidence] != list(range(row["pre"]["tick"]+1, post["tick"]+1))):
            reasons.add("incomplete_native_tick_hold_evidence")
        bilateral_this_frame = False
        for item in evidence:
            duration = row["dt_s"] * (1 if tick_mode else row["action"]["ticks"])
            if item.get("target_body_id") != target:
                reasons.add("wrong_target_identity")
            relative = item["relative_position_m"]
            quat = item["relative_quaternion_wxyz"]
            numeric = relative + quat + item["jaw_loads_n"] + [item["target_z_m"], item["max_overlap_m"], item["max_static_overlap_m"]]
            if not all(math.isfinite(x) for x in numeric):
                reasons.add("nonfinite_tick_evidence")
                continue
            relative_speed = ((norm_delta(relative, prior_relative) + radius*angular_delta(quat, prior_quat))/duration
                              if prior_relative is not None else math.inf)
            prior_relative, prior_quat = relative, quat
            if math.isfinite(relative_speed):
                max_relative_speed = max(max_relative_speed, relative_speed)
            loads = item["jaw_loads_n"]
            pinched = len(loads) == 2 and all(x > rules.min_jaw_load_n for x in loads)
            bilateral_this_frame |= pinched
            if pinched and relative_speed <= rules.max_relative_speed_m_s:
                anchor = relative if anchor is None else anchor
                slip = norm_delta(relative, anchor)
                slip_peak = max(slip_peak, slip)
                held = held + duration if slip <= rules.max_slip_m else 0.
            else:
                held, anchor = 0., None
            longest = max(longest, held)
            max_lift = max(max_lift, item["target_z_m"]-baseline)
            overlap_peak = max(overlap_peak, item["max_overlap_m"])
            static_peak = max(static_peak, item["max_static_overlap_m"])
        pinch_count += int(bilateral_this_frame)
    if not rows:
        reasons.add("empty_episode")
    if not episode["settlement"].get("settled"):
        reasons.add("initial_scene_not_settled")
    if overlap_peak > rules.max_overlap_m:
        reasons.add("body_arm_self_or_obstacle_overlap")
    if static_peak > rules.max_static_overlap_m:
        reasons.add("table_or_static_obstacle_overlap")
    if longest + 1e-12 < rules.required_hold_s:
        reasons.add("no_bilateral_low_relative_motion_hold")
    hold = longest + 1e-12 >= rules.required_hold_s
    if episode["task"]["kind"] == "lift":
        if max_lift < rules.min_lift_m:
            reasons.add("insufficient_lift")
        # Geometric absence of overlaps alone is not validated absence of support.
        reasons.add("unsupported_lift_force_evidence_unavailable")
    return {"schema": SCHEMA, "physical_pass": not reasons, "benchmark_only": True,
            "pinch_contact": pinch_count > 0, "hold_observed": hold,
            "unsupported_lift_verified": False, "full_task_success": False,
            "reasons": sorted(reasons), "metrics": {"recorded_transitions": len(rows),
            "bilateral_contact_frames": pinch_count, "longest_hold_s": longest,
            "max_relative_speed_m_s": max_relative_speed, "max_slip_m": slip_peak,
            "max_lift_m": max_lift, "max_overlap_m": overlap_peak,
            "max_static_overlap_m": static_peak}, "rules": asdict(rules),
            "hold_evidence": episode.get("grading_evidence", "legacy-action-rate-only"),
            "limitations": ["jaw loads are solver estimates, not measured sensors",
                "support impulses have no validated mixed-scene force interpretation",
                "cold overlap depth is engine geometry evidence, not an external collision oracle",
                "no admission, human review or all-parts coverage is implied"]}


def family_split(episodes: list[dict], validation_fraction: float = .2, salt: str = "rust-v1") -> dict:
    """Deterministic family holdout; never force sibling episodes into both sets."""
    if not 0 <= validation_fraction <= 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups = {name: [] for name in ("train", "validation")}
    families = {name: set() for name in groups}
    seen = set()
    for item in sorted(episodes, key=lambda x: x["episode_id"]):
        if item["episode_id"] in seen:
            raise ValueError("duplicate episode ID")
        seen.add(item["episode_id"])
        # family_id must identify the original pile AND all its task/pose siblings.
        family = item["family_id"]
        if not family:
            raise ValueError("missing family identity")
        score = int(hashlib.sha256(f"{salt}:{family}".encode()).hexdigest(), 16)/2**256
        split = "validation" if score < validation_fraction else "train"
        groups[split].append(item["episode_id"])
        families[split].add(family)
    assert not families["train"] & families["validation"]
    return {"schema": SCHEMA, "salt": salt, "validation_fraction": validation_fraction,
            "episodes": groups, "families": {k: sorted(v) for k, v in families.items()},
            "counts": {k: {"episodes": len(groups[k]), "families": len(families[k])} for k in groups},
            "population": "all completed episodes, including physical failures; no admission",
            "empty_holdout_warning": bool(episodes) and not groups["validation"]}


def camera_and_visuals(xml_path: Path, assets: Path, names: list[str]) -> dict:
    """Decode only: MuJoCo FK supplies visual identity, never dynamics."""
    import mujoco as mj
    import numpy as np
    tree = ET.parse(xml_path)
    tree.find("compiler").set("meshdir", str(assets))
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    position = np.array([.45, -.4, .4])
    forward = np.array([.2, 0., .03])-position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    focal = 240/math.tan(math.radians(45)/2)
    dependencies = []
    for element in tree.findall(".//asset/*"):
        filename = element.get("file")
        if filename:
            path = assets / filename
            dependencies.append({"path": str(path.resolve()), "sha256": digest(path)})
    from so101.rust_wrist_labels import calibration
    return {"camera": {**calibration(model),
            "extrinsics_source": "FK from each recorded state and wrist_cam attachment; not a static camera"},
            "auxiliary_overview_camera": {"kind": "pinhole", "width": 640, "height": 480,
            "position_m": position.tolist(), "right": right.tolist(), "up": up.tolist(),
            "forward": forward.tolist(), "fovy_deg": 45., "intrinsic_matrix":
            [[focal, 0, 320.], [0, focal, 240.], [0, 0, 1.]],
            "pixel_convention": "u right, v down; optical forward is +depth"},
            "visual_mapping": {"body_names": names, "qpos_offsets":
                [int(model.jnt_qposadr[model.body(name).jntadr[0]]) for name in names],
                "arm_joint_names": [model.joint(i).name for i in range(6)],
                "geoms": [{"name": model.geom(i).name, "body_name": model.body(int(model.geom_bodyid[i])).name,
                           "rgba": model.geom_rgba[i].tolist()} for i in range(model.ngeom)]},
            "assets": sorted(dependencies, key=lambda x: x["path"])}


def _source_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def validate_candidate_context(context: dict, trace_path: Path) -> None:
    """Explicit benchmark bypass for blocked recipes, never production readiness."""
    if context.get("mode") != "experimental_candidate" or context.get("production_ready") is not False:
        raise ValueError("requires explicit experimental candidate mode, not production readiness")
    expected = context.get("expected_runtime", {})
    if expected.get("package_version") != "0.4.0":
        raise ValueError("candidate experiment requires deliberately pinned validated 0.4.0 runtime")
    actual = runtime_identity()
    for key in ("package_version", "native_sha256", "machine"):
        if actual[key] != expected.get(key):
            raise ValueError(f"experimental runtime identity mismatch: {key}")
    if context.get("allowed_inputs", {}).get(str(trace_path.resolve())) != digest(trace_path):
        raise ValueError("experimental input trace not bound to approved run manifest")
    if not {"engine_validation", "wrist_bridge"}.issubset({item.get("scope") for item in context.get("prerequisites", [])}):
        raise ValueError("experimental run missing engine/bridge prerequisite receipts")
    for receipt in context["prerequisites"]:
        if digest(Path(receipt["path"])) != receipt["sha256"]:
            raise ValueError("experimental prerequisite receipt hash mismatch")


def collect_trace_seed(trace_path: Path, output: Path, *, max_frames: int = 120,
                       max_wall_s: float = 90., settle_max_s: float = 10.,
                       settle_window_s: float = 1., task_kind: str = "grasp_window",
                       hold_extension_s: float = 0., candidate_context: dict | None = None) -> dict:
    """Collect a bounded command-seeded attempt, keeping failures and all retries.

    Initial poses and desired commands may come from an old task. Its old physical
    outcomes/acceptance labels are never read as grading evidence.
    """
    from legophys.mjcf_scene import load
    trace_path = trace_path.resolve()
    trace = json.loads(trace_path.read_text())
    if trace.get("collection_gate", {}).get("blocked", False):
        if candidate_context is None:
            raise ValueError("curriculum preparation is blocked from collection pending pinned engine and bridge validation")
        validate_candidate_context(candidate_context, trace_path)
    entry = trace["entry"]
    family = trace_path.parents[2] / "families" / Path(entry["root"]).name
    xml_path = Path(trace.get("scene_xml_path", family / "model.xml"))
    if digest(xml_path) != entry["files_sha256"]["model.xml"]:
        raise ValueError("seed scene checksum mismatch")
    assets = Path(trace.get("robot_assets_root", trace_path.parents[4] / "assets/robot-model/assets"))
    target_name = trace["parent_task_id"].split(":")[-2]
    identity = runtime_identity()
    run_key = {"seed_sha256": digest(trace_path), "native_sha256": identity["native_sha256"],
               "max_frames": max_frames, "settle_max_s": settle_max_s,
               "settle_window_s": settle_window_s, "task_kind": task_kind,
               "generator_sha256": digest(Path(__file__)), "max_wall_s": max_wall_s,
               "hold_extension_s": hold_extension_s,
               "candidate_context_sha256": (hashlib.sha256(canonical(candidate_context).encode()).hexdigest()
                                             if candidate_context else None)}
    episode_id = hashlib.sha256(canonical(run_key).encode()).hexdigest()[:24]
    folder = output / "episodes" / episode_id
    for completed in (folder, output / "preflight-rejections" / episode_id):
        if (completed / "qualification.json").exists():
            return json.loads((completed / "episode.json").read_text())
    # Incomplete attempts are preserved, never overwritten or silently trimmed.
    if folder.exists():
        raise ValueError(f"incomplete attempt retained: {folder}; start a new named run")
    folder.mkdir(parents=True, mode=0o755)
    event(output, "started", episode_id=episode_id, seed=str(trace_path), run_key=run_key)
    started = time.monotonic()
    world, names, _, dt = load(xml_path, assets, trace["rows"][0]["pre_qpos"])
    target = world.mapping()["body_ids"][names.index(target_name)]
    if candidate_context and bytes(world.save())[:10] != b"LEGOPHYS\x00\x04":
        raise ValueError("fresh experimental world does not use snapshot ABI 04")
    visual = camera_and_visuals(xml_path, assets, names)
    task_generation = trace.get("task_generation")
    if task_generation and task_generation.get("part_manifest"):
        manifest_path = Path(task_generation["part_manifest"])
        if digest(manifest_path) != task_generation["part_manifest_sha256"]:
            raise ValueError("task source catalog manifest hash mismatch")
        visual["assets"].append({"path": str(manifest_path), "sha256": digest(manifest_path),
                                 "role": "source_catalog_manifest"})
    for source_asset in (task_generation or {}).get("catalog_assets", []):
        for field in ("part_manifest", "rust_check", "receipt"):
            path = Path(source_asset[field])
            if digest(path) != source_asset[field+"_sha256"]:
                raise ValueError("candidate source catalog artifact hash mismatch")
            visual["assets"].append({"path": str(path), "sha256": digest(path), "role": "source_catalog_"+field})
    # The observer measures sampled motion INCLUDING correction movement, not KE.
    world.control(world.joints())
    world.configure_settlement(settle_window_s, .0001)
    settle_ticks = 0
    while settle_ticks < round(settle_max_s / dt) and time.monotonic()-started < max_wall_s:
        world.step(1)
        settle_ticks += 1
        if settle_ticks % max(1, round(.1/dt)) == 0 and world.settlement()["settled"]:
            break
    settlement = world.settlement()
    preflight = initial_preflight(world, target, settlement)
    if not preflight["passed"]:
        rejected = output / "preflight-rejections" / episode_id
        rejected.parent.mkdir(exist_ok=True, mode=0o755)
        folder.rename(rejected)
        folder = rejected
        event(output, "preflight_rejected", episode_id=episode_id, reasons=preflight["reasons"])
    snapshot = bytes(world.save())
    (folder / "initial.snapshot").write_bytes(snapshot)
    (folder / "initial.snapshot").chmod(0o644)
    identity.update({"source_commit": _source_commit(), "snapshot_abi_hex": snapshot[:10].hex(), "dt_s": dt})
    if candidate_context and snapshot[:10] != b"LEGOPHYS\x00\x04":
        raise ValueError("candidate runtime did not produce the required fresh snapshot ABI 04")
    episode = {"schema": SCHEMA, "episode_id": episode_id,
        "family_id": entry["scene_family_id"], "benchmark_only": True,
        "collection_mode": "experimental_candidate" if candidate_context else "benchmark",
        "production_ready": False, "candidate_context": candidate_context,
        "task": {"kind": task_kind, "target_body_name": target_name, "target_body_id": target,
                 "success_scope": "bilateral low-relative-motion approach/closure hold; not full-task success",
                 "grading_rule": "rust_demonstrations.Rules/v1"},
        "physics": identity, "mapping": world.mapping(),
        "scene": {"xml_path": str(xml_path), "xml_sha256": digest(xml_path), "assets": visual.pop("assets"),
                  "geometry_provenance": ("fresh seeded explicit catalog convex cells; sampled conversion only, not all-parts"
                    if task_generation else "historical catalog-import hulls; not newly native all-parts")},
        **visual, "initial_snapshot": {"path": "initial.snapshot", "sha256": digest(folder / "initial.snapshot")},
        "initial_state": capture_state(world), "settlement": settlement,
        "grading_evidence": "native-tick-v1", "initial_preflight": preflight,
        "collection_status": "collected" if preflight["passed"] else "preflight_rejected",
        "settlement_ticks": settle_ticks, "grading_rules": asdict(Rules()),
        "frames_path": "frames.jsonl", "qualification_path": "qualification.json",
        "controller": {"kind": trace.get("controller_kind", "scripted_absolute_joint_targets"),
                       "task_generation": trace.get("task_generation"), "seed_trace_path": str(trace_path),
                       "seed_sha256": digest(trace_path),
                       "seed_scope": trace.get("seed_scope", "initial task poses and commands ONLY; all dynamics newly Rust")},
        "collection_limits": run_key}
    write_new(folder / "episode.json", episode)
    rows = []
    ticks = round(1 / trace["fps"] / dt)
    if not math.isclose(ticks * dt * trace["fps"], 1., abs_tol=1e-9):
        raise ValueError("action rate is not an integer multiple of native dt")
    stop_reason = "script_complete"
    # Explicit, predetermined continuation is a new controller attempt, not a
    # relabel of the old trace. Its complete original prefix stays in the record.
    script = list(trace["rows"])
    script += [{"goal_radians": script[-1]["goal_radians"], "phase": "hold_extension"}
               for _ in range(math.ceil(hold_extension_s * trace["fps"]))]
    if not preflight["passed"]:
        script = []
        stop_reason = "preflight_rejected"
    with (folder / "frames.jsonl").open("x") as stream:
        for source in script:
            if len(rows) >= max_frames or time.monotonic()-started >= max_wall_s:
                stop_reason = "bounded_limit"
                break
            pre = capture_state(world)
            command = source["goal_radians"]
            world.control(command)
            max_depth = max_static = 0.
            tick_evidence = []
            for _ in range(ticks):
                world.step(1)
                diag = diagnostics(world, target)
                max_depth = max(max_depth, diag["max_overlap_m"])
                max_static = max(max_static, diag["max_static_overlap_m"])
                body_pose = world.poses()[names.index(target_name)]
                jaw_pose = world.arm_poses()[4]
                tick_evidence.append({"tick": world.tick, "target_body_id": target,
                    "relative_position_m": relative_position(body_pose, jaw_pose),
                    "relative_quaternion_wxyz": relative_quaternion(body_pose, jaw_pose),
                    "jaw_loads_n": diag["jaw_loads_n"], "target_z_m": body_pose[2],
                    "max_overlap_m": diag["max_overlap_m"], "max_static_overlap_m": diag["max_static_overlap_m"]})
            diag["tick_evidence"] = tick_evidence
            diag.update(all_native_ticks_checked=True, native_ticks_checked=ticks,
                        substep_max_overlap_m=max_depth, substep_max_static_overlap_m=max_static)
            row = {"index": len(rows), "phase": source["phase"], "dt_s": dt,
                   "pre": pre, "action": {"kind": "joint_position_target", "units": "radian",
                   "joint_targets_rad": command, "ticks": ticks},
                   "post": capture_state(world), "diagnostics": diag}
            validate_transition(row, episode["mapping"], rows[-1]["post"] if rows else None)
            rows.append(row)
            stream.write(canonical(row) + "\n")
            stream.flush()
    (folder / "frames.jsonl").chmod(0o644)
    qualification = grade_episode(episode, rows)
    qualification.update({"stop_reason": stop_reason, "wall_s": time.monotonic()-started,
                          "frames_sha256": digest(folder / "frames.jsonl"),
                          "episode_sha256": digest(folder / "episode.json")})
    write_new(folder / "qualification.json", qualification)
    event(output, "completed", episode_id=episode_id, physical_pass=qualification["physical_pass"],
          rejection_reasons=qualification["reasons"], frames=len(rows),
          qualification_sha256=digest(folder / "qualification.json"))
    return episode


def quarantine_episode(root: Path, episode_id: str, reason: str) -> Path:
    """Append an exclusion; never rewrite outcomes, snapshots or prior manifests."""
    if not reason.strip():
        raise ValueError("quarantine requires an evidence-based reason")
    matches = [path for path in (root / "episodes").glob("*/episode.json")
               if json.loads(path.read_text())["episode_id"] == episode_id]
    if len(matches) != 1:
        raise ValueError("quarantine requires one existing completed trajectory episode")
    episode_path = matches[0]
    record = {"schema": SCHEMA, "episode_id": episode_id, "reason": reason,
              "episode_sha256": digest(episode_path), "not_an_outcome_relabel": True}
    directory = root / "quarantine-events"
    directory.mkdir(exist_ok=True, mode=0o755)
    identifier = hashlib.sha256(canonical(record).encode()).hexdigest()[:20]
    path = directory / f"{identifier}.json"
    if not path.exists():
        write_new(path, record)
    return path


def summarize_run(root: Path, validation_fraction: float = .2, salt: str = "rust-v1") -> dict:
    episodes, qualifications, paths, artifacts = [], [], {}, {}
    incomplete = []
    folders = list((root / "episodes").glob("*")) + list((root / "preflight-rejections").glob("*"))
    for folder in sorted(folders):
        if not (folder / "qualification.json").exists():
            incomplete.append(folder.name)
            continue
        episode = json.loads((folder / "episode.json").read_text())
        recorded = json.loads((folder / "qualification.json").read_text())
        rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
        if digest(folder / "frames.jsonl") != recorded["frames_sha256"] or digest(folder / "episode.json") != recorded["episode_sha256"]:
            raise ValueError("completed episode artifact hash mismatch")
        recomputed = grade_episode(episode, rows)
        # Audit is append-only. A grader fix creates a new revision without
        # rewriting the original qualification or claiming unchanged results.
        recomputed["original_qualification_differs"] = (
            recomputed["reasons"] != recorded["reasons"] or
            recomputed["physical_pass"] != recorded["physical_pass"])
        episodes.append(episode)
        qualifications.append(recomputed)
        paths[episode["episode_id"]] = str((folder / "episode.json").relative_to(root))
        artifacts[episode["episode_id"]] = {}
        for name in ("episode.json", "frames.jsonl", "qualification.json", "initial.snapshot"):
            path = folder / name
            if path.exists():
                artifacts[episode["episode_id"]][name] = {
                    "path": str(path.relative_to(root)), "sha256": digest(path)}
    split = family_split(episodes, validation_fraction, salt)
    exclusions, quarantine_records = {}, []
    for path in sorted((root / "quarantine-events").glob("*.json")):
        record = json.loads(path.read_text())
        identifier = record["episode_id"]
        if identifier not in artifacts or artifacts[identifier]["episode.json"]["sha256"] != record["episode_sha256"]:
            raise ValueError("quarantine identity/hash mismatch")
        exclusions.setdefault(identifier, []).append(record["reason"])
        quarantine_records.append({"path": str(path.relative_to(root)), "sha256": digest(path)})
    reasons = Counter(reason for q in qualifications for reason in q["reasons"])
    # This is an explicit numerical benchmark subset, not admission. Physical
    # failures never become positive imitation labels through split membership.
    positive = {name: [] for name in split["episodes"]}
    failures = {name: [] for name in split["episodes"]}
    rejected_ids = []
    for episode, qualification in zip(episodes, qualifications, strict=True):
        identifier = episode["episode_id"]
        if identifier in exclusions:
            continue
        if episode.get("collection_status") == "preflight_rejected":
            rejected_ids.append(identifier)
            continue
        name = next(key for key, values in split["episodes"].items() if identifier in values)
        eligible = (qualification["physical_pass"] and not qualification["original_qualification_differs"]
                    and episode.get("grading_evidence") == "native-tick-v1")
        (positive if eligible else failures)[name].append(identifier)
    subset = {"schema": SCHEMA, "benchmark_only": True, "admitted": False,
              "audit_grader_sha256": digest(Path(__file__)),
              "positive_sft_candidates": positive, "failed_attempts_for_evaluation_recovery": failures,
              "preflight_rejected_not_usable_tasks": rejected_ids,
              "quarantined_episode_ids": sorted(exclusions), "exclusions": exclusions,
              "quarantine_records": quarantine_records,
              "success_scope": "numerically qualified approach/closure hold only, not unsupported lift/full task",
              "source_family_split": split, "paths": paths, "artifacts": artifacts}
    summary = {"schema": SCHEMA, "benchmark_only": True, "completed_episodes": len(episodes),
               "completed_attempts": len(episodes),
               "trajectory_episodes": len(episodes)-len(rejected_ids),
               "trajectory_failures": sum(not q["physical_pass"] for e, q in zip(episodes, qualifications, strict=True)
                                          if e.get("collection_status") != "preflight_rejected"),
               "incomplete_attempts": incomplete, "preflight_rejected_attempts": len(rejected_ids),
               "positive_sft_candidates": positive, "quarantined_attempts": len(exclusions),
               "quarantined_episode_ids": sorted(exclusions), "families": len({e["family_id"] for e in episodes}),
               "frames": sum(q["metrics"]["recorded_transitions"] for q in qualifications),
               "physical_pass": sum(q["physical_pass"] for q in qualifications),
               "physical_fail": sum(not q["physical_pass"] for q in qualifications),
               "rejection_counts": dict(reasons), "admitted_episodes": 0,
               "audit_grader_sha256": digest(Path(__file__)),
               "original_qualification_differences": sum(q["original_qualification_differs"] for q in qualifications),
               "episodes": [{"episode_id": e["episode_id"], "path": paths[e["episode_id"]]} for e in episodes],
               "split": split}
    # Each summary is a new revision; no canonical pointer and no destructive updates.
    revision = hashlib.sha256(canonical(summary).encode()).hexdigest()[:16]
    for filename, value in ((f"summary-{revision}.json", summary), (f"splits-{revision}.json", split),
                            (f"benchmark-subset-{revision}.json", subset)):
        if not (root / filename).exists():
            write_new(root / filename, value)
    return summary


def catalog_cell_vertices(shape: dict, *, allow_curved: bool = False):
    """Exact local support vertices for supported catalog cells; never fill a hole.

    allow_curved=False (default, pinned 0.4 path): ONLY convex_hull/box; any
    other kind raises, unchanged. allow_curved=True additionally returns
    CONSERVATIVE support vertices for cylinder/annular_tube: a circumscribed
    CURVED_SEGMENTS-gon prism at the outer radius, so derived bounds always
    contain the true solid (never inside it). These are bounds, not geometry.
    """
    import itertools
    import numpy as np
    if shape["kind"] == "convex_hull":
        vertices = np.asarray(shape["vertices_m"], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
            raise ValueError("invalid explicit catalog convex cell")
    elif shape["kind"] == "box":
        size = np.asarray(shape["half_extents_m"], dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("invalid catalog box half extents")
        vertices = np.asarray(list(itertools.product((-1., 1.), repeat=3)))*size
    elif allow_curved and shape["kind"] in ("cylinder", "annular_tube"):
        radius, half = _curved_cell_dimensions(shape)
        angles = np.linspace(0, 2*np.pi, CURVED_SEGMENTS, endpoint=False)
        ring = radius/np.cos(np.pi/CURVED_SEGMENTS)*np.stack([np.cos(angles), np.sin(angles)], 1)
        vertices = np.concatenate([np.c_[ring, np.full(len(ring), z)] for z in (-half, half)])
    else:
        raise ValueError(f"unsupported explicit catalog cell: {shape['kind']}")
    if not np.isfinite(vertices).all():
        raise ValueError("nonfinite catalog cell")
    return vertices


CURVED_SEGMENTS = 64


def _curved_cell_dimensions(shape: dict):
    """Validated (outer radius, half length) of a +Z cylinder/annular_tube cell."""
    import math
    if shape["kind"] == "cylinder":
        radius, half = float(shape["radius_m"]), float(shape["half_length_m"])
        inner = 0.0
    else:
        if shape.get("axis") != "+Z" or shape.get("end_clip_planes"):
            raise ValueError("unsupported annular_tube axis/clip planes")
        radius, inner, half = (float(shape[k]) for k in ("outer_radius_m", "inner_radius_m", "half_length_m"))
        if not 0 < inner < radius:
            raise ValueError("invalid annular_tube radii")
    if not all(math.isfinite(v) for v in (radius, half, inner)) or radius <= 0 or half <= 0:
        raise ValueError("invalid curved catalog cell dimensions")
    return radius, half


def annular_tube_appearance_mesh(shape: dict):
    """Closed CURVED_SEGMENTS-segment tube mesh (vertices, faces): APPEARANCE ONLY.

    Max chordal error outer_radius*(1-cos(pi/CURVED_SEGMENTS)) (~3.9 um at 3.2 mm).
    Never a contact surface: MuJoCo would convexify it and fill the bore.
    """
    import numpy as np
    outer, half = _curved_cell_dimensions(shape)
    inner = float(shape["inner_radius_m"])
    n = CURVED_SEGMENTS
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    vertices = np.concatenate([np.stack([r*np.cos(angles), r*np.sin(angles), np.full(n, z)], 1)
                               for r, z in ((outer, -half), (outer, half), (inner, -half), (inner, half))])
    o0, o1, i0, i1 = 0, n, 2*n, 3*n
    faces = []
    for i in range(n):
        j = (i+1) % n
        faces += [(o0+i, o0+j, o1+j), (o0+i, o1+j, o1+i),   # outer wall
                  (i0+i, i1+j, i0+j), (i0+i, i1+i, i1+j),   # inner (bore) wall
                  (o1+i, o1+j, i1+j), (o1+i, i1+j, i1+i),   # top annulus
                  (o0+i, i0+j, o0+j), (o0+i, i0+i, i0+j)]   # bottom annulus
    return vertices, np.asarray(faces, dtype=int)


def append_catalog_body(worldbody, asset, name: str, part: dict, xyz, wxyz, *,
                        native_contact: bool = False) -> None:
    """Emit catalog cells as MJCF geoms.

    native_contact=False (default, pinned 0.4 path): exact convex/box cells with
    visible shared render/contact roles (contype=conaffinity=1); curved cells are
    refused exactly as before. native_contact=True: the native Rust engine owns
    contact (typed catalog parts), so EVERY geom is contype=conaffinity=0
    (appearance/FK only) and curved cells are allowed: cylinder -> exact MuJoCo
    cylinder geom; annular_tube -> CURVED_SEGMENTS-segment appearance-only mesh.
    """
    def numbers(values):
        return " ".join(format(float(value), ".17g") for value in values)
    if type(native_contact) is not bool:
        raise ValueError("native_contact must be an explicit bool")
    body = ET.SubElement(worldbody, "body", name=name, pos=numbers(xyz), quat=numbers(wxyz))
    ET.SubElement(body, "freejoint", name=f"{name}_free")
    inertial = part["inertial"]
    ET.SubElement(body, "inertial", pos=numbers(inertial["center_of_mass_m"]),
                  quat=numbers(inertial["principal_axes_wxyz"]), mass=str(inertial["mass_kg"]),
                  diaginertia=numbers(inertial["diagonal_kg_m2"]))
    contact = "0" if native_contact else "1"
    for index, shape in enumerate(part["shapes"]):
        vertices = catalog_cell_vertices(shape, allow_curved=native_contact)
        geom_name = f"{name}__solid_{index}"
        attributes = dict(name=geom_name, pos=numbers(shape["pose"]["xyz"]),
            quat=numbers(shape["pose"]["quat"]), contype=contact, conaffinity=contact,
            friction=f"{part['material']['friction']} .005 .0001", rgba=".92 .35 .06 1", group="2")
        if shape["kind"] == "box":
            attributes.update(type="box", size=numbers(shape["half_extents_m"]))
        elif shape["kind"] == "cylinder":
            attributes.update(type="cylinder", size=numbers(_curved_cell_dimensions(shape)))
        elif shape["kind"] == "annular_tube":
            tube_vertices, faces = annular_tube_appearance_mesh(shape)
            ET.SubElement(asset, "mesh", name=geom_name, vertex=numbers(tube_vertices.ravel()),
                          face=" ".join(str(int(i)) for i in faces.ravel()))
            attributes.update(type="mesh", mesh=geom_name)
        else:
            ET.SubElement(asset, "mesh", name=geom_name, vertex=numbers(vertices.ravel()))
            attributes.update(type="mesh", mesh=geom_name)
        ET.SubElement(body, "geom", **attributes)


def prepare_simple_task(template_xml: Path, part_path: Path, assets: Path, output: Path, seed: int) -> Path:
    """New independent single-part scene + geometry-aware FK/IK script, no physics.

    This is not a historical reset/command replay. Only the canonical robot and
    table skeleton are retained. The explicit supported catalog cells and mass
    properties become the one new object; Rust alone subsequently settles it.
    """
    import mujoco as mj
    import numpy as np
    from scipy.optimize import least_squares

    part = json.loads(part_path.read_text())
    rng = np.random.default_rng(seed)
    family_id = hashlib.sha256(canonical({"producer": "simple-catalog-grasp-v1", "seed": seed,
        "template_sha256": digest(template_xml), "part_sha256": digest(part_path)}).encode()).hexdigest()
    root = output / "families" / family_id
    root.mkdir(parents=True, exist_ok=False, mode=0o755)
    tree = ET.parse(template_xml)
    tree.find("compiler").set("meshdir", str(assets.resolve()))
    worldbody = tree.find("worldbody")
    # Remove *all* old pile states and task objects, not just their joints.
    for child in list(worldbody):
        if child.tag == "body" and (child.find("freejoint") is not None or
                child.find("joint[@type='free']") is not None):
            worldbody.remove(child)
    used_meshes = {geom.get("mesh") for geom in tree.findall(".//geom") if geom.get("mesh")}
    asset = tree.find("asset")
    for mesh in list(asset.findall("mesh")):
        name = mesh.get("name", Path(mesh.get("file", "")).stem)
        if name not in used_meshes:
            asset.remove(mesh)
    # All current converted pilot cells are explicit convex hulls. Refuse an
    # unsupported shape instead of approximating a hole with a whole-part hull.
    for shape in part["shapes"]:
        catalog_cell_vertices(shape)  # Explicit refusal, never a proxy fallback.
    def numbers(values):
        return " ".join(format(float(value), ".17g") for value in values)
    vertices = []
    for shape in part["shapes"]:
        q = shape["pose"]["quat"]
        rotation = np.empty(9); mj.mju_quat2Mat(rotation, np.array(q, dtype=float))
        vertices.extend((catalog_cell_vertices(shape) @ rotation.reshape(3, 3).T + shape["pose"]["xyz"]).tolist())
    vertices = np.array(vertices)
    low, high = vertices.min(0), vertices.max(0)
    xy = np.array([rng.uniform(.19, .23), rng.uniform(-.035, .035)])
    yaw = float(rng.uniform(-.4, .4))
    body_origin = np.r_[xy, -.003-low[2]+.004]
    append_catalog_body(worldbody, asset, "target_0", part, body_origin,
                        [math.cos(yaw/2), 0, 0, math.sin(yaw/2)])
    inertial = part["inertial"]
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    if model.njnt != 7 or model.nu != 6:
        raise ValueError("expected exactly six canonical hinges plus one free body")
    data = mj.MjData(model)
    gripper = model.body("gripper").id
    fixed_tips = [model.geom(name).id for name in ("fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3")]
    limits = model.jnt_range[:6].copy()
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    desired_rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                                 [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
    # Side-wall pinch below the stud: exact body bounds, no origin/half-height guess.
    grasp_z = -.003 + .5*(high[2]-low[2])
    radius = float(max(abs(low[0]), abs(high[0]), abs(low[1]), abs(high[1])))
    fixed_point = np.r_[xy, grasp_z] - (radius+.00075+.0002)*axis
    guess = np.array([0., -.3, .85, 1., yaw, 1.2])
    ik_reports = []
    def solve(point, opening, seed_q):
        def residual(arm):
            data.qpos[:6] = np.r_[arm, opening]
            mj.mj_kinematics(model, data); mj.mj_fwdPosition(model, data)
            actual = data.geom_xpos[fixed_tips].mean(0)
            rotation = data.xmat[gripper].reshape(3, 3)
            return np.r_[(actual-point)*100., (rotation-desired_rotation).ravel()]
        fit = least_squares(residual, seed_q[:5], bounds=(limits[:5, 0]+1e-5, limits[:5, 1]-1e-5), max_nfev=120)
        error = residual(fit.x)
        if not fit.success or np.linalg.norm(error[:3]) > .05 or np.linalg.norm(error[3:]) > .08:
            raise ValueError(f"simple-scene IK failed: position {np.linalg.norm(error[:3])/100:g} m")
        ik_reports.append({"position_error_m": float(np.linalg.norm(error[:3])/100),
                           "rotation_residual": float(np.linalg.norm(error[3:]))})
        return np.r_[fit.x, opening]
    from so101.robot_table_clearance import robot_table_clearance
    clearance_reports = []
    height_correction = 0.
    for planning_attempt in range(2):
        initial = solve(fixed_point + [0, 0, .035], 1.2, guess)
        q = initial.copy()
        rows = []
        # All waypoints and durations are predetermined before any dynamic outcome.
        for phase, lift, opening, steps in (("approach", .012, 1.2, 15),
                ("descend", 0., 1.2, 15), ("close", 0., -.15, 30),
                ("hold", 0., -.15, 15), ("test_lift", .03, -.15, 20),
                ("lift_hold", .03, -.15, 15)):
            destination = solve(fixed_point+[0, 0, lift], opening, q)
            start = q.copy()
            for tick in range(1, steps+1):
                goal = start+(destination-start)*tick/steps
                rows.append({"phase": phase, "goal_radians": goal.tolist()})
            q = destination
        minimum = math.inf
        limiting = None
        for index, row in enumerate(rows):
            data.qpos[:6] = row["goal_radians"]
            mj.mj_kinematics(model, data); mj.mj_fwdPosition(model, data)
            clearance = robot_table_clearance(model, data)
            if clearance["minimum_clearance_m"] < minimum:
                minimum = clearance["minimum_clearance_m"]
                limiting = {"index": index, "phase": row["phase"], **clearance}
        clearance_reports.append(limiting)
        if minimum >= .0005:
            break
        if planning_attempt:
            raise ValueError(f"planned arm geometry remains below safe table clearance: {minimum} m")
        # A geometric producer correction, NOT a relaxed overlap rule or a
        # runtime collision mask. Keep the same original independent family.
        height_correction = .001-minimum
        fixed_point[2] += height_correction
    data.qpos[:6] = initial
    initial_qpos = data.qpos.copy()
    initial_qpos[6:13] = np.r_[body_origin, math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    rows[0]["pre_qpos"] = initial_qpos.tolist()
    xml_path = root / "model.xml"
    with xml_path.open("x") as stream:
        stream.write(xml)
    xml_path.chmod(0o644)
    trace = {"kind": "fresh-seeded-simple-grasp-v1", "fps": 10,
        "controller_kind": "new_geometry_aware_approach_close_hold_testlift_IK",
        "seed_scope": "new independent catalog-cell placement and new FK/IK commands; no historical task trajectory",
        "robot_assets_root": str(assets.resolve()), "parent_task_id": f"{family_id}:target_0:grasp",
        "scene_family_id": family_id, "entry": {"root": str(root), "scene_family_id": family_id,
        "files_sha256": {"model.xml": digest(xml_path)}}, "rows": rows,
        "task_generation": {"producer": "simple-catalog-grasp-v1", "independent_seed": seed,
            "family_lineage": "independent single-body spawn; canonical template contributes robot/table ONLY",
            "template_xml": str(template_xml.resolve()), "template_sha256": digest(template_xml),
            "part_manifest": str(part_path.resolve()), "part_manifest_sha256": digest(part_path),
            "part_id": part["part_id"], "inertia_model": inertial["model"],
            "visual_collision_roles": {"representation": "shared exact catalog cells, not original CAD",
                "render_visible_group": 2, "collision_contype": 1, "collision_conaffinity": 1,
                "separate_whole_part_visual_hull": False},
            "body_bounds_m": [low.tolist(), high.tolist()], "spawn_origin_m": body_origin.tolist(),
            "spawn_yaw_rad": yaw, "fixed_tip_grasp_point_m": fixed_point.tolist(),
            "gripper_open_rad": 1.2, "gripper_close_rad": -.15, "ik_reports": ik_reports,
            "planner_version": "full-arm-table-clearance-v2", "geometry_height_correction_m": height_correction,
            "planned_clearance_reports": clearance_reports, "minimum_planned_clearance_m": minimum,
            "physics_settings": "unchanged canonical gains, dt, forces, friction; manifest part friction",
            "test_lift_m": .03, "success_scope": "hold only until unsupported-lift evidence validated"}}
    trace_dir = output / "full" / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True, mode=0o755)
    path = trace_dir / f"{family_id}.json"
    write_new(path, trace)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="small bounded Rust state/action attempts from task/command seeds")
    collect.add_argument("--seed-trace", type=Path, action="append", required=True)
    collect.add_argument("--output", type=Path, required=True, help="NEW versioned run directory")
    collect.add_argument("--max-episodes", type=int, default=3)
    collect.add_argument("--max-frames", type=int, default=120)
    collect.add_argument("--max-wall-s", type=float, default=90.)
    collect.add_argument("--settle-max-s", type=float, default=10.)
    collect.add_argument("--settle-window-s", type=float, default=1.)
    collect.add_argument("--hold-extension-s", type=float, default=0.,
                         help="explicit final-command continuation; original prefix and failures retained")
    collect.add_argument("--resume", action="store_true")
    prepare = sub.add_parser("prepare-simple", help="prepare two fresh independent catalog-cell grasp tasks using FK/IK only")
    prepare.add_argument("--template-xml", type=Path, required=True)
    prepare.add_argument("--catalog-part", type=Path, required=True)
    prepare.add_argument("--assets", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, action="append", required=True)
    audit = sub.add_parser("audit", help="independently regrade and create immutable split/summary revision")
    audit.add_argument("--output", type=Path, required=True)
    for command in (collect, audit):
        command.add_argument("--validation-fraction", type=float, default=.2)
        command.add_argument("--split-salt", default="rust-v1")
    args = parser.parse_args(argv)
    if args.command == "prepare-simple":
        if len(args.seed) > 2:
            parser.error("simple pilot is bounded to two independent seeds")
        print(json.dumps({"task_seeds": [str(prepare_simple_task(args.template_xml, args.catalog_part,
              args.assets, args.output, seed)) for seed in args.seed]}, indent=2))
        return 0
    if not 0 <= args.validation_fraction <= 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if args.command == "collect":
        limits = (args.max_episodes, args.max_frames, args.max_wall_s, args.settle_max_s, args.settle_window_s)
        if not all(math.isfinite(value) and value > 0 for value in limits):
            parser.error("collection limits must be finite and positive")
        if args.hold_extension_s < 0 or not math.isfinite(args.hold_extension_s):
            parser.error("--hold-extension-s must be finite and nonnegative")
        if args.output.exists() and not args.resume:
            parser.error("output exists; use --resume to preserve completed attempts")
        args.output.mkdir(parents=True, exist_ok=args.resume, mode=0o755)
        if not (args.output / "run.json").exists():
            write_new(args.output / "run.json", {"schema": SCHEMA, "created_unix": time.time(), "benchmark_only": True})
        for trace in args.seed_trace[:args.max_episodes]:
            try:
                collect_trace_seed(trace, args.output, max_frames=args.max_frames, max_wall_s=args.max_wall_s,
                                   settle_max_s=args.settle_max_s, settle_window_s=args.settle_window_s,
                                   hold_extension_s=args.hold_extension_s)
            except Exception as exc:
                event(args.output, "error", seed=str(trace), error=f"{type(exc).__name__}: {exc}")
                raise
    print(json.dumps(summarize_run(args.output, args.validation_fraction, args.split_salt), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
