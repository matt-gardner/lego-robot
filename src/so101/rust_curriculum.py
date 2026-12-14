"""Deterministic catalog-general curriculum PREPARATION, never production collection.

Geometry plus one upright drop is not a grasp strategy qualification. Every
candidate script remains blocked pending a validated pinned engine, bridge,
measured Rust settlement and independent per-tick grading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from so101.rust_demonstrations import (append_catalog_body, canonical, catalog_cell_vertices,
    digest, family_split, prepare_simple_task, write_new, Rules)

SCHEMA = "rust-curriculum-preparation-v1"


def load_checked_index(path: Path, expected_sha256: str) -> dict:
    if digest(path) != expected_sha256:
        raise ValueError("catalog scoped index hash mismatch")
    index = json.loads(path.read_text())
    release = Path(index["source_release"])
    if digest(release/"coverage.json") != index["coverage_sha256"]:
        raise ValueError("catalog coverage hash mismatch")
    parts = {}
    for entry in index["parts"]:
        for field in ("part_manifest", "rust_check", "receipt"):
            if digest(Path(entry[field])) != entry[field+"_sha256"]:
                raise ValueError(f"catalog {field} hash mismatch: {entry['part_id']}")
        part = json.loads(Path(entry["part_manifest"]).read_text())
        receipt = json.loads(Path(entry["receipt"]).read_text())
        check = json.loads(Path(entry["rust_check"]).read_text())
        if (entry["geometry_faithfulness"] != "passed_sampled" or
                entry["physical_qualification"] != "low_energy_upright_drop_passed" or
                check["part_manifest_sha256"] != entry["part_manifest_sha256"] or
                check["drop_status"] != "passed" or not check["finite"] or not check["settled"] or
                check["engine_version"] != index["engine_version"] or
                part["validation"]["geometry"]["status"] != "passed_sampled" or
                receipt["asset_sha256"] != entry["part_manifest_sha256"]):
            raise ValueError(f"not a checked geometry/drop candidate: {entry['part_id']}")
        if part["part_id"] != entry["part_id"] or part["units"] != {"length": "m", "mass": "kg", "inertia": "kg*m^2"}:
            raise ValueError("catalog identity or SI unit mismatch")
        for shape in part["shapes"]:
            catalog_cell_vertices(shape)
        parts[entry["part_id"]] = {"index_entry": entry, "part": part}
    if len(parts) != index["count"]:
        raise ValueError("catalog index population mismatch")
    return {"path": str(path.resolve()), "sha256": expected_sha256, "index": index, "parts": parts}


def transformed_bounds(part: dict, xyz=(0., 0., 0.), wxyz=(1., 0., 0., 0.)) -> np.ndarray:
    """Compose body @ cell local transforms exactly once, including noncentered origins."""
    import mujoco as mj
    vertices = []
    for cell in part["shapes"]:
        rotation = np.empty(9); mj.mju_quat2Mat(rotation, np.asarray(cell["pose"]["quat"], dtype=float))
        vertices.extend((catalog_cell_vertices(cell) @ rotation.reshape(3, 3).T+cell["pose"]["xyz"]).tolist())
    rotation = np.empty(9); mj.mju_quat2Mat(rotation, np.asarray(wxyz, dtype=float))
    world = np.asarray(vertices) @ rotation.reshape(3, 3).T+xyz
    return np.array([world.min(0), world.max(0)])


def strategy_contract(entry: dict, part: dict) -> dict:
    bounds = transformed_bounds(part)
    span = bounds[1]-bounds[0]
    # Geometry-only experiment template, NEVER interpreted as proven graspability.
    candidate = (entry["family"] in ("brick", "round") and .008 <= span[2] <= .025
                 and max(span[:2]) <= .020)
    return {"catalog_grasp_strategy": entry["grasp_strategy"],
        "status": "unvalidated_geometry_candidate" if candidate else "unsupported_missing_grasp_strategy",
        "candidate_template": "upright_side_pinch_fixed_tip_IK" if candidate else None,
        "physical_strategy_qualified": False,
        "reason": ("upright bounds fit the experimental side-pinch template; no general grasp proof" if candidate else
                   "no verified strategy for thin/large/nonprismatic/holey geometry; no fallback"),
        "bounds_m": bounds.tolist()}


def lineage(seed: int, template_sha256: str) -> str:
    # Deliberately excludes target, stage, controller and catalog release. Every
    # sibling/extension of one independently seeded scene stays in one split.
    return hashlib.sha256(canonical({"lineage": "independent-curriculum-layout-v1",
        "independent_seed": seed, "robot_template_sha256": template_sha256}).encode()).hexdigest()


def separate_xy(a: np.ndarray, b: np.ndarray, margin_m=.008) -> bool:
    return bool(any(a[1, axis]+margin_m <= b[0, axis] or b[1, axis]+margin_m <= a[0, axis]
                    for axis in (0, 1)))


def fk_preflight(model, qpos, rows, object_names: list[str], target_name="target_0") -> dict:
    """All planned waypoints, full robot/table, self and distractor contacts.

    This is geometric planning at a declared upright support-plane reference,
    NOT a fabricated settled state or a forecast of successful grasp dynamics.
    """
    import mujoco as mj
    from so101.robot_table_clearance import robot_table_clearance, robot_body_ids
    data = mj.MjData(model); data.qpos[:] = qpos
    robot = robot_body_ids(model)
    obstacles = {model.body(name).id for name in object_names if name != target_name}
    target = model.body(target_name).id
    minimum_table = float("inf")
    worst_self = worst_distractor = worst_nonjaw_target = intended_jaw_overlap = 0.
    for row in rows:
        data.qpos[:6] = row["goal_radians"]
        mj.mj_forward(model, data)  # Contact/FK decode only, no integration.
        minimum_table = min(minimum_table, robot_table_clearance(model, data)["minimum_clearance_m"])
        for contact in data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            ba, bb = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
            depth = max(0., -float(contact.dist))
            if ba in robot and bb in robot:
                worst_self = max(worst_self, depth)
            if (ba in robot and bb in obstacles) or (bb in robot and ba in obstacles):
                worst_distractor = max(worst_distractor, depth)
            if (ba in robot and bb == target) or (bb in robot and ba == target):
                arm_body = ba if ba in robot else bb
                if model.body(arm_body).name in ("gripper", "moving_jaw_so101_v1"):
                    intended_jaw_overlap = max(intended_jaw_overlap, depth)
                else:
                    worst_nonjaw_target = max(worst_nonjaw_target, depth)
    reasons = []
    if minimum_table < .0005:
        reasons.append("planned_full_arm_table_clearance_below_0.5mm")
    if worst_self > 1e-6:
        reasons.append("planned_arm_self_overlap")
    if worst_distractor > 1e-6:
        reasons.append("planned_arm_distractor_overlap")
    if worst_nonjaw_target > 1e-6:
        reasons.append("planned_nonjaw_arm_target_overlap")
    return {"passed": not reasons, "reasons": reasons, "waypoints_checked": len(rows),
        "minimum_full_arm_table_clearance_m": minimum_table, "maximum_arm_self_overlap_m": worst_self,
        "maximum_arm_distractor_overlap_m": worst_distractor, "maximum_nonjaw_arm_target_overlap_m": worst_nonjaw_target,
        "planned_jaw_target_overlap_m": intended_jaw_overlap,
        "jaw_target_scope": "expected commanded closure overlap is NOT a held contact/force prediction",
        "reference_state": "upright body bounds rest geometrically on support plane; not a measured Rust settlement",
        "query_scope": "MuJoCo FK/current enabled-contact geometry; Rust per-tick grading still required"}


def prepare_family(catalog: dict, template: Path, assets: Path, output: Path, seed: int,
                   target_id: str, distractors: list[str], counts=(1, 3)) -> list[dict]:
    import mujoco as mj
    target = catalog["parts"].get(target_id)
    if target is None:
        raise ValueError(f"target is not in the exact checked catalog: {target_id}")
    strategy = strategy_contract(target["index_entry"], target["part"])
    family = lineage(seed, digest(template))
    if strategy["status"] != "unvalidated_geometry_candidate":
        return [{"family_id": family, "target_part_id": target_id, "status": "unsupported",
                 "strategy": strategy, "collection_ready": False}]
    if not counts or any(count not in (1, 2, 3) for count in counts) or (max(counts) > 1 and not distractors):
        raise ValueError("curriculum preparation bounded to one through three objects")
    # Reuse the generic exact-cell FK/IK planner, not historical task commands.
    with tempfile.TemporaryDirectory(prefix="rust-curriculum-fk-") as temporary:
        base_trace_path = prepare_simple_task(template, Path(target["index_entry"]["part_manifest"]),
                                              assets, Path(temporary), seed)
        base = json.loads(base_trace_path.read_text())
        base_xml = (Path(base["entry"]["root"])/"model.xml").read_text()
    root = ET.fromstring(base_xml)
    target_body = root.find(".//body[@name='target_0']")
    target_xyz = np.fromstring(target_body.get("pos"), sep=" ")
    target_quat = np.fromstring(target_body.get("quat"), sep=" ")
    layout = [{"instance_id": "target_0", "part_id": target_id, "xyz_m": target_xyz.tolist(),
               "wxyz": target_quat.tolist(), "world_bounds_m": transformed_bounds(target["part"], target_xyz, target_quat).tolist()}]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9137]))
    # Generate the complete layout once. Stage prefixes inherit the same lineage.
    for index in range(1, max(counts)):
        part_id = distractors[(index-1) % len(distractors)]
        if part_id not in catalog["parts"]:
            raise ValueError(f"distractor not in checked catalog: {part_id}")
        part = catalog["parts"][part_id]["part"]
        for attempt in range(64):
            yaw = rng.uniform(-np.pi, np.pi)
            quat = [float(np.cos(yaw/2)), 0., 0., float(np.sin(yaw/2))]
            local = transformed_bounds(part, wxyz=quat)
            xyz = [float(rng.uniform(.16, .32)), float(rng.uniform(-.10, .10)), -.003-local[0, 2]+.004]
            bounds = transformed_bounds(part, xyz, quat)
            if all(separate_xy(bounds, np.array(item["world_bounds_m"])) for item in layout):
                break
        else:
            return [{"family_id": family, "target_part_id": target_id, "status": "unsupported_layout",
                     "reason": "bounded constructive placement could not separate object AABBs", "collection_ready": False}]
        layout.append({"instance_id": f"distractor_{index}", "part_id": part_id, "xyz_m": xyz,
                       "wxyz": quat, "world_bounds_m": bounds.tolist()})
    results = []
    for count in counts:
        stage = f"objects-{count}"
        directory = output/"families"/family/stage
        directory.mkdir(parents=True, exist_ok=False, mode=0o755)
        scene = ET.fromstring(base_xml)
        for item in layout[1:count]:
            append_catalog_body(scene.find("worldbody"), scene.find("asset"), item["instance_id"],
                                catalog["parts"][item["part_id"]]["part"], item["xyz_m"], item["wxyz"])
        xml = ET.tostring(scene, encoding="unicode")
        model = mj.MjModel.from_xml_string(xml)
        qpos = model.qpos0.copy(); qpos[:6] = base["rows"][0]["pre_qpos"][:6]
        for item in layout[:count]:
            body = model.body(item["instance_id"]).id
            adr = int(model.jnt_qposadr[model.body_jntadr[body]])
            qpos[adr:adr+7] = item["xyz_m"]+item["wxyz"]
        reference = qpos.copy()
        for item in layout[:count]:
            body = model.body(item["instance_id"]).id
            reference[int(model.jnt_qposadr[model.body_jntadr[body]])+2] -= .004
        preflight = fk_preflight(model, reference, base["rows"], [x["instance_id"] for x in layout[:count]])
        xml_path = directory/"model.xml"
        with xml_path.open("x") as stream:
            stream.write(xml)
        xml_path.chmod(0o644)
        from so101.rust_wrist_labels import calibration
        recipe = {"schema": SCHEMA, "status": "prepared_geometry_candidate" if preflight["passed"] else "preflight_rejected",
            "episode_id": f"{family}:{stage}:{target_id}", "family_id": family,
            "lineage": {"independent_seed": seed, "same_family_for_all_stages_targets_retries": True},
            "target_part_id": target_id, "target_instance_id": "target_0", "stage": stage, "objects": layout[:count],
            "strategy": strategy, "catalog_scoped_index": {"path": catalog["path"], "sha256": catalog["sha256"]},
            "assets": [catalog["parts"][item["part_id"]]["index_entry"] for item in layout[:count]],
            "scene": {"path": str(xml_path.resolve()), "sha256": digest(xml_path), "template_sha256": digest(template)},
            "camera_contract": calibration(model), "visual_collision_roles": base["task_generation"]["visual_collision_roles"],
            "initial_qpos": qpos.tolist(), "initial_gap_m": .004, "fk_preflight": preflight,
            "script": {"joint_targets_rad": [row["goal_radians"] for row in base["rows"]],
                       "phases": [row["phase"] for row in base["rows"]], "fps": 10,
                       "native_dt_s": float(model.opt.timestep), "action_units": "absolute radians"},
            "physical_grading_rules": Rules().__dict__, "physical_qualification": "not_run",
            "required_state_tape_schema": "rust-demonstrations-v1",
            "required_visual_label_schema": "rust-demonstrations-wrist-labels-v1",
            "required_settlement": {"criterion": "path", "window_s": 1., "max_motion_m": .0001,
                                    "population": "all bodies and arm links"},
            "fk_compiler": {"name": "MuJoCo", "version": mj.__version__, "dynamics_advanced": False},
            "collection_ready": False, "collection_gate": {"blocked": True,
                "reasons": ["validated_version_pinned_engine_required", "actual_wrist_training_bridge_proof_required",
                    "measured_Rust_settlement_and_per_tick_grading_required", "candidate_grasp_strategy_unqualified"]},
            "catalog_runtime_scope": "0.3 one-part upright drop only; no automatic 0.4 or mixed-scene qualification",
            "benchmark_only": True, "admitted": False}
        write_new(directory/"recipe.json", recipe)
        results.append(recipe)
    return results


def prepare(catalog_path: Path, expected_sha: str, template: Path, assets: Path, output: Path,
            seeds: list[int], targets: list[str], distractors: list[str]) -> dict:
    if not seeds or len(seeds) > 2 or any(seed < 0 for seed in seeds) or not targets or not distractors:
        raise ValueError("bounded preparation needs 1-2 independent seeds, targets and distractors")
    catalog = load_checked_index(catalog_path, expected_sha)
    output.mkdir(parents=True, exist_ok=False, mode=0o755)
    recipes = []
    for index, seed in enumerate(seeds):
        recipes.extend(prepare_family(catalog, template, assets, output, seed, targets[index % len(targets)], distractors))
    split_items = [r for r in recipes if "episode_id" in r]
    split = family_split(split_items)
    split["population"] = "prepared recipes only (not collected episodes), including geometric rejection; no admission"
    records = []
    for recipe in recipes:
        record = {key: recipe[key] for key in ("family_id", "status", "target_part_id")}
        record["stage"] = recipe.get("stage")
        if recipe.get("stage"):
            path = output/"families"/recipe["family_id"]/recipe["stage"]/"recipe.json"
            record.update(path=str(path.relative_to(output)), sha256=digest(path), scene=recipe["scene"])
        else:
            record["unsupported_reason"] = recipe.get("reason", recipe.get("strategy"))
        records.append(record)
    result = {"schema": SCHEMA, "producer_sha256": digest(Path(__file__)),
        "implementation_sha256": {name: digest(Path(__file__).with_name(name)) for name in
            ("rust_curriculum.py", "rust_demonstrations.py", "rust_wrist_labels.py", "robot_table_clearance.py")},
        "catalog_index_sha256": expected_sha,
        "catalog_geometry_drop_candidates": len(catalog["parts"]),
        "strategy_inventory": {pid: strategy_contract(item["index_entry"], item["part"]) for pid, item in catalog["parts"].items()},
        "recipes": records, "family_split": split, "collection_ready": False, "physics_rollouts": 0,
        "qualified_episodes": 0, "admitted": False}
    write_new(output/"manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog-index", "template-xml", "assets", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--target", action="append", required=True)
    parser.add_argument("--distractor", action="append", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.catalog_index, args.expected_index_sha256, args.template_xml,
          args.assets, args.output, args.seed, args.target, args.distractor), indent=2))


if __name__ == "__main__":
    main()
