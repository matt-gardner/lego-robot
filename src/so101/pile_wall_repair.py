"""Repair pile models whose VIEW walls were moved after compile without a BVH refit.

Older pile generators moved the worldbody wall geoms through ``geom_pos`` after
compilation, leaving the world-body BVH at the compile-time pose, so the robot
never collided with the walls. Refitting only ``bvh_aabb`` leaves every other
compiled byte (and so the settled integration state) unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np

from so101.cloud_checkpoint import atomic_json
from so101.lego_scene import runtime_model_sha256

WALL_PREFIX = "pile_view_obstruction_"


def world_bvh_is_stale(model: mujoco.MjModel) -> bool:
    start = int(model.body_bvhadr[0])
    for node in range(start, start + int(model.body_bvhnum[0])):
        geom = int(model.bvh_nodeid[node])
        if (geom >= 0 and model.geom_bodyid[geom] == 0
                and (model.geom(geom).name or "").startswith(WALL_PREFIX)):
            expected = _geom_box(model, geom)
            if not np.allclose(model.bvh_aabb[node], expected, atol=1e-9):
                return True
    return False


def _geom_box(model: mujoco.MjModel, geom: int) -> np.ndarray:
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    rotation = rotation.reshape(3, 3)
    center = model.geom_pos[geom] + rotation @ model.geom_aabb[geom][:3]
    return np.r_[center, np.abs(rotation) @ model.geom_aabb[geom][3:]]


def refit_world_bvh(model: mujoco.MjModel) -> int:
    """Refit world-body BVH leaves to current geom poses, then internal nodes bottom-up."""
    start, count = int(model.body_bvhadr[0]), int(model.body_bvhnum[0])
    before = model.bvh_aabb[start:start + count].copy()
    nodes = sorted(range(start, start + count), key=lambda node: -int(model.bvh_depth[node]))
    for node in nodes:
        children = [start + int(child) for child in model.bvh_child[node] if child >= 0]
        if not children:
            geom = int(model.bvh_nodeid[node])
            if (model.geom(geom).name or "").startswith(WALL_PREFIX):
                model.bvh_aabb[node] = _geom_box(model, geom)
            continue
        boxes = model.bvh_aabb[children]
        lower = np.min(boxes[:, :3] - boxes[:, 3:], axis=0)
        upper = np.max(boxes[:, :3] + boxes[:, 3:], axis=0)
        model.bvh_aabb[node] = np.r_[(lower + upper) / 2, (upper - lower) / 2]
    return int((model.bvh_aabb[start:start + count] != before).any(axis=1).sum())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repair_pile(source: Path, destination: Path) -> dict:
    model = mujoco.MjModel.from_binary_path(str(source / "model.mjb"))
    original = mujoco.MjModel.from_binary_path(str(source / "model.mjb"))
    if not world_bvh_is_stale(model):
        raise ValueError(f"World BVH is not stale: {source}")
    changed = refit_world_bvh(model)
    if world_bvh_is_stale(model):
        raise ValueError(f"Refit left a stale world BVH: {source}")
    for name in dir(model):
        value = getattr(model, name)
        if (name != "bvh_aabb" and isinstance(value, np.ndarray)
                and not np.array_equal(value, getattr(original, name), equal_nan=True)):
            raise ValueError(f"Refit changed {name}")
    state = json.loads((source / "integration_state.json").read_text())
    if runtime_model_sha256(model) != state["runtime_model_sha256"]:
        raise ValueError("Refit changed runtime physics")
    specification = mujoco.mjtState.mjSTATE_INTEGRATION
    datas = []
    for candidate in (original, model):
        data = mujoco.MjData(candidate)
        mujoco.mj_setState(candidate, data, np.asarray(state["integration_state"]), specification)
        mujoco.mj_forward(candidate, data)
        datas.append(data)
    if not (np.array_equal(datas[0].qacc, datas[1].qacc) and datas[0].ncon == datas[1].ncon):
        raise ValueError("Refit changed the settled scene's contacts")
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("assistance"))
    mujoco.mj_saveModel(model, str(destination / "model.mjb"), None)
    receipt = {
        "kind": "pile-view-wall-bvh-refit-v1",
        "source": str(source), "changed_bvh_nodes": changed,
        "source_model_sha256": sha256(source / "model.mjb"),
        "model_sha256": sha256(destination / "model.mjb"),
        "unchanged": "All compiled arrays except world-body bvh_aabb; model.xml, "
                     "integration_state.json, tasks and renders are copied unchanged",
        "omitted": "assistance/ (generated without robot-obstacle penetration checks)",
        "settled_contacts": int(datas[1].ncon),
        "repair_source_sha256": sha256(Path(__file__)),
    }
    atomic_json(destination / "wall_bvh_repair.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--piles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"repaired": [], "skipped_not_stale": []}
    for source in sorted(args.piles.glob("pile_*")):
        destination = args.output / source.name
        if destination.exists():
            report["repaired"].append(source.name)
            continue
        model = mujoco.MjModel.from_binary_path(str(source / "model.mjb"))
        if not world_bvh_is_stale(model):
            report["skipped_not_stale"].append(source.name)
            continue
        receipt = repair_pile(source, destination)
        report["repaired"].append(source.name)
        print(source.name, receipt["changed_bvh_nodes"], flush=True)
    atomic_json(args.output / "repair_report.json", report)
    print(json.dumps({key: len(value) for key, value in report.items()}))


if __name__ == "__main__":
    main()
