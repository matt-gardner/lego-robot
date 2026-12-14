"""Generate compact native pile setups and many tasks, never policy difficulty scores."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import threading
import time
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from so101.catalog_sim import CatalogSimulation
from so101.cloud_checkpoint import atomic_json
from so101.curriculum_workers import memory_state
from so101.lego_curriculum import load_catalog, prepare_scene
from so101.lego_parts_catalog import catalog_read_lock
from so101.lego_scene import RGBA, capture_scene_state, settle_data
from so101.pile_task_runtime import GRADER_VERSION, create_simulation, load_problem
from so101.robot_sim import MODEL_ROOT, TABLE_Z
from so101.settled_piles import support_graph


LOGGER = logging.getLogger(__name__)
MINIMUM_FREE_BYTES = 10 * 1024**3
MAXIMUM_POOL_BYTES = 4 * 1024**3


def scheduled_pile(sequence: int, *, airborne: bool = False) -> tuple[int, str]:
    counts = (48, 64, 80, 100) if airborne else (3, 12, 5, 16, 8, 24, 3, 32, 5, 48, 8, 64)
    count = counts[sequence % len(counts)]
    mode = ("monochrome", "few", "many")[
        (sequence % len(counts) + sequence // len(counts)) % 3]
    return count, mode


def attempt_resource_limits(count: int, full_catalog: bool = False) -> tuple[int, int, int]:
    if not 2 <= count <= 128:
        raise ValueError("Unsupported piece count for attempt budget")
    # Mixed-family parts carry more collision geoms and settle longer than compact basics.
    cpu_seconds = max(58, (18 if full_catalog else 8) * count)
    return cpu_seconds, cpu_seconds + 1, max(120, 2 * cpu_seconds)


OBSTACLE_KINDS = ("wall", "corner", "step", "ramp")


def _box(center_xy, yaw: float, half_size, *, tilt: float = 0., kind: str) -> dict:
    hx, hy, hz = half_size
    z = hx * np.sin(tilt) + hz * np.cos(tilt) if tilt else hz
    rotation = np.empty(4)
    mujoco.mju_euler2Quat(rotation, np.array([0., -tilt, yaw]), "XYZ")
    return {"kind": kind, "position_relative_to_scene_m": [float(center_xy[0]), float(center_xy[1]), float(z)],
            "half_size_m": [float(hx), float(hy), float(hz)], "quaternion": rotation.tolist()}


def sample_obstacles(seed: int, sequence: int, count: int) -> list[dict]:
    """Static boxes overlapping the drop region so the pile settles against or onto them."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, sequence, 202]))
    half_width = max(.012, .04*np.sqrt(count/48))
    kind = OBSTACLE_KINDS[int(rng.integers(len(OBSTACLE_KINDS)))]
    yaw = float(rng.uniform(0., 2*np.pi))
    outward = np.array([np.cos(yaw), np.sin(yaw)])
    if kind in ("wall", "corner"):
        walls = [yaw] if kind == "wall" else [yaw, yaw + np.pi/2]
        return [_box(np.array([np.cos(angle), np.sin(angle)]) * half_width * rng.uniform(.5, .9),
                     angle, (.004, 1.6*half_width, .015), kind=kind) for angle in walls]
    if kind == "step":
        return [_box(outward * half_width * rng.uniform(.5, .8), yaw,
                     (.6*half_width, 1.4*half_width, .006), kind=kind)]
    return [_box(outward * half_width * rng.uniform(.4, .6), yaw,
                 (.8*half_width, 1.4*half_width, .003), tilt=float(np.radians(rng.uniform(10., 20.))),
                 kind=kind)]


def obstacle_bounds(obstacle: dict, origin) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, np.asarray(obstacle["quaternion"]))
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    points = (corners * obstacle["half_size_m"]) @ matrix.reshape(3, 3).T
    points += np.asarray(origin) + obstacle["position_relative_to_scene_m"]
    return points.min(axis=0), points.max(axis=0)


def resource_check(root: Path, maximum_pool_bytes: int | None = MAXIMUM_POOL_BYTES) -> None:
    stats = os.statvfs(root)
    if stats.f_bavail * stats.f_frsize < MINIMUM_FREE_BYTES:
        raise BlockingIOError("Pile generation requires 10GiB available")
    memory = memory_state()
    if memory["available_bytes"] < 2 * 1024**3:
        raise BlockingIOError(f"Pile generation memory admission paused: {memory}")
    if maximum_pool_bytes is not None:
        used = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
        if used + 512 * 1024**2 > maximum_pool_bytes:
            raise BlockingIOError("Pile pool budget reached; preserving existing problems")


def propose_pile(catalog, seed: int, sequence: int, count: int, color_mode: str,
                 *, airborne: bool = False, full_catalog: bool = False) -> dict:
    if not 2 <= count <= 128 or color_mode not in ("monochrome", "few", "many"):
        raise ValueError("Unsupported piece count or color mode")
    if airborne and count >= 24 and not full_catalog:
        basic = tuple(part for part in catalog.parts
                      if part.family in {"brick", "plate", "tile", "slope"})
        if not basic:
            raise ValueError("Large airborne curriculum has no basic LEGO parts")
        if count >= 48:
            basic = tuple(part for part in basic if max(part.dimensions_m) <= .020)
            if not basic:
                raise ValueError("High-count airborne curriculum has no compact basic LEGO parts")
        catalog = replace(catalog, parts=basic)
    rng = np.random.default_rng(np.random.SeedSequence([seed, sequence]))
    selected = rng.choice(len(catalog.parts), size=min(count, len(catalog.parts)), replace=False)
    subset = replace(catalog, parts=tuple(catalog.parts[int(index)] for index in selected))
    plan = prepare_scene(subset, seed=seed, sequence=sequence,
                         category="pile", task="view", object_count=count)
    palette = list(RGBA)
    rng.shuffle(palette)
    palette = palette[:1 if color_mode == "monochrome" else 2 if color_mode == "few" else len(palette)]
    for index, obj in enumerate(plan["objects"]):
        obj["color"] = palette[int(rng.integers(len(palette)))]
        obj["pile_drop_xy_relative_m"] = (
            np.asarray(obj["position_relative_to_scene_m"][:2]) * .35
        ).tolist()
        obj["position_relative_to_scene_m"] = [10. + index, 0., 1.]
    plan["generator"] = "native-pile-tasks-v1"
    plan["drop_strategy"] = "sequential-low-clearance-v1"
    if airborne:
        plan["sampling_profile"] = (
            "all-eligible-families-v1" if full_catalog or count < 24 else
            "compact-basic-parts-for-high-count-v1" if count >= 48 else
            "basic-families-for-large-piles-v1")
    plan["color_mode"] = color_mode
    plan["destinations"] = [
        {"destination_id": "destination_0", "position_relative_to_scene_m": [0., -.14, .00002]},
        {"destination_id": "destination_1", "position_relative_to_scene_m": [0., .14, .00002]},
    ]
    plan["scene_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    plan["pair_id"] = plan["scene_id"]
    plan["commands"] = []
    return plan


def drop_pieces_sequentially(sim) -> None:
    objects = sim.plan["objects"]
    slots = []
    for index, obj in enumerate(objects):
        body = sim.model.body(obj["instance_id"]).id
        joint = int(sim.model.body_jntadr[body])
        qadr = int(sim.model.jnt_qposadr[joint])
        dadr = int(sim.model.jnt_dofadr[joint])
        slots.append((body, qadr, dadr, float(sim.model.body_gravcomp[body])))
        sim.model.body_gravcomp[body] = 1.
        sim.data.qpos[qadr:qadr + 3] = [10. + index, 0., 1.]
        sim.data.qvel[dadr:dadr + 6] = 0.
    active = []
    try:
        for obj, (body, qadr, dadr, gravity) in zip(objects, slots):
            mujoco.mj_forward(sim.model, sim.data)
            active_bodies = [sim.model.body(item["instance_id"]).id for item in active]
            geoms = np.flatnonzero(np.isin(sim.model.geom_bodyid, active_bodies))
            top = TABLE_Z
            if len(geoms):
                bounds = sim.model.geom_aabb[geoms]
                vertical = sim.data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :]
                top = max(top, float(np.max(
                    sim.data.geom_xpos[geoms, 2]
                    + np.sum(vertical * bounds[:, :3], axis=1)
                    + np.sum(np.abs(vertical) * bounds[:, 3:], axis=1)
                )))
            part = sim.part_metadata[obj["part_id"]]
            lower = (part.vertical_bounds_m or (-part.dimensions_m[2] / 2, 0.))[0]
            relative = obj.get("pile_drop_xy_relative_m", obj["position_relative_to_scene_m"])
            sim.data.qpos[qadr:qadr + 3] = [
                sim.scene_origin[0] + relative[0],
                sim.scene_origin[1] + relative[1], top - lower + .0001,
            ]
            sim.data.qvel[dadr:dadr + 6] = 0.
            sim.model.body_gravcomp[body] = gravity
            active.append(obj)
            settle_data(
                sim.model, sim.data, sim.xml, {**sim.plan, "objects": list(active)},
                contact_solver="pyramidal-v1", stationarity_metric="surface-speed-v2",
            )
    finally:
        for body, _, _, gravity in slots:
            sim.model.body_gravcomp[body] = gravity


def drop_pieces_airborne(sim, *, replay_events: list[dict] | None = None) -> None:
    """Insert airborne batches while preserving every existing integration-state field."""
    tree = ET.fromstring(sim.xml)
    option = tree.find("option")
    if option is None:
        option = ET.SubElement(tree, "option")
    option.attrib.update({
        "timestep": ".001", "cone": "elliptic", "solver": "Newton",
        "iterations": "100", "ls_iterations": "50", "impratio": "1",
        "tolerance": "1e-8", "ccd_tolerance": "1e-6", "noslip_iterations": "10",
    })
    objects = sim.plan["objects"]
    world = tree.find("worldbody")
    if world is None:
        raise ValueError("Airborne scene lacks worldbody")
    donors = [world.find(f"body[@name='{obj['instance_id']}']") for obj in objects]
    if any(body is None for body in donors):
        raise ValueError("Airborne object is absent from worldbody")
    contact = tree.find("contact")
    if contact is None:
        contact = ET.SubElement(tree, "contact")
    original_contacts = list(contact)
    # Piece-piece contacts at solref .002 (2x the 1 ms timestep) chatter indefinitely
    # when parts wedge; .005 with a 1 mm impedance transition settles them.
    for body in donors:
        for geom in body.findall("geom"):
            if geom.get("group") == "3":
                geom.set("solref", ".005 1")
                geom.set("solimp", ".9 .95 .001 .5 2")
    table = world.find("geom[@name='table']")
    if table is not None:
        friction = np.fromstring(table.get("friction", ".7 .005 .0001"), sep=" ")
        friction[0] = 1.

        floor_pairs = [
            ET.Element("pair", geom1="table", geom2=geom.get("name"), condim="3",
                       friction=" ".join(map(str, [friction[0], *friction] + [friction[2]])),
                       solref=".002 1", solimp=".99 .999 .0001 .5 2",
                       margin="0", gap="0")
            for body in donors for geom in body.findall("geom") if geom.get("group") == "3"
        ]
    else:
        floor_pairs = []
    reference = sim.model
    local = []
    for obj in objects:
        body = reference.body(obj["instance_id"]).id
        chunks = []
        for geom in range(int(reference.body_geomadr[body]),
                          int(reference.body_geomadr[body]+reference.body_geomnum[body])):
            if reference.geom_group[geom] != 2:
                continue
            mesh = int(reference.geom_dataid[geom])
            start, count = reference.mesh_vertadr[mesh], reference.mesh_vertnum[mesh]
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, reference.geom_quat[geom])
            chunks.append(reference.mesh_vert[start:start+count] @ matrix.reshape(3, 3).T
                          + reference.geom_pos[geom])
        if not chunks:
            raise ValueError("Airborne piece lacks visual source vertices")
        local.append(np.concatenate(chunks))
    rng = np.random.default_rng(np.random.SeedSequence(
        [sim.plan["seed"], sim.plan["sequence"], 101]))
    fields = [value for value in mujoco.mjtState.__members__.values()
              if int(value) > 0 and not int(value) & (int(value)-1)
              and int(value) & int(mujoco.mjtState.mjSTATE_INTEGRATION)]

    def state(model, data, field):
        values = np.empty(mujoco.mj_stateSize(model, field))
        mujoco.mj_getState(model, data, values, field)
        return values

    active = 0
    events = []
    batch_size = 1 if len(objects) <= 8 else 4
    if replay_events is not None and len(replay_events) != math.ceil(len(objects) / batch_size):
        raise ValueError("Airborne replay has the wrong number of spawn events")
    half_width = max(.012, .04*np.sqrt(len(objects)/48))
    for stop in range(batch_size, len(objects)+batch_size, batch_size):
        stop = min(stop, len(objects))
        highest = TABLE_Z
        static = [obstacle_bounds(obstacle, sim.scene_origin)
                  for obstacle in sim.plan.get("obstacles", [])]
        active_bounds = list(static)
        for index in range(active):
            body = sim.model.body(objects[index]["instance_id"]).id
            address = int(sim.model.jnt_qposadr[sim.model.body_jntadr[body]])
            pose = sim.data.qpos[address:address+7]
            matrix = np.empty(9)
            mujoco.mju_quat2Mat(matrix, pose[3:])
            world_points = local[index] @ matrix.reshape(3, 3).T + pose[:3]
            lower, upper = world_points.min(axis=0), world_points.max(axis=0)
            active_bounds.append((lower, upper))
            highest = max(highest, float(upper[2]))
        placements, boxes, surfaces = [], list(static), []
        if replay_events is not None:
            replay = replay_events[len(events)]
            if (replay["count"] != stop or len(replay["placements"]) != stop - active
                    or abs(replay["simulation_time_s"] - sim.data.time) > 1e-8):
                raise ValueError("Airborne replay batch does not match the drop schedule")
        for index in range(active, stop):
            if replay_events is not None:
                saved = replay["placements"][index - active]
                position = np.asarray(saved["position_m"], dtype=float)
                quaternion = np.asarray(saved["quaternion"], dtype=float)
                if (saved["instance_id"] != objects[index]["instance_id"]
                        or position.shape != (3,) or quaternion.shape != (4,)
                        or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                        or abs(np.linalg.norm(quaternion) - 1.) > 1e-8
                        or not math.isfinite(saved["local_surface_top_m"])):
                    raise ValueError("Invalid airborne replay placement")
                placements.append((position, quaternion))
                surfaces.append(saved["local_surface_top_m"])
                continue
            for _ in range(10000):
                quaternion = rng.normal(size=4)
                quaternion /= np.linalg.norm(quaternion)
                matrix = np.empty(9)
                mujoco.mju_quat2Mat(matrix, quaternion)
                points = local[index] @ matrix.reshape(3, 3).T
                xy = sim.scene_origin[:2]+rng.uniform(-half_width, half_width, 2)
                low_xy, high_xy = points[:,:2].min(axis=0)+xy, points[:,:2].max(axis=0)+xy
                surface = max([TABLE_Z]+[
                    float(hi[2]) for lo, hi in active_bounds
                    if np.all(high_xy >= lo[:2]) and np.all(low_xy <= hi[:2])
                ])
                position = np.r_[xy, surface+.01-points[:, 2].min()]
                lower, upper = points.min(axis=0)+position, points.max(axis=0)+position
                if all(np.max(np.maximum(lower-hi, lo-upper)) >= .001
                       for lo, hi in boxes):
                    break
            else:
                raise ValueError("Airborne random placement exhausted")
            placements.append((position, quaternion))
            boxes.append((lower, upper))
            surfaces.append(surface)
        for body in donors:
            if body in list(world):
                world.remove(body)
        world.extend(donors[:stop])
        names = {g.get("name") for body in donors[:stop] for g in body.findall("geom")}
        for pair in list(contact):
            contact.remove(pair)
        contact.extend(original_contacts)
        contact.extend(pair for pair in floor_pairs if pair.get("geom2") in names)
        xml = ET.tostring(tree, encoding="unicode")
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        if active:
            for name in ("body_mass", "body_inertia", "body_ipos", "body_iquat",
                         "geom_pos", "geom_quat", "geom_friction", "geom_solref",
                         "geom_solimp", "geom_condim", "geom_contype", "geom_conaffinity"):
                previous = getattr(sim.model, name)
                if previous.tobytes() != getattr(model, name)[:len(previous)].tobytes():
                    raise ValueError(f"Airborne expansion changed {name}")
        for field in fields:
            old = state(sim.model, sim.data, field)
            new = state(model, data, field)
            copied = min(len(old), len(new))
            new[:copied] = old[:copied]
            mujoco.mj_setState(model, data, new, field)
            if active and state(model, data, field)[:len(old)].tobytes() != old.tobytes():
                raise ValueError("Airborne expansion changed an existing state field")
        for index, (position, quaternion) in enumerate(placements, active):
            body = model.body(objects[index]["instance_id"]).id
            joint = int(model.body_jntadr[body])
            q, v = int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])
            data.qpos[q:q+7] = np.r_[position, quaternion]
            data.qvel[v:v+6] = 0.
        before = state(model, data, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(model, data)
        if before.tobytes() != state(model, data, mujoco.mjtState.mjSTATE_INTEGRATION).tobytes():
            raise ValueError("Airborne forward changed integration state")
        if np.any(model.body_gravcomp) or np.any(data.tree_asleep >= 0):
            raise ValueError("Airborne pieces must remain awake under ordinary gravity")
        sim.model, sim.data, sim.xml = model, data, xml
        active = stop
        events.append({"count": stop, "simulation_time_s": float(data.time),
                       "highest_existing_visual_z_m": highest,
                       "clearance_profile": "local-overlapping-visual-bounds-v1",
                       "placements": [
                           {"instance_id": objects[index]["instance_id"],
                            "position_m": position.tolist(), "quaternion": quaternion.tolist(),
                            "local_surface_top_m": surface}
                           for index, ((position, quaternion), surface) in enumerate(
                               zip(placements, surfaces), stop-len(placements))
                       ]})
        if stop < len(objects):
            for _ in range(100):
                mujoco.mj_step(model, data)
                if (np.any(data.warning.number) or not np.isfinite(data.qpos).all()
                        or not np.isfinite(data.qvel).all()):
                    raise ValueError("MuJoCo emitted a warning while settling catalog scene")
    sim.plan["airborne_spawn_events"] = events


def describe_scene(sim, plan: dict) -> tuple[list[dict], list[dict], dict]:
    # mj_step leaves derived poses at the pre-integration state.
    mujoco.mj_forward(sim.model, sim.data)
    parts = {part.part_id: part for part in sim.catalog.parts}
    sizes = [parts[obj["part_id"]].dimensions_m for obj in plan["objects"]]
    instances, tasks = [], []
    for obj in plan["objects"]:
        identity = obj["instance_id"]
        body = sim.model.body(identity).id
        instances.append({
            "instance_id": identity, "part_id": obj["part_id"], "color": obj["color"],
            "body_name": identity, "geom_names": [
                sim.model.geom(int(index)).name
                for index in np.flatnonzero(sim.model.geom_bodyid == body)
            ],
        })
        position = sim.position(identity).tolist()
        overlying = [
            other["instance_id"] for other in plan["objects"]
            if other["instance_id"] != identity
            and sim.position(other["instance_id"])[2] > position[2]
            and np.linalg.norm(sim.position(other["instance_id"])[:2] - position[:2])
            < .5 * (np.linalg.norm(parts[obj["part_id"]].dimensions_m[:2])
                    + np.linalg.norm(parts[other["part_id"]].dimensions_m[:2]))
        ]
        for task in ("view", "grasp", "push", "place"):
            goal = {"dwell_steps": 10}
            if task == "view":
                goal.update(minimum_pixels=64, center_radius=.20)
            elif task == "grasp":
                goal["lift_m"] = .05
            else:
                destination = "goal_left" if position[1] >= 0 else "goal_right"
                goal.update(destination_entity=destination,
                            destination_xy=sim.position(destination)[:2].tolist(),
                            tolerance_m=.025, maximum_surface_speed_m_s=.01)
            tasks.append({
                "task_id": f"{plan['scene_id']}:{identity}:{task}",
                "task_type": task, "target_instance_id": identity,
                "initial_target_position": position, "goal": goal,
                "grader_version": GRADER_VERSION,
                "instruction": f"{task.upper()} the piece identified by instance {identity}.",
                "solvability": "unmeasured",
                "target_tags": {
                    "part_dimensions_m": list(parts[obj["part_id"]].dimensions_m),
                    "overlying_body_center_candidates": overlying,
                    "burial_proxy": "higher-body-center within summed bounding radii, not measured visibility",
                },
                "potential_occluder_instance_ids": [
                    other["instance_id"] for other in plan["objects"]
                    if other["instance_id"] != identity
                ],
            })
    dimensions = np.asarray(sizes)
    positions = np.asarray([sim.position(obj["instance_id"]) for obj in plan["objects"]])
    return instances, tasks, {
        "piece_count": len(instances),
        "unique_piece_count": len({obj["part_id"] for obj in plan["objects"]}),
        "unique_color_count": len({obj["color"] for obj in plan["objects"]}),
        "color_mode": plan["color_mode"],
        "color_counts": dict(Counter(obj["color"] for obj in plan["objects"])),
        "mean_piece_dimensions_m": dimensions.mean(axis=0).tolist(),
        "piece_dimensions_variance_m2": dimensions.var(axis=0).tolist(),
        "mean_piece_volume_proxy_m3": float(np.prod(dimensions, axis=1).mean()),
        "piece_volume_proxy_variance_m6": float(np.prod(dimensions, axis=1).var()),
        "body_center_extent_m": np.ptp(positions, axis=0).tolist(),
        "policy_difficulty_measured": False, "initial_visibility_measured": False,
    }


def add_settled_view_walls(sim, plan: dict) -> None:
    mujoco.mj_forward(sim.model, sim.data)
    bodies = {sim.model.body(obj["instance_id"]).id for obj in plan["objects"]}
    geoms = np.flatnonzero(np.isin(sim.model.geom_bodyid, list(bodies)))
    centers = sim.data.geom_xpos[geoms]
    radii = sim.model.geom_rbound[geoms]
    lower = np.min(centers - radii[:, None], axis=0)
    upper = np.max(centers + radii[:, None], axis=0)
    tree = ET.fromstring(sim.xml)
    for index, lateral in enumerate((lower[1] - .011, upper[1] + .011)):
        name = f"pile_view_obstruction_{index}"
        position = [(lower[0] + upper[0]) / 2, lateral, TABLE_Z + .045]
        sim.model.body_pos[sim.model.body(name).id] = position
        node = tree.find(f".//body[@name='{name}']")
        node.set("pos", " ".join(map(str, position)))
    sim.xml = ET.tostring(tree, encoding="unicode")
    mujoco.mj_forward(sim.model, sim.data)
    panels = {sim.model.geom(f"pile_view_obstruction_{i}").id for i in range(2)}
    for contact in sim.data.contact:
        if contact.dist < -.000001 and panels.intersection((contact.geom1, contact.geom2)):
            raise ValueError("Settled VIEW wall intersects existing scene")


def remove_view_walls(sim) -> None:
    tree = ET.fromstring(sim.xml)
    for index in range(2):
        name = f"pile_view_obstruction_{index}"
        position = [.22, 0., -10. - index]
        sim.model.body_pos[sim.model.body(name).id] = position
        tree.find(f".//body[@name='{name}']").set("pos", " ".join(map(str, position)))
    sim.xml = ET.tostring(tree, encoding="unicode")
    mujoco.mj_forward(sim.model, sim.data)


def pin_workspace_statistic(robot: ET.Element, model_root: Path) -> None:
    """Fix stat.extent/center to the robot workspace.

    MuJoCo derives them from spawn poses, and pieces parked at x = 10 + index m would
    otherwise inflate extent to tens of metres, pushing extent-relative near planes past the pile.
    """
    base = mujoco.MjModel.from_xml_path(str(model_root / "so101.xml"))
    for node in robot.findall("statistic"):
        robot.remove(node)
    ET.SubElement(robot, "statistic", {
        "extent": repr(float(base.stat.extent)),
        "center": " ".join(repr(float(value)) for value in base.stat.center),
    })


def generate_scene(catalog_path: Path, output: Path, *, seed: int, sequence: int,
                   count: int, color_mode: str, model_root: Path = MODEL_ROOT,
                   airborne: bool = False, full_catalog: bool = False,
                   obstacles: bool = False, strict_settling: bool = False) -> dict:
    if strict_settling and not airborne:
        raise ValueError("Strict settling requires airborne pile generation")
    started = time.monotonic()
    sim = None
    # Binary models embed meshes: no catalog-path lifetime dependency after compilation.
    with catalog_read_lock(catalog_path) as manifest:
        catalog = load_catalog(manifest)
        plan = propose_pile(catalog, seed, sequence, count, color_mode, airborne=airborne,
                            full_catalog=full_catalog)
        if obstacles:
            if not airborne:
                raise ValueError("Obstacle scenes require airborne drops")
            plan["obstacles"] = sample_obstacles(seed, sequence, count)
        if airborne:
            plan["drop_strategy"] = "airborne-batches-v5-10mm-local-clearance"
            plan["scene_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
            plan["pair_id"] = plan["scene_id"]
        with TemporaryDirectory(prefix="pile-task-model-") as directory:
            robot_root = Path(directory)
            robot = ET.parse(model_root / "so101.xml")
            size = robot.getroot().find("size")
            if size is None:
                size = ET.SubElement(robot.getroot(), "size")
            size.attrib.clear()
            size.set("memory", "1G")
            pin_workspace_statistic(robot.getroot(), model_root)
            world = robot.getroot().find("worldbody")
            if world is None:
                raise ValueError("Robot model lacks worldbody")
            for index in range(2):
                # Own static body: a world-body geom moved after compile keeps its stale
                # world BVH bounds, so the broadphase would never test it against the robot.
                panel = ET.SubElement(world, "body", {
                    "name": f"pile_view_obstruction_{index}", "pos": f".22 0 {-10 - index}",
                })
                ET.SubElement(panel, "geom", {
                    "name": f"pile_view_obstruction_{index}", "type": "box",
                    "size": ".035 .006 .045", "rgba": ".25 .25 .25 1",
                })
            origin = np.array([.22, 0., TABLE_Z])
            for index, obstacle in enumerate(plan.get("obstacles", [])):
                ET.SubElement(world, "geom", {
                    "name": f"pile_obstacle_{index}", "type": "box",
                    "pos": " ".join(map(str, origin + obstacle["position_relative_to_scene_m"])),
                    "quat": " ".join(map(str, obstacle["quaternion"])),
                    "size": " ".join(map(str, obstacle["half_size_m"])),
                    "rgba": ".55 .45 .35 1", "friction": "1 .005 .0001",
                    "solref": ".002 1", "solimp": ".99 .999 .0001 .5 2",
                })
            robot.write(robot_root / "so101.xml")
            for name in ("revision.json", "assets"):
                (robot_root / name).symlink_to((model_root / name).resolve())
            try:
                sim = CatalogSimulation(
                    catalog, plan, model_root=robot_root, render=False, record_images=False,
                    contact_solver="model-default" if airborne else "pyramidal-v1",
                    stationarity_metric=("displacement-envelope-v4" if strict_settling
                                         else "displacement-v3") if airborne else "surface-speed-v2",
                    velocity_tolerance=.001 if airborne else .005,
                    initial_arm_position=(.14, -.12, .09),
                    initialize_objects=drop_pieces_airborne if airborne else drop_pieces_sequentially,
                    final_contact_only=airborne,
                    contact_limit_m=.002 if airborne else .001,
                    settle_options=(
                        {"maximum_seconds": 30., "stationary_seconds": 10.,
                         "maximum_surface_displacement_m": .0001} if strict_settling else
                        {"stationary_seconds": 1.,
                         "final_shift_allowance": max(3, len(plan["objects"]) // 10),
                         "final_shift_limit_m": .005, "final_extension_seconds": 2.,
                         "final_extension_count": 3 if full_catalog else 1}
                    ) if airborne else None,
                )
            except mujoco.FatalError as error:
                if "mj_stackAlloc: out of memory" not in str(error):
                    raise
                raise ValueError(f"Pile constraint arena exhausted: {error}") from error
    try:
        try:
            add_settled_view_walls(sim, plan)
        except ValueError as error:
            if "Settled VIEW wall intersects" not in str(error):
                raise
            # The pile is valid; only the optional VIEW obstruction is withdrawn.
            remove_view_walls(sim)
            plan["view_walls"] = "omitted-intersects-pile"
        instances, tasks, tags = describe_scene(sim, plan)
        support = support_graph(sim.model, sim.data, list(sim.object_metadata))
        if support["unsupported_objects"] or (not airborne and not support["object_object_edges"]):
            raise ValueError("Settled proposal is not a table-connected contacting pile")
        tags["contact_graph"] = support
        tags["obstacles"] = [obstacle["kind"] for obstacle in plan.get("obstacles", [])]
        tags["inter_object_contact_required"] = not airborne
        tags["view_obstructions"] = {
            "kind": "two-post-settling-opaque-panels",
            "count": 0 if plan.get("view_walls") else 2,
            "initial_target_occlusion_measured": False,
        }
        scene = {
            "schema_version": 1, "scene_id": plan["scene_id"],
            "scene_family_id": hashlib.sha256(f"pile-v1:{seed}:{sequence}".encode()).hexdigest(),
            "catalog_sha256": catalog.manifest_sha256, "seed": seed, "sequence": sequence,
            "instances": instances, "tasks": tasks, "tags": tags,
            "capabilities": {"reset": "mujoco-integration-v1",
                             "target_labels": "instance-segmentation-v1",
                             "expert_references": False, "sft_qualified": False},
            "physics_version": mujoco.__version__,
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "grader_sha256": hashlib.sha256(
                Path(__file__).with_name("pile_task_runtime.py").read_bytes()
            ).hexdigest(),
            "source_assets": {part.part_id: dict(part.assets) for part in catalog.parts
                              if part.part_id in {obj["part_id"] for obj in plan["objects"]}},
            "drop_strategy": plan["drop_strategy"],
            "simulation_seconds": float(sim.data.time),
        }
        if mujoco.mj_sizeModel(sim.model) > 512 * 1024**2:
            raise BlockingIOError("Compiled pile exceeds 512MiB admitted model reserve")
        output.mkdir(exist_ok=False)
        (output / "model.xml").write_text(sim.xml)
        mujoco.mj_saveModel(sim.model, str(output / "model.mjb"), None)
        saved = capture_scene_state(sim.model, sim.data, sim.xml, plan, status="settled")
        # View walls change the runtime hash, not the preceding settling qualification.
        saved["stationarity"] = sim.settled_snapshot["stationarity"]
        saved["contact_solver"] = sim.settled_snapshot["contact_solver"]
        atomic_json(output / "integration_state.json", saved)
        atomic_json(output / "scene_plan.json", plan)
        atomic_json(output / "problem.json", scene)
        entry = {
            "scene_id": scene["scene_id"], "scene_family_id": scene["scene_family_id"],
            "split": "train", "root": str(output.resolve()), "tags": tags,
            "files_sha256": {
                name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                for name in ("model.xml", "model.mjb", "integration_state.json",
                             "scene_plan.json", "problem.json")
            },
        }
        restored = create_simulation(load_problem(entry, tasks[0]["task_id"]))
        try:
            for name in ("qpos", "qvel", "ctrl", "act"):
                if not np.array_equal(getattr(restored.data, name), getattr(sim.data, name)):
                    raise ValueError(f"Native pile reset changed {name}")
            for task in tasks:
                if not np.allclose(restored.position(task["target_instance_id"]),
                                   task["initial_target_position"], atol=1e-10, rtol=0):
                    raise ValueError("Native reset changed target center of mass")
                if task["task_type"] in ("push", "place"):
                    goal = task["goal"]
                    marker = restored.data.body(goal["destination_entity"]).xpos[:2]
                    if not np.allclose(marker, goal["destination_xy"], atol=1e-10, rtol=0):
                        raise ValueError("Native goal does not match its visible destination")
        finally:
            restored.close()
        atomic_json(output / "admission.json", entry)
        atomic_json(output / "generation_timing.json", {
            "wall_seconds": time.monotonic()-started,
            "simulation_seconds": float(sim.data.time),
            "drop_strategy": plan["drop_strategy"],
        })
        return entry
    finally:
        if sim is not None:
            sim.close()


def candidate_rejection(error: ValueError) -> bool:
    return str(error).startswith((
        "Scene contact penetration exceeded limit:",
        "Non-finite catalog scene physics",
        "MuJoCo emitted a warning while settling catalog scene",
        "Catalog scene did not settle before physics timeout",
        "Settled proposal is not a table-connected contacting pile",
        "Pile constraint arena exhausted:",
        "Settled VIEW wall intersects existing scene",
        "Airborne random placement exhausted",
    ))


def recover_entry(output: Path) -> dict | None:
    if not output.exists():
        return None
    admission = output / "admission.json"
    if not admission.is_file():
        raise BlockingIOError(f"Interrupted scene retained without admission: {output}")
    entry = json.loads(admission.read_text())
    scene = json.loads((output / "problem.json").read_text())
    load_problem(entry, scene["tasks"][0]["task_id"])
    return entry


def _run(root: Path, catalog: Path, *, seed: int, attempts: int,
         stopping: threading.Event, airborne: bool = False,
         full_catalog: bool = False, obstacles: bool = False, strict_settling: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stopping = stopping or threading.Event()
    sequence = 0
    completed = 0
    while not stopping.is_set() and (not attempts or completed < attempts):
        while (root / f"attempt_{sequence:09d}.json").exists():
            sequence += 1
        if (root / "STOP").exists():
            return
        try:
            resource_check(root, None if airborne else MAXIMUM_POOL_BYTES)
        except BlockingIOError as error:
            atomic_json(root / "status.json", {"status": "paused", "reason": str(error)})
            stopping.wait(5)
            continue
        count, mode = scheduled_pile(sequence, airborne=airborne)
        receipt = {"sequence": sequence, "piece_count": count, "color_mode": mode}
        try:
            output = root / f"scene_{sequence:09d}"
            entry = recover_entry(output)
            if entry is None:
                entry = generate_scene(catalog, output, seed=seed, sequence=sequence,
                                       count=count, color_mode=mode, airborne=airborne,
                                       full_catalog=full_catalog, obstacles=obstacles,
                                       strict_settling=strict_settling)
            receipt.update(status="complete", scene=entry)
        except BlockingIOError as error:
            atomic_json(root / "status.json", {"status": "blocked", "reason": str(error)})
            raise
        except ValueError as error:
            if not candidate_rejection(error):
                raise
            LOGGER.warning("Pile proposal %s rejected: %s", sequence, error)
            receipt.update(status="rejected", reason=str(error))
        atomic_json(root / f"attempt_{sequence:09d}.json", receipt)
        completed += 1
        sequence += 1


def run(root: Path, catalog: Path, *, seed: int, attempts: int = 0,
        stopping: threading.Event | None = None, airborne: bool = False,
        full_catalog: bool = False, obstacles: bool = False, strict_settling: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".generator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(root, catalog, seed=seed, attempts=attempts,
             stopping=stopping or threading.Event(), airborne=airborne,
             full_catalog=full_catalog, obstacles=obstacles, strict_settling=strict_settling)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--attempts", type=int, default=0, help="0 continuously replenishes the pool")
    parser.add_argument("--airborne", action="store_true",
                        help="Spawn moving batches at 10mm clearance instead of settling each piece")
    parser.add_argument("--full-catalog", action="store_true",
                        help="Sample large piles from every eligible part, not only compact basics")
    parser.add_argument("--obstacles", action="store_true",
                        help="Drop airborne piles against a sampled static wall/corner/step/ramp")
    parser.add_argument("--strict-settling", action="store_true",
                        help="Require a 10s, 0.1mm surface-displacement envelope for airborne piles")
    args = parser.parse_args()
    if args.attempts < 0:
        parser.error("--attempts must be nonnegative")
    if args.strict_settling and not args.airborne:
        parser.error("--strict-settling requires --airborne")
    os.nice(19)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    run(args.root, args.catalog, seed=args.seed, attempts=args.attempts, stopping=stopping,
        airborne=args.airborne, full_catalog=args.full_catalog, obstacles=args.obstacles,
        strict_settling=args.strict_settling)


if __name__ == "__main__":
    main()
