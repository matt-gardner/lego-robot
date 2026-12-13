"""Check robot geometry against the actual table plane, including visual meshes."""
from __future__ import annotations

import mujoco
import numpy as np


class RobotTableIntersection(ValueError):
    """Robot geometry violates the table-plane clearance requirement."""


def robot_body_ids(model: mujoco.MjModel) -> set[int]:
    bodies = {model.body("base").id}
    for body in range(1, model.nbody):
        if int(model.body_parentid[body]) in bodies:
            bodies.add(body)
    return bodies


def robot_table_clearance(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    table = model.geom("table").id
    if model.geom_type[table] != mujoco.mjtGeom.mjGEOM_PLANE:
        raise ValueError("Robot table-clearance check requires the native table plane")
    normal = data.geom_xmat[table].reshape(3, 3)[:, 2]
    origin = data.geom_xpos[table]
    bodies = robot_body_ids(model)
    minimum, limiting = float("inf"), None
    count = 0
    robot_geoms = np.flatnonzero(
        np.isin(model.geom_bodyid, list(bodies))
        & ((model.geom_contype != 0) | (model.geom_conaffinity != 0) | (model.geom_group == 2))
    )
    for geom in robot_geoms:
        geom = int(geom)
        rotation = data.geom_xmat[geom].reshape(3, 3)
        direction = normal @ rotation
        size = model.geom_size[geom]
        kind = model.geom_type[geom]
        center = float(normal @ (data.geom_xpos[geom] - origin))
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            gap = center + float((vertices @ direction).min())
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            gap = center - float(np.abs(direction) @ size)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            gap = center - float(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            gap = center - float(np.linalg.norm(direction * size))
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            gap = center - float(size[0] + size[1] * abs(direction[2]))
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            gap = center - float(size[1] * abs(direction[2])
                                 + size[0] * np.linalg.norm(direction[:2]))
        else:
            raise ValueError(f"Unsupported robot geometry for table clearance: {kind}")
        count += 1
        if gap < minimum:
            minimum, limiting = gap, geom
    if not count or not np.isfinite(minimum):
        raise ValueError("Robot table-clearance check found no finite robot geometry")
    return {
        "minimum_clearance_m": minimum,
        "limiting_geom_id": limiting,
        "limiting_body": model.body(int(model.geom_bodyid[limiting])).name,
        "checked_geometry_count": count,
        "includes_visual_meshes": True,
    }


def require_robot_above_table(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    clearance = robot_table_clearance(model, data)
    # One nanometre permits floating-point noise, not physical penetration.
    if clearance["minimum_clearance_m"] < -1e-9:
        raise RobotTableIntersection(
            "Robot intersects table: "
            f"{clearance['limiting_body']} clearance "
            f"{clearance['minimum_clearance_m']:.9f}m"
        )
    return clearance


class RobotObstacleIntersection(ValueError):
    """Robot geometry penetrates a static pile obstacle or VIEW wall."""


SCENE_OBSTACLE_PREFIXES = ("pile_view_obstruction_", "pile_obstacle_")


def robot_obstacle_penetration(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    """Deepest robot/static-obstacle penetration from narrowphase distance.

    Uses mj_geomDistance rather than data.contact, so it does not depend on the
    broadphase (whose world-body BVH is stale if geoms were moved after compile).
    """
    obstacles = [geom for geom in range(model.ngeom)
                 if (model.geom(geom).name or "").startswith(SCENE_OBSTACLE_PREFIXES)
                 and data.geom_xpos[geom, 2] > -1.]
    bodies = robot_body_ids(model)
    robot_geoms = np.flatnonzero(
        np.isin(model.geom_bodyid, list(bodies))
        & ((model.geom_contype != 0) | (model.geom_conaffinity != 0) | (model.geom_group == 2))
    )
    depth, limiting = 0., None
    for obstacle in obstacles:
        for geom in robot_geoms:
            distance = mujoco.mj_geomDistance(model, data, int(geom), obstacle, .01, None)
            if -distance > depth:
                depth, limiting = -distance, (int(geom), obstacle)
    return {
        "maximum_penetration_m": depth,
        "robot_body": None if limiting is None
        else model.body(int(model.geom_bodyid[limiting[0]])).name,
        "obstacle_geom": None if limiting is None else model.geom(limiting[1]).name,
        "checked_obstacle_count": len(obstacles),
    }


def require_robot_clear_of_obstacles(
    model: mujoco.MjModel, data: mujoco.MjData, tolerance_m: float = .001,
) -> dict:
    # Obstacles collide with soft contacts, so sub-millimetre resting penetration is physical.
    penetration = robot_obstacle_penetration(model, data)
    if penetration["maximum_penetration_m"] > tolerance_m:
        raise RobotObstacleIntersection(
            f"Robot intersects {penetration['obstacle_geom']}: {penetration['robot_body']} "
            f"penetration {penetration['maximum_penetration_m']:.9f}m"
        )
    return penetration
