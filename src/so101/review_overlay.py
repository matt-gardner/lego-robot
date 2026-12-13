"""Draw the task's target-piece and target-location boxes onto MuJoCo camera images.

Boxes are projected from world geometry through the exact camera the renderer just used
(``renderer.scene.camera``), so they line up with any named or free camera at any size.
The target piece box is the world-space bounding box of the target body's geoms; the goal
box is the destination square (``destination_xy`` ± ``tolerance_m``) on the destination's
surface. Colours (RGB): target piece magenta, goal green (the
teacher's ``sim_skills.draw_role_box`` convention). Off-screen boxes say "not visible".
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np

TARGET_RGB = (255, 0, 255)
GOAL_RGB = (0, 160, 0)  # same as sim_skills.ROLE_COLORS_BGR["destination"]
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)


@dataclass(frozen=True)
class Box:
    """World-space points to enclose, with a label and RGB colour."""
    points: np.ndarray
    label: str
    rgb: tuple[int, int, int]


def body_box(model: mujoco.MjModel, data: mujoco.MjData, body: str, label: str,
             rgb: tuple[int, int, int] = TARGET_RGB) -> Box:
    """Bounding box of every geom attached to ``body`` in its current pose."""
    body_id = model.body(body).id
    points = []
    for geom in np.flatnonzero(model.geom_bodyid == body_id):
        centre, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        local = centre + _CORNERS * half
        points.append(data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T)
    if not points:
        raise ValueError(f"Body {body!r} has no geoms to box")
    return Box(np.vstack(points), label, rgb)


def goal_box(model: mujoco.MjModel, data: mujoco.MjData, goal: dict, label: str,
             rgb: tuple[int, int, int] = GOAL_RGB) -> Box | None:
    """Destination square from a task ``goal`` (``destination_xy``, ``tolerance_m``)."""
    if not goal or goal.get("destination_xy") is None:
        return None
    x, y = goal["destination_xy"]
    radius = float(goal.get("tolerance_m", .025))
    entity = goal.get("destination_entity")
    z = 0.
    if entity and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, entity) >= 0:
        z = float(data.body(entity).xpos[2])
    corners = [[x + dx * radius, y + dy * radius, z] for dx in (-1, 1) for dy in (-1, 1)]
    return Box(np.asarray(corners, dtype=float), label, rgb)


def project(camera: mujoco.MjvGLCamera, points: np.ndarray, width: int, height: int) -> np.ndarray | None:
    """Pixel coordinates of world ``points`` for an OpenGL camera; None if any is behind it."""
    forward, up = np.asarray(camera.forward), np.asarray(camera.up)
    right = np.cross(forward, up)
    relative = points - np.asarray(camera.pos)
    depth = relative @ forward
    if np.any(depth <= camera.frustum_near):
        return None
    x = (relative @ right) * camera.frustum_near / depth
    y = (relative @ up) * camera.frustum_near / depth
    # Perspective cameras leave frustum_width 0; mjr_render then derives it from the aspect ratio.
    half_width = camera.frustum_width or .5 * (camera.frustum_top - camera.frustum_bottom) * width / height
    left = camera.frustum_center - half_width
    u = (x - left) / (2 * half_width) * width
    v = (camera.frustum_top - y) / (camera.frustum_top - camera.frustum_bottom) * height
    return np.stack((u, v), axis=1)


def draw(image: np.ndarray, renderer: mujoco.Renderer, boxes: list[Box | None]) -> np.ndarray:
    """Draw ``boxes`` as labelled 2D rectangles on the image ``renderer`` just produced."""
    camera = renderer.scene.camera[0]
    height, width = image.shape[:2]
    out = np.ascontiguousarray(image)
    hidden = 0
    for box in filter(None, boxes):
        pixels = project(camera, box.points, width, height)
        if pixels is not None:
            (left, top), (right, bottom) = pixels.min(axis=0), pixels.max(axis=0)
        if pixels is None or right < 0 or bottom < 0 or left >= width or top >= height:
            hidden += 1
            cv2.putText(out, f"{box.label.split()[0]}: not visible", (6, height - 8 - 14 * (hidden - 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, .38, box.rgb, 1, cv2.LINE_AA)
            continue
        corner = (int(round(left)) - 2, int(round(top)) - 2)
        cv2.rectangle(out, corner, (int(round(right)) + 2, int(round(bottom)) + 2), box.rgb, 2)
        cv2.putText(out, box.label, (max(corner[0], 2), max(corner[1] - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, box.rgb, 1, cv2.LINE_AA)
    return out


def task_boxes(model: mujoco.MjModel, data: mujoco.MjData, target: str | None,
               goal: dict | None) -> list[Box | None]:
    """The target-piece and goal boxes for a task, skipping whichever is undefined."""
    boxes: list[Box | None] = []
    if target and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target) >= 0:
        boxes.append(body_box(model, data, target, f"target {target}"))
    boxes.append(goal_box(model, data, goal or {}, "goal"))
    return boxes
