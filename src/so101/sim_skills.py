"""Bounded skill-level arm interface for simulated pile tasks, plus shared recording and grading.

The interface exposes what a calibrated real SO-101 could also provide: camera images, joint
feedback, forward-kinematic tool pose, Cartesian moves through the scripted expert's IK, gripper
commands, and pixel back-projection through calibrated camera geometry. It never exposes simulator
object poses. Scripted and teacher episodes use the same recorder (the scripted reference stepper
at 10 Hz, standard ``frames.jsonl``/``episode.json``) and the same native physics grader.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np

from so101.collect_pile_references import ReferenceSimulation
from so101.pile_task_runtime import target_contact_state
from so101.robot_sim import JOINTS, TABLE_Z
from so101.robot_table_clearance import robot_table_clearance
from so101.simulation_corpus import CorpusEpisode

PILES = Path("/mnt/dockyard/lego-robot-data/lego-canonical/piles")
MODEL_ROOT = PILES / "assets/robot-model"
WORKSPACE = {"x": (.06, .42), "y": (-.32, .32), "z": (TABLE_Z + .004, .20)}
MAX_SPEED_M_S = .10
WAYPOINT_M = .01
VERIFY_FRAMES = 20
VIEW_SHAPE = (480, 640)
VIDEO_SHAPE = (240, 320)
FIXED_CAMERAS = {
    "overview": {"lookat": (.22, 0., 0.), "distance": .42, "azimuth": 180., "elevation": -88.},
    "closeup": {"lookat": (.22, 0., 0.), "distance": .20, "azimuth": 180., "elevation": -88.},
}
VIDEO_CAMERA = {"lookat": (.22, 0., .03), "distance": .45, "azimuth": 135., "elevation": -30.}
# Calibrated close camera that follows the tool, looking across the jaw axis so both jaws and the
# space between them are visible; its azimuth is jaw yaw + TOOL_CAMERA["azimuth"].
TOOL_CAMERA = {"distance": .15, "azimuth": -90., "elevation": -35.}
CAMERAS = ("wrist", *FIXED_CAMERAS, "tool_closeup")
DISTURBANCE_THRESHOLD_M = .005


def pile_episode(spec: str, piles: Path = PILES) -> CorpusEpisode:
    """Resolve ``pile_0001:brick_0[:grasp]`` to a native task in the canonical pile directory."""
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise ValueError("Task spec must be PILE:INSTANCE[:TASK_TYPE]")
    name, instance = parts[:2]
    kind = parts[2] if len(parts) == 3 else "grasp"
    pile = piles / name
    record = json.loads((pile / "pile.json").read_text())
    problem = json.loads((pile / "problem.json").read_text())
    tasks = [task for task in problem["tasks"]
             if task["target_instance_id"] == instance and task["task_type"] == kind]
    if len(tasks) != 1:
        raise ValueError(f"No unique {kind} task for {instance} in {name}")
    entry = {"root": str(pile), "files_sha256": record["source"]["files_sha256"],
             "scene_id": problem["scene_id"], "scene_family_id": problem["scene_family_id"],
             "tags": record["tags"]}
    return CorpusEpisode(pile / "tasks" / tasks[0]["task_id"], {
        "task": kind, "target": instance, "native_entry": entry,
        "native_task_id": tasks[0]["task_id"], "scene_family_id": problem["scene_family_id"],
        "pile": name, "spec": f"{name}:{instance}:{kind}",
    })


def activate(renderer: mujoco.Renderer) -> None:
    renderer._gl_context.make_current()
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, renderer._mjr_context)


def free_camera(settings: dict) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = settings["lookat"]
    camera.distance, camera.azimuth = settings["distance"], settings["azimuth"]
    camera.elevation = settings["elevation"]
    return camera


@dataclass(frozen=True)
class PinholeView:
    """Calibrated pinhole camera: world position, orthonormal right/up/forward axes, vertical FOV."""
    position: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    fovy_deg: float
    width: int
    height: int

    def project(self, point) -> tuple[float, float] | None:
        relative = np.asarray(point, dtype=float) - self.position
        depth = float(relative @ self.forward)
        if depth <= 1e-6:
            return None
        half_h = math.tan(math.radians(self.fovy_deg) / 2)
        half_w = half_h * self.width / self.height
        x = float(relative @ self.right) / depth / half_w
        y = float(relative @ self.up) / depth / half_h
        return (x + 1) / 2 * self.width, (1 - y) / 2 * self.height

    def ray_to_plane(self, u: float, v: float, z: float) -> np.ndarray | None:
        half_h = math.tan(math.radians(self.fovy_deg) / 2)
        half_w = half_h * self.width / self.height
        direction = (self.forward + (2 * u / self.width - 1) * half_w * self.right
                     + (1 - 2 * v / self.height) * half_h * self.up)
        if abs(direction[2]) < 1e-9:
            return None
        scale = (z - self.position[2]) / direction[2]
        return None if scale <= 0 else self.position + scale * direction


class RecordingSimulation(ReferenceSimulation):
    """Scripted reference stepper that also captures an overview video frame per recorded row."""

    def __init__(self, episode: CorpusEpisode, model_root: Path = MODEL_ROOT, *, video: bool = True):
        super().__init__(episode, model_root, backend="mujoco")
        # Parked bodies can inflate stat.extent so the default near plane clips the whole scene.
        extent = max(float(self.model.stat.extent), 1e-6)
        self.model.vis.map.znear, self.model.vis.map.zfar = .003 / extent, 20. / extent
        self.video_renderer = (mujoco.Renderer(self.model, height=VIDEO_SHAPE[0], width=VIDEO_SHAPE[1])
                               if video else None)
        self.video_frames: list[np.ndarray] = []
        self.phase_log: list[str] = []

    def close(self):
        if getattr(self, "video_renderer", None) is not None:
            activate(self.video_renderer)
            self.video_renderer.close()
            self.video_renderer = None
        super().close()

    def step(self, target, phase):
        if self.episode_root is not None and self.video_renderer is not None:
            activate(self.video_renderer)
            self.video_renderer.update_scene(self.data, camera=free_camera(VIDEO_CAMERA))
            self.video_frames.append(self.video_renderer.render().copy())
            self.phase_log.append(phase)
        super().step(target, phase)


def start_recording(sim: RecordingSimulation, directory: Path) -> None:
    (directory / "wrist").mkdir(parents=True, exist_ok=False)
    sim.episode_root = directory
    sim.rows = []
    sim.video_frames, sim.phase_log = [], []
    sim.frame_start = sim.data.time


def verify_hold(sim: RecordingSimulation, frames: int = VERIFY_FRAMES) -> None:
    hold = sim.data.ctrl[sim.actuators].copy()
    for _ in range(frames):
        sim.step(hold, "native_reference_verify")


def jerk_metrics(states: np.ndarray, fps: float) -> dict:
    """Jerk of measured arm joints (degrees), from third finite differences at the recording rate."""
    arm = np.asarray(states, dtype=float)[:, :5]
    if len(arm) < 4:
        return {"rms_deg_s3": None, "p95_deg_s3": None, "max_deg_s3": None}
    jerk = np.diff(arm, n=3, axis=0) * fps ** 3
    norms = np.linalg.norm(jerk, axis=1)
    return {"rms_deg_s3": float(np.sqrt(np.mean(norms ** 2))),
            "p95_deg_s3": float(np.percentile(norms, 95)), "max_deg_s3": float(norms.max())}


def disturbance_metrics(initial: dict, final: dict, target: str,
                        threshold: float = DISTURBANCE_THRESHOLD_M) -> dict:
    moved = {name: float(np.linalg.norm(np.asarray(final[name]) - np.asarray(position)))
             for name, position in initial.items() if name != target}
    values = np.asarray(list(moved.values()) or [0.])
    return {"other_pieces": len(moved), "moved_over_threshold": int((values > threshold).sum()),
            "threshold_m": threshold, "max_displacement_m": float(values.max()),
            "sum_displacement_m": float(values.sum()),
            "most_moved": sorted(moved, key=moved.get, reverse=True)[:5]}


def write_video(path: Path, wrist_dir: Path, rows: list[dict], overview: list[np.ndarray],
                phases: list[str], fps: float, title: str) -> None:
    container = av.open(str(path), "w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width, stream.height = 2 * VIDEO_SHAPE[1], VIDEO_SHAPE[0]
    stream.pix_fmt = "yuv420p"
    try:
        for index, row in enumerate(rows):
            wrist = cv2.imread(str(wrist_dir.parent / row["image"]))
            wrist = cv2.resize(wrist, VIDEO_SHAPE[::-1]) if wrist is not None else np.zeros(
                (*VIDEO_SHAPE, 3), np.uint8)
            side = (cv2.cvtColor(overview[index], cv2.COLOR_RGB2BGR) if index < len(overview)
                    else np.zeros((*VIDEO_SHAPE, 3), np.uint8))
            frame = np.hstack([wrist, side])
            label = f"{title} | {index / fps:5.1f}s | {phases[index] if index < len(phases) else row['phase']}"
            cv2.putText(frame, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1,
                        cv2.LINE_AA)
            image = av.VideoFrame.from_ndarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), format="rgb24")
            for packet in stream.encode(image):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def held_diagnostics(sim, initial: dict, target: str, min_lift_m: float = .02) -> dict:
    """Which pieces end lifted in a bilateral grip; explains failures without changing the grade."""
    held = []
    for name, position in initial.items():
        lift = float(sim.position(name)[2] - position[2])
        if lift >= min_lift_m and target_contact_state(sim.native, name)["bilateral_grip"]:
            held.append({"instance": name, "lift_m": round(lift, 4)})
    wrong = [entry["instance"] for entry in held if entry["instance"] != target]
    return {"held_pieces": held, "held_wrong_piece": bool(wrong) and target not in
            {entry["instance"] for entry in held}}


ROLE_COLORS_BGR = {"object": (255, 0, 255), "target": (255, 0, 255), "destination": (0, 160, 0)}


def draw_role_box(image: np.ndarray, role: str, box: dict) -> None:
    """Draw one planner command box (as returned by SkillArm.entity_box) onto a BGR image in place.

    Shared by teacher observations and review videos. Boxes are in the image's own pixel frame.
    An occluded entity is drawn as a label only, so its absence is explicit.
    """
    color = ROLE_COLORS_BGR.get(role.split()[0], (255, 0, 255))
    def text(label, at):
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
    if not box.get("visible"):
        text(f"{role}: not visible", (image.shape[1] - 190, image.shape[0] - 10))
        return
    (cx, cy), long_side = box["center_px"], box["long_side_px"]
    rect = ((cx, cy), (long_side, box["short_side_px"]), box["long_axis_angle_deg_image"])
    cv2.polylines(image, [np.intp(cv2.boxPoints(rect))], True, color, 2)
    text(role, (int(cx) - 20, int(cy - long_side / 2) - 8))


def finish_episode(sim: RecordingSimulation, directory: Path, *, source: str, task: dict,
                   initial: dict, extra: dict) -> dict:
    """Write standard episode files, video and graded metrics for a finished recording."""
    target = task["target_instance_id"]
    final = {name: sim.position(name).tolist() for name in initial}
    rows = sim.rows
    contacts = target_contact_state(sim.native, target)
    lift = float(sim.position(target)[2] - task["initial_target_position"][2])
    graded = {
        "grader": task["grader_version"], "success": bool(sim.reference_success),
        "condition": "terminal-native-dwell-v1 after a 20-frame hold",
        "final_lift_m": lift, "final_bilateral_grip": contacts["bilateral_grip"],
        "final_table_supported": contacts["table_supported"],
        **held_diagnostics(sim, initial, target),
    }
    metrics = {
        "frames": len(rows), "sim_seconds": len(rows) / sim.fps,
        "jerk": jerk_metrics(np.asarray([row["state"] for row in rows]), sim.fps),
        "disturbance": disturbance_metrics(initial, final, target),
        "target_displacement_m": float(np.linalg.norm(np.asarray(final[target]) - initial[target])),
    }
    report = {
        "simulation": True, "outcome": "success" if graded["success"] else "failed",
        "timing_acceptable": len(rows) > 1 and bool(np.allclose(
            np.diff([row["elapsed"] for row in rows]), 1 / sim.fps, atol=1e-8, rtol=0)),
        "clock": "MuJoCo simulated time, not wall time", "fps": sim.fps, "frames": len(rows),
        "task": task["instruction"], "command": {
            "phrase": task["task_type"], "entities": [
                {"entity_id": entity, "role": role} for entity, role in sim.command_entities]},
        "target": target, "source": source, "task_id": task["task_id"],
        "graded": graded, "metrics": metrics, "duration": len(rows) / sim.fps, **extra,
    }
    (directory / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "episode.json").write_text(json.dumps(report, indent=2) + "\n")
    write_video(directory / "video.mp4", directory / "wrist", rows, sim.video_frames,
                sim.phase_log, sim.fps, extra.get("producer", ""))
    sim.episode_root = None
    return report


class SkillArm:
    """Skill-level arm tools. Thinking time advances no simulated time; only these calls move."""

    def __init__(self, sim: RecordingSimulation):
        self.sim = sim
        model = sim.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, VIEW_SHAPE[1])
        model.vis.global_.offheight = max(model.vis.global_.offheight, VIEW_SHAPE[0])
        self.view = mujoco.Renderer(model, height=VIEW_SHAPE[0], width=VIEW_SHAPE[1])
        self.label = None
        self.stopped = False
        # (role, entity) pairs re-detected and drawn on every observation image.
        self.overlay: list[tuple[str, str]] = []
        # Cameras that receive the overlay; None means every camera.
        self.overlay_cameras: set[str] | None = None

    def close(self) -> None:
        for renderer in (self.view, self.label):
            if renderer is not None:
                activate(renderer)
                renderer.close()
        self.view = self.label = None

    # Perception through calibrated cameras only.
    def _camera(self, name: str):
        if name not in CAMERAS:
            raise ValueError(f"Camera must be one of {CAMERAS}")
        if name == "tool_closeup":
            x, y, _ = self.sim.data.site_xpos[self.sim.site]
            azimuth = self.tool_pose()["jaw_axis_yaw_deg"] + TOOL_CAMERA["azimuth"]
            return free_camera({**TOOL_CAMERA, "azimuth": azimuth,
                                "lookat": (float(x), float(y), TABLE_Z + .01)})
        return "wrist_cam" if name == "wrist" else free_camera(FIXED_CAMERAS[name])

    def pinhole(self, name: str) -> PinholeView:
        activate(self.view)
        self.view.update_scene(self.sim.data, camera=self._camera(name))
        # Mono rendering uses the midpoint of MuJoCo's two stereo eyes.
        eyes = self.view.scene.camera
        position = (np.array(eyes[0].pos, float) + np.array(eyes[1].pos, float)) / 2
        forward, up = np.array(eyes[0].forward, float), np.array(eyes[0].up, float)
        fovy = (float(self.sim.model.cam_fovy[self.sim.model.camera("wrist_cam").id])
                if name == "wrist" else float(self.sim.model.vis.global_.fovy))
        return PinholeView(position, np.cross(forward, up), up, forward, fovy,
                           VIEW_SHAPE[1], VIEW_SHAPE[0])

    def render(self, name: str) -> np.ndarray:
        activate(self.view)
        self.view.update_scene(self.sim.data, camera=self._camera(name))
        return self.view.render().copy()

    def entity_box(self, name: str, entity: str) -> dict:
        """Planner-side command box for one entity (simulated detector), in VIEW_SHAPE pixels."""
        if self.label is None:
            samples = self.sim.model.vis.quality.offsamples
            try:
                self.sim.model.vis.quality.offsamples = 0
                self.label = mujoco.Renderer(self.sim.model, height=VIEW_SHAPE[0], width=VIEW_SHAPE[1])
            finally:
                self.sim.model.vis.quality.offsamples = samples
        activate(self.label)
        self.label.update_scene(self.sim.data, camera=self._camera(name))
        self.label.enable_segmentation_rendering()
        try:
            segmentation = self.label.render()
        finally:
            self.label.disable_segmentation_rendering()
        geoms = np.flatnonzero(self.sim.model.geom_bodyid == self.sim.model.body(entity).id)
        mask = ((segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
                & np.isin(segmentation[:, :, 0], geoms)).astype(np.uint8)
        points = cv2.findNonZero(mask)
        if points is None:
            return {"visible": False}
        (cx, cy), (w, h), angle = cv2.minAreaRect(points)
        if w < h:
            w, h, angle = h, w, angle + 90
        x, y, bw, bh = cv2.boundingRect(points)
        return {"visible": True, "center_px": [round(cx, 1), round(cy, 1)],
                "long_side_px": round(w, 1), "short_side_px": round(h, 1),
                "long_axis_angle_deg_image": round(((angle + 90) % 180) - 90, 1),
                "bbox_xyxy_px": [x, y, x + bw, y + bh], "visible_pixels": int(mask.sum())}

    def annotated_jpeg(self, name: str, boxes: list[tuple[str, dict]] | None = None) -> bytes:
        if boxes is None:
            overlay = self.overlay if self.overlay_cameras is None or name in self.overlay_cameras else []
            boxes = [(role, self.entity_box(name, entity)) for role, entity in overlay]
        image = cv2.cvtColor(self.render(name), cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        def text(label: str, at: tuple[int, int], color=(0, 0, 0), scale=.38) -> None:
            cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(image, label, at, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

        for x in range(0, width, 80):
            cv2.line(image, (x, 0), (x, 8), (0, 0, 0), 1)
            text(str(x), (x + 2, 18))
        for y in range(80, height, 80):
            cv2.line(image, (0, y), (8, y), (0, 0, 0), 1)
            text(str(y), (10, y + 4))
        if name != "wrist":
            tool = self.pinhole(name).project(self.tool_pose()["position_m"])
            if tool is not None:
                cv2.drawMarker(image, tuple(round(value) for value in tool), (0, 255, 255),
                               cv2.MARKER_CROSS, 14, 1)
        for role, box in boxes:
            draw_role_box(image, role, box)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            raise RuntimeError("Cannot encode teacher view")
        return encoded.tobytes()

    def pixel_to_table(self, camera: str, u: float, v: float, z: float = TABLE_Z) -> dict:
        if not (0 <= u <= VIEW_SHAPE[1] and 0 <= v <= VIEW_SHAPE[0]):
            raise ValueError(f"Pixel must lie within the {VIEW_SHAPE[1]}x{VIEW_SHAPE[0]} image")
        point = self.pinhole(camera).ray_to_plane(u, v, z)
        if point is None:
            raise ValueError("Pixel ray does not meet that horizontal plane in front of the camera")
        return {"x_m": round(float(point[0]), 4), "y_m": round(float(point[1]), 4), "z_m": z}

    # Proprioception.
    def tool_pose(self) -> dict:
        data = self.sim.data
        axis = data.xmat[self.sim.gripper].reshape(3, 3)
        return {"position_m": [round(float(v), 4) for v in data.site_xpos[self.sim.site]],
                "jaw_axis_yaw_deg": round(math.degrees(math.atan2(axis[1, 0], axis[0, 0])), 1),
                "tool_axis_tilt_deg": round(math.degrees(math.acos(min(1., abs(axis[2, 2])))), 1)}

    def jaw_sensing(self) -> dict:
        """Fingertip gap and per-jaw touch flags (tactile-style; never names the touched piece)."""
        model, data = self.sim.model, self.sim.data
        if not hasattr(self, "_jaw_geoms"):
            def collidable(body, prefix):
                return [g for g in np.flatnonzero(model.geom_bodyid == body)
                        if model.geom(g).name.startswith(prefix)]
            self._jaw_geoms = (collidable(self.sim.gripper, "fixed_jaw_sph_tip"),
                               collidable(self.sim.moving_jaw, "moving_jaw_sph_tip"))
        fixed, moving = self._jaw_geoms
        gap = min((mujoco.mj_geomDistance(model, data, int(a), int(b), .2, None)
                   for a in fixed for b in moving), default=float("nan"))
        robot = {self.sim.gripper, self.sim.moving_jaw}
        touch = {"fixed": {"object": False, "table": False}, "moving": {"object": False, "table": False}}
        for contact in data.contact[:data.ncon]:
            for mine, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                body = model.geom_bodyid[mine]
                if body not in robot or model.geom_bodyid[other] in robot:
                    continue
                jaw = "fixed" if body == self.sim.gripper else "moving"
                kind = "table" if model.geom_bodyid[other] == 0 else "object"
                touch[jaw][kind] = True
        return {"jaw_gap_mm": round(max(gap, 0.) * 1000, 1), "jaw_touch": touch}

    def status(self) -> dict:
        state = self.sim.state()
        command = self.sim.encode(self.sim.data.ctrl[self.sim.actuators])
        return {"joints": {name: round(float(value), 2) for name, value in zip(JOINTS, state)},
                "gripper_open_pct": round(float(state[-1]), 1),
                "gripper_commanded_pct": round(float(command[-1]), 1),
                "tool": self.tool_pose(), **self.jaw_sensing(),
                "sim_time_s": round(len(self.sim.rows) / self.sim.fps, 2),
                "stopped": self.stopped}

    # Motion.
    def _require_ready(self) -> None:
        if self.stopped:
            raise RuntimeError("Stop latched; no further motion")

    def _ik(self, position: np.ndarray, yaw: float, seed: np.ndarray) -> np.ndarray:
        """Vertical-tool IK seeded at ``seed``; tries both equivalent jaw directions."""
        saved = self.sim.data.qpos.copy()
        best = None
        try:
            self.sim.data.qpos[self.sim.qadr] = seed
            for candidate in (yaw, yaw + math.pi, yaw - math.pi):
                try:
                    solution = self.sim.ik(position, candidate, position_tolerance=.0015)
                except RuntimeError:
                    continue
                jump = float(np.max(np.abs(solution[:5] - seed[:5])))
                if best is None or jump < best[0]:
                    best = (jump, solution)
        finally:
            self.sim.data.qpos[:] = saved
        if best is None:
            raise ValueError(f"Unreachable with a vertical gripper: {np.round(position, 4).tolist()}")
        return best[1]

    def _check_clearance(self, joints: np.ndarray) -> None:
        sim = self.sim
        sim.scratch.qpos[:] = sim.data.qpos
        sim.scratch.qpos[sim.qadr[:5]] = joints[:5]
        mujoco.mj_forward(sim.model, sim.scratch)
        clearance = robot_table_clearance(sim.model, sim.scratch)
        if clearance["minimum_clearance_m"] < 0:
            raise ValueError(f"Planned pose would put {clearance['limiting_body']} into the table")

    def _plan(self, goal: np.ndarray, yaw: float) -> tuple[list[np.ndarray], str]:
        """Straight Cartesian waypoints; joint-space interpolation when the tool starts tilted."""
        sim = self.sim
        start = sim.data.site_xpos[sim.site].copy()
        pose = self.tool_pose()
        current_yaw = math.radians(pose["jaw_axis_yaw_deg"])
        turn = (yaw - current_yaw + math.pi / 2) % math.pi - math.pi / 2
        count = max(1, math.ceil(max(np.linalg.norm(goal - start) / WAYPOINT_M, abs(turn) / .15)))
        current = sim.data.qpos[sim.qadr].copy()
        if pose["tool_axis_tilt_deg"] <= 8:
            seed, plan = current, []
            try:
                for index in range(1, count + 1):
                    fraction = index / count
                    solution = self._ik(start + (goal - start) * fraction,
                                        current_yaw + turn * fraction, seed)
                    if float(np.max(np.abs(solution[:5] - seed[:5]))) > math.radians(35):
                        raise ValueError("discontinuous")
                    self._check_clearance(solution)
                    plan.append(solution)
                    seed = solution
                return plan, "cartesian"
            except ValueError as error:
                if "table" in str(error):
                    raise
        final = self._ik(goal, yaw, current)
        steps = max(count, math.ceil(float(np.max(np.abs(final[:5] - current[:5]))) / math.radians(5)))
        plan = [current + (final - current) * index / steps for index in range(1, steps + 1)]
        for joints in plan:
            self._check_clearance(joints)
        return plan, "joint"

    def _execute(self, joints: list[np.ndarray], seconds: list[float], phase: str) -> None:
        sim = self.sim
        previous = sim.data.ctrl[sim.actuators].copy()
        for target, duration in zip(joints, seconds):
            steps = max(1, math.ceil(duration * sim.fps))
            for index in range(1, steps + 1):
                sim.step(previous + (target - previous) * index / steps, phase)
            previous = target
        for _ in range(3):
            sim.step(previous, phase)

    def move_to(self, x: float, y: float, z: float, yaw_deg: float, speed_m_s: float = .05,
                phase: str = "move_to") -> dict:
        self._require_ready()
        for value, (low, high), axis in zip((x, y, z), WORKSPACE.values(), "xyz"):
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{axis}={value} outside workspace [{low}, {high}] m")
        if not math.isfinite(yaw_deg) or not 0 < speed_m_s <= MAX_SPEED_M_S:
            raise ValueError(f"Yaw must be finite and speed in (0, {MAX_SPEED_M_S}] m/s")
        goal = np.array([x, y, z])
        start_frame = len(self.sim.rows)
        distance = float(np.linalg.norm(goal - self.sim.data.site_xpos[self.sim.site]))
        plan, mode = self._plan(goal, math.radians(yaw_deg))
        gripper = self.sim.data.ctrl[self.sim.actuators[-1]]
        for joints in plan:
            joints[-1] = gripper
        self._execute(plan, [max(distance / len(plan) / speed_m_s, .1)] * len(plan), phase)
        reached = np.asarray(self.tool_pose()["position_m"])
        return {"requested_m": goal.round(4).tolist(), "reached": self.tool_pose(), "path": mode,
                "position_error_m": round(float(np.linalg.norm(reached - goal)), 4),
                "frames": [start_frame, len(self.sim.rows)],
                "note": ("Large error means the arm was obstructed or the tool was pressed against "
                         "something." if np.linalg.norm(reached - goal) > .006 else "reached")}

    def set_gripper(self, open_pct: float, seconds: float = .6) -> dict:
        self._require_ready()
        if not math.isfinite(open_pct) or not 0 <= open_pct <= 100 or not .2 <= seconds <= 3:
            raise ValueError("Gripper opening must be 0-100 percent over 0.2-3 seconds")
        start_frame = len(self.sim.rows)
        target = self.sim.data.ctrl[self.sim.actuators].copy()
        low, high = self.sim.limits[-1]
        target[-1] = low + open_pct / 100 * (high - low)
        self._execute([target], [seconds], "gripper")
        measured = float(self.sim.state()[-1])
        return {"commanded_pct": open_pct, "measured_pct": round(measured, 1),
                "frames": [start_frame, len(self.sim.rows)],
                "note": ("Gripper stalled away from command: something may be between the jaws."
                         if abs(measured - open_pct) > 4 else "Gripper reached command.")}

    def lift(self, dz_m: float, speed_m_s: float = .04) -> dict:
        pose = self.tool_pose()
        x, y, z = pose["position_m"]
        return self.move_to(x, y, min(z + dz_m, WORKSPACE["z"][1]), pose["jaw_axis_yaw_deg"],
                            speed_m_s, phase="lift")

    def push(self, start_xy: tuple[float, float], end_xy: tuple[float, float], z: float,
             yaw_deg: float, speed_m_s: float = .03) -> dict:
        """Closed-gripper straight push at height ``z`` with approach and retreat 4 cm above."""
        if float(np.linalg.norm(np.subtract(end_xy, start_xy))) > .15:
            raise ValueError("Push stroke is limited to 15 cm")
        start_frame = len(self.sim.rows)
        results = [self.set_gripper(0.)]
        results.append(self.move_to(*start_xy, z + .04, yaw_deg, phase="push_approach"))
        results.append(self.move_to(*start_xy, z, yaw_deg, .03, phase="push_lower"))
        results.append(self.move_to(*end_xy, z, yaw_deg, speed_m_s, phase="push"))
        results.append(self.move_to(*end_xy, z + .04, yaw_deg, phase="push_retreat"))
        return {"steps": results, "frames": [start_frame, len(self.sim.rows)]}

    def stop(self) -> dict:
        self.stopped = True
        return {"stopped": True}
