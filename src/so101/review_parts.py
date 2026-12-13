"""Sample catalog parts for review: visual vs collision renders, drop videos and QC flags.

Drop videos are recorded from a fresh run of ``lego_parts_catalog.qualify`` itself (a frame
hook on ``mujoco.mj_step``), and the fresh final poses are compared with the qualification
stored in the catalog.
"""
from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101 import lego_parts_catalog
from so101.review_piles import H264Writer, close_up_clipping

VIEWS = ((35., -30.), (125., -30.), (35., 60.), (0., -89.))
ORIENTATIONS = ("upright", "on side (x +90 deg)", "upside down (x 180 deg)")


def sample_parts(catalog: dict, count: int, seed: int) -> list[dict]:
    """Deterministically sample verified parts, spread round-robin across families."""
    verified = [part for part in catalog["parts"] if part.get("status") == "verified"]
    rng = np.random.default_rng(seed)
    families: dict[str, list[dict]] = {}
    for part in verified:
        families.setdefault(part.get("family", "other"), []).append(part)
    for parts in families.values():
        rng.shuffle(parts)
    order = sorted(families)
    rng.shuffle(order)
    chosen = []
    while len(chosen) < min(count, len(verified)):
        for family in order:
            if families[family] and len(chosen) < count:
                chosen.append(families[family].pop())
    return chosen


def _camera(center, radius, azimuth, elevation) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = center
    camera.distance, camera.azimuth, camera.elevation = radius * 3.2, azimuth, elevation
    return camera


def geometry_views(path: Path, size: tuple[int, int] = (240, 240)) -> tuple[np.ndarray, dict]:
    """Render visual (group 2) and collision (group 3, made opaque) rows from three views."""
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    close_up_clipping(model)
    visual = [g for g in range(model.ngeom) if model.geom_group[g] == 2]
    collision = [g for g in range(model.ngeom) if model.geom_group[g] == 3]

    def world_bounds(geoms):
        lows, highs = [], []
        for geom in geoms:
            mesh = int(model.geom_dataid[geom])
            start, number = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            points = (model.mesh_vert[start:start + number] @ data.geom_xmat[geom].reshape(3, 3).T
                      + data.geom_xpos[geom])
            lows.append(points.min(axis=0))
            highs.append(points.max(axis=0))
        return np.min(lows, axis=0), np.max(highs, axis=0)

    visual_bounds = world_bounds(visual)
    collision_bounds = world_bounds(collision)
    model.geom_rgba[collision] = [.15, .55, .95, 1.]
    model.geom_rgba[visual, :3] = [.85, .3, .12]
    center = (visual_bounds[0] + visual_bounds[1]) / 2
    radius = float(np.linalg.norm(visual_bounds[1] - visual_bounds[0])) / 2
    renderer = mujoco.Renderer(model, height=size[0], width=size[1])
    option = mujoco.MjvOption()
    rows = []
    try:
        for group, label in ((2, "visual mesh"), (3, "collision prisms")):
            option.geomgroup[:] = 0
            option.geomgroup[group] = 1
            tiles = []
            for azimuth, elevation in VIEWS:
                renderer.update_scene(data, camera=_camera(center, radius, azimuth, elevation),
                                      scene_option=option)
                tile = renderer.render().copy()
                cv2.putText(tile, f"{label} az{azimuth:.0f} el{elevation:.0f}", (6, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, (235, 235, 235), 1, cv2.LINE_AA)
                tiles.append(tile)
            rows.append(np.hstack(tiles))
    finally:
        renderer.close()
    return np.vstack(rows), {
        "visual_bounds_m": [value.tolist() for value in visual_bounds],
        "collision_bounds_m": [value.tolist() for value in collision_bounds],
        "visual_geoms": len(visual), "collision_geoms": len(collision),
    }


class DropRecorder:
    """Write one video per ``MjData`` stepped inside ``qualify``."""

    def __init__(self, directory: Path, stem: str, center, radius, fps: int = 30):
        self.directory, self.stem, self.fps = directory, stem, fps
        self.camera = _camera(center, max(radius, .006) * 1.3, 35., -20.)
        self.data_id = None
        self.writer = None
        self.renderer = None
        self.videos: list[str] = []
        self.next_time = 0.

    def _start(self, model, data):
        self._finish()
        index = len(self.videos)
        name = f"{self.stem}-drop{index}.mp4"
        self.videos.append(name)
        self.writer = H264Writer(self.directory / f"{name}.partial.mp4", fps=self.fps, width=320, height=240)
        if self.renderer is None:
            close_up_clipping(model)
            model.vis.headlight.ambient[:] = .45
            model.vis.headlight.diffuse[:] = .7
            self.renderer = mujoco.Renderer(model, height=240, width=320)
        self.data_id, self.next_time = id(data), 0.

    def _finish(self):
        if self.writer is not None:
            self.writer.close()
            name = self.videos[-1]
            partial = self.directory / f"{name}.partial.mp4"
            partial.chmod(0o644)
            partial.replace(self.directory / name)
            self.writer = None

    def capture(self, model, data):
        if id(data) != self.data_id:
            self._start(model, data)
        if data.time + 1e-12 < self.next_time:
            return
        self.next_time = data.time + 1. / self.fps
        self.camera.lookat[:2] = data.qpos[:2]
        self.renderer.update_scene(data, camera=self.camera)
        frame = self.renderer.render().copy()
        label = ORIENTATIONS[len(self.videos) - 1] if len(self.videos) <= 3 else ""
        cv2.putText(frame, f"{label} t={data.time:.2f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (235, 235, 235), 1, cv2.LINE_AA)
        self.writer.write(frame)

    @contextlib.contextmanager
    def attached(self):
        original = mujoco.mj_step

        def step(model, data, *args, **kwargs):
            result = original(model, data, *args, **kwargs)
            self.capture(model, data)
            return result

        mujoco.mj_step = step
        try:
            yield self
        finally:
            mujoco.mj_step = original
            self._finish()
            if self.renderer is not None:
                self.renderer.close()


def flags(entry: dict, views: dict, fresh: dict | None) -> list[dict]:
    """Simple derived QC flags; ``level`` is info, warn or fail."""
    result = []
    visual_low, visual_high = (np.asarray(value) for value in views["visual_bounds_m"])
    collision_low, collision_high = (np.asarray(value) for value in views["collision_bounds_m"])
    bound_gap = float(max(np.abs(visual_low - collision_low).max(), np.abs(visual_high - collision_high).max()))
    result.append({"name": "collision vs visual bounds", "value_mm": bound_gap * 1000,
                   "level": "warn" if bound_gap > .0005 else "info",
                   "detail": "Largest bounding-box face offset between collision prisms and visual mesh"})
    dimensions = np.asarray(entry["dimensions_m"])
    volume = entry["physics"]["volume_m3"]
    fill = volume / float(np.prod(dimensions))
    result.append({"name": "solid fill of bounding box", "value": fill, "level": "info",
                   "detail": "Closed-surface volume / bounding-box volume; low means hollow or "
                             "irregular (mass uses this volume)"})
    method = entry["qualification"]["cavity_fidelity"]
    result.append({"name": "cavities", "value": "open (thin surface shell)"
                   if not method.get("whole_part_convex_hull") else "filled (convex hull)",
                   "level": "info",
                   "detail": f"{method['method']}, ±{method['maximum_surface_offset_m'] * 1000:.2f} mm shell"})
    if views["collision_geoms"] != entry["geometry"]["visual_triangles"]:
        result.append({"name": "collision prism count", "level": "warn",
                       "value": views["collision_geoms"],
                       "detail": f"expected one per visual triangle ({entry['geometry']['visual_triangles']})"})
    runs = entry["qualification"]["settling_runs"]
    worst_penetration = max(run["max_penetration_m"] for run in runs)
    result.append({"name": "max table penetration", "value_mm": worst_penetration * 1000,
                   "level": "warn" if worst_penetration > .0005 else "info",
                   "detail": "Qualification fails above 1 mm"})
    worst_speed = max(run["final_velocity_norm"] for run in runs)
    result.append({"name": "final speed after 3 s", "value": worst_speed,
                   "level": "warn" if worst_speed > .002 else "info",
                   "detail": "Qualification fails above 0.02"})
    if fresh is not None:
        result.append({"name": "fresh qualify() reproduces catalog", "value": fresh["max_final_qpos_diff"],
                       "level": "info" if fresh["max_final_qpos_diff"] < 1e-6 else "warn",
                       "detail": "Max final-pose difference of this machine's re-run vs stored runs"})
    return result


def review_part(entry: dict, pieces_root: Path, output: Path) -> dict:
    stem = entry["part_id"]
    image, views = geometry_views(pieces_root / entry["mjcf"])
    path = output / f"{stem}-geometry.png"
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    path.chmod(0o644)
    low, high = (np.asarray(value) for value in views["visual_bounds_m"])
    center = [0., 0., float(high[2] - low[2]) / 2]
    recorder = DropRecorder(output, stem, center, float(np.linalg.norm(high - low)) / 2)
    stored = entry["qualification"]
    fresh_summary = None
    try:
        with recorder.attached():
            fresh = lego_parts_catalog.qualify(pieces_root, entry)
        differences = [float(np.max(np.abs(np.asarray(a["final_qpos"]) - np.asarray(b["final_qpos"]))))
                       for a, b in zip(fresh["settling_runs"], stored["settling_runs"])]
        fresh_summary = {"passed": True, "max_final_qpos_diff": max(differences)}
    except ValueError as error:
        fresh_summary = {"passed": False, "error": str(error), "max_final_qpos_diff": math.inf}
    runs = [{key: run[key] for key in ("initial_quaternion", "maximum_table_contacts", "final_table_contacts",
                                       "final_velocity_norm", "table_contact_steps", "max_penetration_m")}
            | {"orientation": ORIENTATIONS[index], "final_height_m": run["final_qpos"][2]}
            for index, run in enumerate(stored["settling_runs"])]
    return {
        "part_id": stem, "description": entry.get("description"), "family": entry.get("family"),
        "decoration": entry.get("decoration"), "dimensions_mm": [value * 1000 for value in entry["dimensions_m"]],
        "mass_g": entry["physics"]["mass_kg"] * 1000, "volume_mm3": entry["physics"]["volume_m3"] * 1e9,
        "visual_triangles": entry["geometry"]["visual_triangles"],
        "collision_method": entry["geometry"]["collision_method"],
        "geometry_image": path.name, "drop_videos": recorder.videos[:3], "runs": runs,
        "qualification_version": stored.get("version"), "limitations": stored.get("limitations", []),
        "fresh_qualification": fresh_summary if math.isfinite(fresh_summary["max_final_qpos_diff"])
        else {key: value for key, value in fresh_summary.items() if key != "max_final_qpos_diff"},
        "flags": flags(entry, views, fresh_summary if fresh_summary.get("passed") else None),
    }


def load_catalog_json(pieces_root: Path) -> dict:
    return json.loads((pieces_root / "catalog.json").read_text())
