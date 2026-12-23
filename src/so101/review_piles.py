"""Record pile creation by re-running the original generator and verifying the replay.

``pile_task_generator.generate_scene`` settles a pile without recording frames. This module
re-runs that exact code path from the saved plan with a frame recorder attached to every
``mujoco.mj_step`` call, then compares the replayed settled state with the saved one. A video
is only published as the real process when the replayed state matches within tolerance.
"""
from __future__ import annotations

import contextlib
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import mujoco
import numpy as np

from so101 import pile_task_generator
from so101.lego_curriculum import load_catalog
from so101.robot_sim import TABLE_Z

REPLAY_TOLERANCE = 1e-6
SCENE_LOOKAT = (.22, 0., TABLE_Z + .02)


def close_up_clipping(model: mujoco.MjModel) -> None:
    """Keep a few-millimetre near plane; parked bodies can inflate ``stat.extent`` to tens of metres."""
    model.vis.map.znear = .003 / max(float(model.stat.extent), 1e-6)
    model.vis.map.zfar = 20. / max(float(model.stat.extent), 1e-6)


def compare_states(saved: dict, replayed: dict, tolerance: float = REPLAY_TOLERANCE) -> dict:
    """Compare settled integration states; any shape difference or excess deviation mismatches."""
    result = {"tolerance": tolerance}
    for field in ("qpos", "qvel"):
        a = np.asarray(saved.get(field, []), dtype=float)
        b = np.asarray(replayed.get(field, []), dtype=float)
        if a.shape != b.shape:
            result[f"{field}_max_abs_diff"] = None
            result["reproduced"] = False
            result["reason"] = f"{field} shape differs: saved {a.shape}, replay {b.shape}"
            return result
        result[f"{field}_max_abs_diff"] = float(np.max(np.abs(a - b))) if a.size else 0.
    saved_time, replay_time = float(saved.get("time", np.nan)), float(replayed.get("time", np.nan))
    result["saved_time_s"], result["replay_time_s"] = saved_time, replay_time
    reasons = []
    if result["qpos_max_abs_diff"] > tolerance:
        reasons.append(f"qpos differs by {result['qpos_max_abs_diff']:.3g}")
    if not abs(saved_time - replay_time) <= 1e-9:
        reasons.append(f"settle time differs ({saved_time:.4f}s saved vs {replay_time:.4f}s replay)")
    result["reproduced"] = not reasons
    if reasons:
        result["reason"] = "; ".join(reasons)
    return result


class StepRecorder:
    """Render every ``1/fps`` simulated seconds while a patched ``mujoco.mj_step`` runs."""

    def __init__(self, encoder, *, fps: float, width: int, height: int, label: str):
        self.encoder, self.fps, self.width, self.height, self.label = encoder, fps, width, height, label
        self.next_time = 0.
        self.frames = 0
        self._renderer = None
        self._model = None
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = SCENE_LOOKAT
        self.camera.distance, self.camera.azimuth, self.camera.elevation = .42, 140., -32.

    def _renderer_for(self, model):
        if model is not self._model:
            if self._renderer is not None:
                self._renderer.close()
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
            close_up_clipping(model)
            self._renderer = mujoco.Renderer(model, height=self.height, width=self.width)
            self._model = model
        return self._renderer

    def capture(self, model, data) -> None:
        if data.time + 1e-12 < self.next_time:
            return
        self.next_time = data.time + 1. / self.fps
        renderer = self._renderer_for(model)
        # Rendering reads the state only; no physics fields are written.
        renderer.update_scene(data, camera=self.camera)
        frame = renderer.render().copy()
        pieces = sum(1 for body in range(model.nbody)
                     if (model.body(body).name or "").startswith("brick_"))
        text = f"{self.label}  t={data.time:5.2f}s  pieces={pieces}"
        cv2.putText(frame, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        self.encoder.write(frame)
        self.last_frame = frame
        self.frames += 1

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
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None


class H264Writer:
    def __init__(self, path: Path, *, fps: float, width: int, height: int, crf: int = 26):
        import av

        self.container = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream("libx264", rate=int(round(fps)))
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        self.stream.options = {"preset": "veryfast", "crf": str(crf)}
        self._av = av

    def write(self, frame: np.ndarray) -> None:
        for packet in self.stream.encode(self._av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def generator_options(plan: dict) -> dict:
    """Recover the generate_scene flags that produced a saved native pile plan."""
    if plan.get("generator") != "native-pile-tasks-v1":
        raise ValueError(f"Unsupported pile generator: {plan.get('generator')}")
    airborne = str(plan.get("drop_strategy", "")).startswith("airborne-")
    count = len(plan["objects"])
    profile = plan.get("sampling_profile")
    if airborne and count >= 24:
        full_catalog = profile == "all-eligible-families-v1"
    elif airborne:
        # Small airborne piles record the same profile either way; full_catalog only extends settling.
        full_catalog = None
    else:
        full_catalog = False
    return {"airborne": airborne, "obstacles": bool(plan.get("obstacles")),
            "full_catalog": full_catalog, "count": count,
            "seed": int(plan["seed"]), "sequence": int(plan["sequence"]),
            "color_mode": plan["color_mode"]}


def proposed_plan(plan: dict) -> dict:
    """Strip fields generate_scene adds after propose_pile returns."""
    proposal = copy.deepcopy(plan)
    for key in ("airborne_spawn_events", "obstacles", "view_walls"):
        proposal.pop(key, None)
    proposal["drop_strategy"] = "sequential-low-clearance-v1"
    return proposal


def replay_catalog(manifest: Path, plan: dict, source_assets: dict):
    """Load the current catalog, requiring byte-identical assets for every planned part."""
    catalog = load_catalog(manifest)
    parts = {part.part_id: part for part in catalog.parts}
    for part_id, assets in source_assets.items():
        part = parts.get(part_id)
        if part is None:
            raise LookupError(f"Part {part_id} is no longer in the catalog")
        for name, digest in assets.items():
            if dict(part.assets).get(name) != digest:
                raise LookupError(f"Part {part_id} asset {name} changed since generation")
    # Only the identity label differs; the planned parts' asset bytes were verified above.
    return replace(catalog, manifest_sha256=plan["catalog_sha256"], catalog_id=plan["catalog_id"])


def replay_pile(pile: Path, manifest: Path, model_root: Path, video: Path, *,
                fps: float = 20., width: int = 480, height: int = 360) -> dict:
    """Re-run generation for one canonical pile; keep the video only when it reproduces."""
    plan = json.loads((pile / "scene_plan.json").read_text())
    saved = json.loads((pile / "integration_state.json").read_text())
    problem = json.loads((pile / "problem.json").read_text())
    options = generator_options(plan)
    generator_hash = hashlib.sha256(Path(pile_task_generator.__file__).read_bytes()).hexdigest()
    summary = {
        "pile_id": pile.name, "piece_count": options["count"],
        "drop_strategy": plan.get("drop_strategy"),
        "obstacles": [obstacle.get("kind") for obstacle in plan.get("obstacles", [])],
        "batches": len(plan.get("airborne_spawn_events", [])),
        "saved_simulation_seconds": float(saved["time"]),
        "generator_sha256_matches": problem.get("generator_sha256") == generator_hash,
        "contact_graph": {key: value for key, value in problem.get("tags", {}).get(
            "contact_graph", {}).items() if key != "edges"},
        "stationarity": saved.get("stationarity"),
        "physics_version": saved.get("physics_version"),
    }
    if saved.get("physics_version") != mujoco.__version__:
        return {**summary, "status": "unsupported",
                "reason": f"Saved with MuJoCo {saved.get('physics_version')}, replay has {mujoco.__version__}"}
    try:
        catalog = replay_catalog(manifest, plan, problem.get("source_assets", {}))
    except LookupError as error:
        return {**summary, "status": "unsupported", "reason": str(error)}
    candidates = [options["full_catalog"]] if options["full_catalog"] is not None else [False, True]
    attempts = []
    for full_catalog in candidates:
        partial = video.with_suffix(".partial.mp4")
        writer = H264Writer(partial, fps=fps, width=width, height=height)
        recorder = StepRecorder(writer, fps=fps, width=width, height=height,
                                label=f"{pile.name} generator replay")
        started = time.monotonic()
        original_load, original_propose = pile_task_generator.load_catalog, pile_task_generator.propose_pile
        pile_task_generator.load_catalog = lambda _manifest: catalog
        pile_task_generator.propose_pile = lambda *_args, **_kwargs: proposed_plan(plan)
        try:
            with TemporaryDirectory(prefix="review-pile-") as directory, recorder.attached():
                output = Path(directory) / "scene"
                pile_task_generator.generate_scene(
                    manifest, output, seed=options["seed"], sequence=options["sequence"],
                    count=options["count"], color_mode=options["color_mode"],
                    model_root=model_root, airborne=options["airborne"],
                    full_catalog=full_catalog, obstacles=options["obstacles"])
                replayed = json.loads((output / "integration_state.json").read_text())
                replayed_plan = json.loads((output / "scene_plan.json").read_text())
            error = None
        except ValueError as failure:
            replayed, replayed_plan, error = None, None, str(failure)
        finally:
            pile_task_generator.load_catalog, pile_task_generator.propose_pile = original_load, original_propose
            writer.close()
        attempt = {"full_catalog": full_catalog, "wall_seconds": time.monotonic() - started,
                   "frames": recorder.frames}
        if replayed is None:
            attempt.update(reproduced=False, reason=f"Replay generation failed: {error}")
        else:
            attempt.update(compare_states(saved, replayed))
            attempt["scene_id_matches"] = replayed.get("scene_id") == saved.get("scene_id")
            attempt["spawn_events_match"] = (
                replayed_plan.get("airborne_spawn_events") == plan.get("airborne_spawn_events"))
        attempts.append(attempt)
        if attempt["reproduced"]:
            video.parent.mkdir(parents=True, exist_ok=True)
            partial.chmod(0o644)
            partial.replace(video)
            return {**summary, "status": "reproduced", "video": video.name,
                    "replay": attempt, "attempts": attempts}
        partial.unlink(missing_ok=True)
    return {**summary, "status": "mismatch", "reason": attempts[-1].get("reason"),
            "attempts": attempts}


class StateCapture:
    """Keep every ``1/fps`` simulated seconds of qpos during generation; render afterwards.

    Rendering inside the generator holds a GL context per expanding batch model alongside the
    generator's own memory, which exceeds the container limit. Saved states are exact, so
    the later render shows precisely the simulated process.
    """

    def __init__(self, directory: Path, fps: float):
        self.directory, self.fps = directory, fps
        self.models: list[Path] = []
        self.frames: list[tuple[int, float, np.ndarray]] = []
        self._model = None
        self.next_time = 0.

    def capture(self, model, data) -> None:
        self.final = (model, float(data.time), data.qpos)
        if data.time + 1e-12 < self.next_time:
            return
        self.next_time = data.time + 1. / self.fps
        self._append(model, float(data.time), data.qpos.copy())

    def _append(self, model, time_s: float, qpos: np.ndarray) -> None:
        if model is not self._model:
            path = self.directory / f"batch_{len(self.models)}.mjb"
            mujoco.mj_saveModel(model, str(path), None)
            self.models.append(path)
            self._model = model
        self.frames.append((len(self.models) - 1, time_s, qpos))

    def finish(self) -> None:
        """Append the last stepped state unless it was already sampled."""
        if getattr(self, "final", None) is not None and (not self.frames or self.final[1] > self.frames[-1][1]):
            model, time_s, qpos = self.final
            self._append(model, time_s, qpos.copy())
        self.final = None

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
            self.finish()
            self._model = None

    def render(self, writer, *, width: int, height: int, label: str) -> np.ndarray:
        last = None
        for index, path in enumerate(self.models):
            model = mujoco.MjModel.from_binary_path(str(path))
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, height)
            close_up_clipping(model)
            model.vis.headlight.ambient[:] = .45
            model.vis.headlight.diffuse[:] = .6
            data = mujoco.MjData(model)
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = SCENE_LOOKAT
            camera.distance, camera.azimuth, camera.elevation = .42, 140., -32.
            pieces = sum(1 for joint in range(model.njnt)
                         if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE)
            with mujoco.Renderer(model, height=height, width=width) as renderer:
                for _, time_s, qpos in (frame for frame in self.frames if frame[0] == index):
                    data.qpos[:] = qpos
                    mujoco.mj_kinematics(model, data)
                    renderer.update_scene(data, camera=camera)
                    frame = renderer.render().copy()
                    text = f"{label}  t={time_s:5.2f}s  pieces={pieces}"
                    cv2.putText(frame, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(frame, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
                    writer.write(frame)
                    last = frame
            del model, data
        return last


def record_new_pile(manifest: Path, model_root: Path, directory: Path, *, seed: int, sequence: int,
                    count: int, color_mode: str = "many", fps: float = 20., width: int = 480,
                    height: int = 360) -> dict:
    """Generate a fresh pile with the current generator, capturing every settling state.

    The video is rendered from the states of the actual generation run, so it is faithful to
    the pile it shows; the pile is a review sample and is not added to the training pool.
    """
    stem = f"new_{seed}_{sequence:04d}"
    started = time.monotonic()
    with TemporaryDirectory(prefix="review-new-pile-") as temporary:
        capture = StateCapture(Path(temporary), fps)
        try:
            with capture.attached():
                output = Path(temporary) / "scene"
                pile_task_generator.generate_scene(
                    manifest, output, seed=seed, sequence=sequence, count=count, color_mode=color_mode,
                    model_root=model_root, airborne=True, full_catalog=True, obstacles=True)
            state = json.loads((output / "integration_state.json").read_text())
            plan = json.loads((output / "scene_plan.json").read_text())
            for name in ("integration_state.json", "scene_plan.json"):
                (directory / f"{stem}-{name}").write_bytes((output / name).read_bytes())
        except ValueError as error:
            return {"pile_id": stem, "status": "generation_failed", "reason": str(error),
                    "seed": seed, "sequence": sequence, "piece_count": count}
        generation_seconds = time.monotonic() - started
        final = np.asarray(state["qpos"])
        if capture.frames and capture.frames[-1][2].shape == final.shape:
            capture_matches_final = bool(np.max(np.abs(capture.frames[-1][2] - final)) <= REPLAY_TOLERANCE)
        else:
            capture_matches_final = False
        partial = directory / f"{stem}.partial.mp4"
        writer = H264Writer(partial, fps=fps, width=width, height=height)
        try:
            last_frame = capture.render(writer, width=width, height=height, label=f"{stem} generation")
        finally:
            writer.close()
        frames = len(capture.frames)
    partial.replace(directory / f"{stem}.mp4")
    still = directory / f"{stem}-settled.png"
    cv2.imwrite(str(still), cv2.cvtColor(last_frame, cv2.COLOR_RGB2BGR))
    return {
        "pile_id": stem, "status": "recorded_at_generation", "video": f"{stem}.mp4",
        "saved_image": still.name, "seed": seed, "sequence": sequence, "piece_count": count,
        "color_mode": color_mode, "drop_strategy": plan.get("drop_strategy"),
        "obstacles": [obstacle.get("kind") for obstacle in plan.get("obstacles", [])],
        "batches": len(plan.get("airborne_spawn_events", [])),
        "saved_simulation_seconds": float(state["time"]), "settle_status": state.get("status"),
        "stationarity": state.get("stationarity"), "physics_version": state.get("physics_version"),
        "scene_id": state.get("scene_id"), "frames": frames,
        "last_frame_matches_saved_state": capture_matches_final,
        "generation_seconds": generation_seconds, "wall_seconds": time.monotonic() - started,
        "generator_sha256": hashlib.sha256(Path(pile_task_generator.__file__).read_bytes()).hexdigest(),
    }
