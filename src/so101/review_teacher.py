"""Re-render a scripted/teacher run video with target-piece and goal boxes.

The run's ``frames.jsonl`` records the full MuJoCo ``qpos`` of every video frame, so the
overview panel is re-rendered from those exact states with the pile's ``model.mjb`` (same
free camera as ``sim_skills.RecordingSimulation``) and boxed via ``review_overlay``. The wrist
panel is the saved observation image, unchanged. A model/state mismatch raises instead of
rendering an approximate scene.
"""
from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np

from so101 import review_overlay
from so101.sim_skills import VIDEO_CAMERA, VIDEO_SHAPE, free_camera


def task_goal(episode: dict) -> dict | None:
    """The goal of the task the run was graded on, if its task file names one."""
    source = Path(str(episode.get("source", "")).split(":", 1)[0])
    tasks = source.parent if source.parent.name == "tasks" else None
    for path in sorted(tasks.glob("task_*.json")) if tasks and tasks.is_dir() else []:
        task = json.loads(path.read_text())
        if task.get("task_id") == episode.get("task_id") or task.get("id") == episode.get("task_id"):
            return (task.get("tags") or {}).get("goal")
    return None


def render_boxed_run(run: Path, model_path: Path, output: Path) -> dict:
    """Write ``output`` as [wrist observation | boxed overview]; return a small summary."""
    episode = json.loads((run / "episode.json").read_text())
    rows = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines() if line.strip()]
    model = mujoco.MjModel.from_binary_path(str(model_path))
    if rows and len(rows[0]["qpos"]) != model.nq:
        raise ValueError(f"{model_path} has nq={model.nq}, run recorded {len(rows[0]['qpos'])}")
    extent = max(float(model.stat.extent), 1e-6)
    model.vis.map.znear, model.vis.map.zfar = .003 / extent, 20. / extent
    data = mujoco.MjData(model)
    goal = task_goal(episode)
    fps = float(episode.get("fps") or 10)
    output.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(output), "w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=int(round(fps)))
    stream.width, stream.height, stream.pix_fmt = 2 * VIDEO_SHAPE[1], VIDEO_SHAPE[0], "yuv420p"
    camera = free_camera(VIDEO_CAMERA)
    try:
        with mujoco.Renderer(model, height=VIDEO_SHAPE[0], width=VIDEO_SHAPE[1]) as renderer:
            for index, row in enumerate(rows):
                data.qpos[:] = row["qpos"]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                boxes = review_overlay.task_boxes(model, data, episode.get("target"), goal)
                side = review_overlay.draw(renderer.render().copy(), renderer, boxes)
                wrist = cv2.imread(str(run / row["image"])) if row.get("image") else None
                wrist = (cv2.cvtColor(cv2.resize(wrist, VIDEO_SHAPE[::-1]), cv2.COLOR_BGR2RGB)
                         if wrist is not None else np.zeros((*VIDEO_SHAPE, 3), np.uint8))
                frame = np.ascontiguousarray(np.hstack([wrist, side]))
                label = f"{episode.get('producer', run.name)} | {index / fps:5.1f}s | {row.get('phase', '')}"
                cv2.putText(frame, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return {"frames": len(rows), "goal_boxed": goal is not None, "target": episode.get("target")}
