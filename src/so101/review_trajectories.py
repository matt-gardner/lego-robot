"""Index SFT grasp-window trajectories and render review videos from their recorded physics.

Each trajectory trace records the exact MuJoCo ``pre_qpos``/``post_qpos`` at every control
step, so the overview and wrist previews are rendered from recorded states, not re-simulated.
Where the trajectory was admitted with path-traced wrist observations, those exact training
frames are shown beside the cheap MuJoCo previews.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101 import review_overlay
from so101.collection_sources import collection_sources
from so101.review_piles import H264Writer, close_up_clipping

LEGACY_DATA_PREFIX = "/mnt/dockyard/lego-robot-data/piles/"
PANEL = (240, 320)


CANONICAL_PILES_MARKER = "/lego-canonical/piles/"


def remap(path: str, piles_root: Path) -> Path:
    """Map historical or other-host absolute data paths onto the canonical piles directory."""
    if path.startswith(LEGACY_DATA_PREFIX):
        return piles_root / path[len(LEGACY_DATA_PREFIX):]
    if CANONICAL_PILES_MARKER in path:
        return piles_root / path.split(CANONICAL_PILES_MARKER, 1)[1]
    return Path(path)


def window_collection_episodes(sft: Path) -> dict[str, tuple[Path, str]]:
    """Rendered grasp-window episodes by trace hash, with their collection's review state.

    A complete collection is "admitted" only when its sibling admission.json grants
    training_admission; otherwise its episodes still need a human spot check.
    """
    found = {}
    for path in sorted(sft.glob("**/collection/collection.json")):
        report = json.loads(path.read_text())
        if report.get("kind") != "grasp-window-sft-v1" or report.get("status") != "complete":
            continue
        admission = path.with_name("admission.json")
        granted = admission.is_file() and json.loads(admission.read_text()).get("training_admission")
        state = "admitted" if granted else "needs_spot_check"
        for source in collection_sources(path.parent, report):
            episode = Path(source)
            meta = json.loads((episode / "episode.json").read_text())
            found[meta["trace_sha256"]] = (episode, state)
    return found


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pile_index(piles_root: Path) -> dict[str, str]:
    scenes = {}
    for problem in sorted(piles_root.glob("pile_*/problem.json")):
        scenes[json.loads(problem.read_text())["scene_id"]] = problem.parent.name
    return scenes


def task_key(piles_root: Path, pile: str | None, task_id: str) -> str | None:
    if pile is None:
        return None
    for path in sorted((piles_root / pile / "tasks").glob("task_*.json")):
        if json.loads(path.read_text()).get("task_definition", {}).get("task_id") == task_id:
            return path.stem
    return None


def discover(piles_root: Path) -> list[dict]:
    """Return one record per distinct recorded trajectory trace under ``piles/sft``."""
    sft = piles_root / "sft"
    admitted = set()
    for admission in sft.glob("*/qualified-collection-*/admission.json"):
        data = json.loads(admission.read_text())
        if data.get("training_admission"):
            admitted.update(remap(item["admission"], piles_root).parent / "episode"
                            for item in data.get("episode_admissions", []))
    episodes = {}
    for episode in sorted(sft.glob("**/episode/episode.json")):
        meta = json.loads(episode.read_text())
        episodes.setdefault(meta.get("trace_sha256"), []).append(episode.parent)
    windows = window_collection_episodes(sft)
    records, seen = [], set()
    traces = (sorted(sft.glob("**/trace.json")) + sorted(sft.glob("**/episode/physical-trace.json"))
              + sorted(sft.glob("**/collection/*/physical-trace.json")))
    scenes = pile_index(piles_root)
    for trace_path in traces:
        digest = sha256(trace_path)
        if digest in seen:
            continue
        seen.add(digest)
        trace = json.loads(trace_path.read_text())
        result_path = trace_path.with_name("result.json")
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        candidates = episodes.get(digest, [])
        rendered = next((path for path in candidates if path in admitted), candidates[-1] if candidates else None)
        state = "admitted" if rendered is not None and rendered in admitted else None
        if digest in windows:
            rendered, state = windows[digest]
        parent = trace.get("parent_task_id", "")
        pile = scenes.get(parent.split(":")[0])
        accepted = bool(trace.get("accepted", result.get("accepted")))
        records.append({
            "id": digest[:16], "trace": str(trace_path.relative_to(piles_root)),
            "pile_id": pile, "task_key": task_key(piles_root, pile, parent),
            "parent_task_id": parent, "task": trace.get("task"),
            "target": parent.split(":")[1] if parent.count(":") >= 2 else None,
            "steps": len(trace.get("rows", [])), "fps": trace.get("fps", 10),
            "accepted": accepted,
            "status": result.get("status", "physically_qualified" if accepted else "unknown"),
            "failed_stage": result.get("failed_stage"), "error": result.get("error"),
            "training_admission": state == "admitted", "review_state": state,
            "photoreal_episode": str(rendered.relative_to(piles_root)) if rendered else None,
            "family": str(remap(trace["entry"]["root"], piles_root).relative_to(piles_root)),
            "acceptance": trace.get("acceptance"), "controller": trace.get("controller"),
            "success_scope": "grasp approach/closure window only; no full-task lift/place claimed",
            "full_task_success_claimed": bool(trace.get("full_task_success_claimed")),
            "piece_count": trace.get("entry", {}).get("tags", {}).get("piece_count"),
        })
    return records


def _label(image: np.ndarray, text: str) -> np.ndarray:
    header = np.zeros((22, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(header, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (225, 235, 245), 1, cv2.LINE_AA)
    return np.vstack((header, image))


def render_trajectory(record: dict, piles_root: Path, video: Path) -> dict:
    """Render [training wrist | MuJoCo wrist | MuJoCo overview] from recorded states.

    The MuJoCo panels carry the target-piece (magenta) and goal (green) boxes; the training
    frame is shown exactly as the policy saw it.
    """
    trace = json.loads((piles_root / record["trace"]).read_text())
    rows = trace["rows"]
    model = mujoco.MjModel.from_binary_path(str(piles_root / record["family"] / "model.mjb"))
    data = mujoco.MjData(model)
    close_up_clipping(model)
    height, width = PANEL
    renderer = mujoco.Renderer(model, height=height, width=width)
    episode = piles_root / record["photoreal_episode"] if record["photoreal_episode"] else None
    frames = ([json.loads(line) for line in (episode / "frames.jsonl").read_text().splitlines()]
              if episode else [])
    if frames and len(frames) != len(rows):
        raise ValueError("Photoreal frame count differs from recorded trace steps")
    overview = mujoco.MjvCamera()
    target = np.asarray(rows[0]["target_position"], dtype=float)
    overview.lookat[:] = target + [0., 0., .02]
    overview.distance, overview.azimuth, overview.elevation = .32, 150., -35.
    states = [row["pre_qpos"] for row in rows] + [rows[-1]["post_qpos"]]
    goal = ((record.get("task_detail") or {}).get("tags") or {}).get("goal")
    writer = H264Writer(video.with_suffix(".partial.mp4"), fps=float(record["fps"]),
                        width=3 * width, height=height + 22)
    try:
        for index, qpos in enumerate(states):
            data.qpos[:] = np.asarray(qpos, dtype=float)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="wrist_cam")
            boxes = review_overlay.task_boxes(model, data, record.get("target"), goal)
            wrist = review_overlay.draw(renderer.render().copy(), renderer, boxes)
            renderer.update_scene(data, camera=overview)
            scene = review_overlay.draw(renderer.render().copy(), renderer, boxes)
            phase = rows[min(index, len(rows) - 1)]["phase"]
            if index < len(frames):
                photo = cv2.cvtColor(cv2.imread(str(episode / frames[index]["image"])), cv2.COLOR_BGR2RGB)
                photo_label = f"TRAINING wrist (path-traced) {index}"
            else:
                photo = np.full((height, width, 3), 32, dtype=np.uint8)
                photo_label = "no training frame" if not frames else "final state (no observation)"
            panels = [
                _label(cv2.resize(photo, (width, height)), photo_label),
                _label(wrist, f"MuJoCo preview wrist [{phase}]"),
                _label(scene, f"MuJoCo preview overview step {index}/{len(rows)}"),
            ]
            writer.write(np.hstack(panels))
    finally:
        writer.close()
        renderer.close()
    partial = video.with_suffix(".partial.mp4")
    partial.chmod(0o644)
    partial.replace(video)
    return {"video": video.name, "frames": len(states)}
