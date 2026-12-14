"""Read-only joins between source episodes, logged policy outcomes and solved entries."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from so101.collection_sources import collection_sources
from so101.generation_order import generation_order
from so101.lego_data_browser import LegoDataBrowser
from so101.episode_storage import EpisodeStorage


def identifier(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def encode_recorded_archive(archive: Path, source: Path, output: Path, expected_sha256: str) -> None:
    # Load the image libraries only in the isolated encoder, not the dashboard process.
    import cv2
    import numpy as np

    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError("Original recording archive checksum mismatch")
    with EpisodeStorage(archive) as storage, tempfile.TemporaryFile() as errors:
        metadata = json.loads(storage.read(source, "episode.json"))
        frames = [json.loads(line) for line in storage.read(source, "frames.jsonl").splitlines()]
        fps = metadata.get("fps")
        if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0 or not frames:
            raise ValueError("Original recording requires frames and a positive recorded frame rate")
        encoder = subprocess.Popen([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size", "640x264",
            "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "ultrafast", "-threads", "2", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ], stdin=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            for frame in frames:
                views = []
                for key, label in (("external_image", "External (original recording)"),
                                   ("image", "Wrist (original recording)")):
                    content = storage.read(source, frame[key])
                    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Cannot decode original camera frame: {frame[key]}")
                    panel = np.zeros((264, 320, 3), dtype=np.uint8)
                    panel[24:] = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
                    cv2.putText(panel, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
                    views.append(panel)
                remaining = memoryview(np.concatenate(views, axis=1).tobytes())
                while remaining:
                    written = encoder.stdin.write(remaining)
                    if not written:
                        raise OSError("Original recording encoder stopped accepting frames")
                    remaining = remaining[written:]
            encoder.stdin.close()
            if encoder.wait(timeout=30):
                errors.seek(0)
                raise OSError(f"Original recording encoding failed: {errors.read().decode()[-3000:]}")
        except BrokenPipeError as error:
            errors.seek(0)
            raise OSError(f"Original recording encoding failed: {errors.read().decode()[-3000:]}") from error
        finally:
            encoder.stdin.close()
            if encoder.poll() is None:
                encoder.terminate()
                encoder.wait(timeout=30)


class TrainingDataBrowser:
    def __init__(self, workspace: Path, curriculum: LegoDataBrowser | None = None):
        self.workspace = workspace.resolve()
        self.data_root = self.workspace / "data" / "simulation"
        self.lock = threading.RLock()
        self.movie_lock = threading.Lock()
        self.preparation_lock = threading.Lock()
        self.preparation: tuple[Path, Future[Path]] | None = None
        self.cache = {}
        self.curriculum = curriculum

    def source_path(self, source: str) -> Path:
        path = (self.workspace / source).resolve()
        if not path.is_relative_to(self.data_root.resolve()):
            raise ValueError("Source is outside simulation data")
        return path

    def index(self, log_path: Path | None) -> dict:
        with self.lock:
            log = json.loads(log_path.read_text()) if log_path else {}
            collections = (sorted(self.data_root.glob("*/collection.json")) if log_path is None else
                           [] if log.get("kind") == "sft" else
                           sorted(self.data_root.glob("task_difficulty*/collection.json")))
            previews = sorted(self.data_root.glob("physical_preview*/collection.json"))
            collection = log.get("run_config", {}).get("collection")
            collection_path = self.source_path(collection) / "collection.json" if collection else None
            split_path = log_path.parent / "data_split.json" if log_path else None
            files = [*([log_path] if log_path else []), *collections, *previews,
                     *([collection_path] if collection_path else []),
                     *([split_path] if split_path and split_path.exists() else [])]
            revision = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in files)
            curriculum_releases = (self.curriculum.releases() if log_path is None and self.curriculum else {})
            revision += tuple((row["id"],) for row in curriculum_releases.values() if row["kind"] == "examples")
            cached = self.cache.get(log_path)
            if cached and cached[0] == revision and time.monotonic() - cached[1] < 30:
                return cached[2]
            split = json.loads(split_path.read_text()) if split_path and split_path.exists() else {}
            train = {source for values in split.get("training", {}).values() for source in values}
            validation = set(split.get("validation", []))
            sources = train | validation
            if collection_path:
                report = json.loads(collection_path.read_text())
                sources.update(collection_sources(collection_path.parent, report))
            for path in previews:
                report = json.loads(path.read_text())
                if report.get("status") == "complete":
                    sources.update(collection_sources(path.parent, report))
            for path in collections:
                report = json.loads(path.read_text())
                sources.update(row["source"] for row in report.get("attempts", []) if row.get("source"))
                if "successful_episodes" in report:
                    sources.update(collection_sources(path.parent, report))
            groups = [(step["step"], index, group)
                      for step in log.get("steps", [])
                      for index, group in enumerate(step.get("groups", []))
                      if group.get("source")]
            sources.update(group["source"] for _, _, group in groups)
            solved = list(log.get("solved_problems", {}).values())
            sources.update(item["source"] for item in solved)
            examples = {}
            by_source = {}
            unavailable_sources = []
            for source in sorted(sources):
                if log_path is None and not (self.source_path(source) / "episode.json").is_file():
                    unavailable_sources.append(source)
                    continue
                metadata = json.loads((self.source_path(source) / "episode.json").read_text())
                difficulty = metadata.get("difficulty")
                row = {
                    "id": identifier(source), "source": source, "task": metadata["task"],
                    "generated_at": metadata.get("generated_at"),
                    "target": metadata.get("target_label", metadata.get("target")),
                    "destination": metadata.get("destination"), "seed": metadata["initial"]["seed"],
                    "difficulty": difficulty, "difficulty_level": difficulty["level"] if difficulty else "unrated",
                    "expert_outcome": metadata.get("outcome", "unknown"),
                    "object_count": len(metadata["initial"].get("objects", {})) or "not recorded",
                    "expert_acceptance": (
                        "single-pass-v1" if metadata["initial"].get("expert_acceptance_version") == 1
                        else "legacy final-success (may include retries)"
                    ),
                    "split": (metadata.get("split", "not recorded") if log_path is None else
                              "validation" if source in validation else "training" if source in train else "not-in-run"),
                    "used": False, "rollouts": 0, "passed": 0, "failed": 0,
                    "last_step": None, "solved_entries": [], "history": [],
                }
                examples[row["id"]] = row
                by_source[source] = row
            rollouts = {}
            source_rollouts = {item["id"]: [] for item in examples.values()}
            for step, group_index, group in groups:
                source = by_source[group["source"]]
                source["used"] = True
                source["last_step"] = step
                trajectories = group.get("trajectories", [])
                source["rollouts"] += len(trajectories)
                source["passed"] += sum(bool(item.get("success")) for item in trajectories)
                source["failed"] += sum(not item.get("success") for item in trajectories)
                source["history"].append({
                    "step": step, "assistance": group.get("start_proximity", 0.),
                    "bucket": group.get("sampling_bucket", "main"), "discarded": bool(group.get("discarded")),
                    "passed": sum(bool(item.get("success")) for item in trajectories), "total": len(trajectories),
                })
                for trajectory_index, item in enumerate(trajectories):
                    key = identifier(f"{step}:{group_index}:{trajectory_index}")
                    rollouts[key] = {
                        "id": key, "example_id": source["id"], "source": source["source"],
                        "task": source["task"], "target": source["target"],
                        "difficulty": source["difficulty"], "difficulty_level": source["difficulty_level"],
                        "split": source["split"], "used": True,
                        "step": step, "last_step": step, "assistance": group.get("start_proximity", 0.),
                        "bucket": group.get("sampling_bucket", "main"),
                        "discarded": bool(group.get("discarded")), **item,
                        "jerk_regularizer_applied": bool(group.get("jerk_regularizer_applied")),
                        "group_index": group_index, "trajectory_index": trajectory_index,
                    }
                    source_rollouts[source["id"]].append(key)
            easy = {}
            for item in solved:
                source = by_source[item["source"]]
                source["solved_entries"].append(item)
                key = identifier(json.dumps([item["source"], item["start_proximity"]]))
                history = [row for row in source["history"]
                           if abs(row["assistance"] - item["start_proximity"]) < 1e-6]
                easy[key] = {**source, **item, "id": key, "example_id": source["id"],
                             "assistance": item["start_proximity"],
                             "used": bool(history), "rollouts": sum(row["total"] for row in history),
                             "passed": sum(row["passed"] for row in history),
                             "failed": sum(row["total"] - row["passed"] for row in history),
                             "last_step": history[-1]["step"] if history else None}
            if log_path is None and self.curriculum:
                seen = set()
                for release in sorted((row for row in curriculum_releases.values() if row["kind"] == "examples"),
                                      key=generation_order):
                    for archived in self.curriculum.rows(release):
                        derived = bool(archived.get("physical_pair_render"))
                        identity = (archived["id"], release["id"]) if derived else archived["id"]
                        if identity in seen:
                            continue
                        seen.add(identity)
                        key = identifier(f"curriculum:{archived['id']}"
                                         + (f":derived:{release['id']}" if derived else ""))
                        examples[key] = {
                            **archived, "id": key, "example_id": key, "origin": "curriculum",
                            "archive_release": release["id"], "archive_item": archived["id"],
                            "media_origin": "derived_cpu_raster" if derived else "original_recordings",
                            "qualification": release.get("qualification"),
                            "target": archived.get("target_label", archived.get("target", "not recorded")),
                            "difficulty": archived.get("difficulty"),
                            "difficulty_level": (archived.get("difficulty") or {}).get("level", "unrated"),
                            "object_count": len(archived.get("initial", {}).get("objects", {})) or "not recorded",
                            "expert_outcome": archived.get("outcome", "not recorded"),
                            "used": False, "rollouts": 0, "passed": 0, "failed": 0, "last_step": None,
                            "solved_entries": [], "history": [],
                        }
                        source_rollouts[key] = []
            result = {"examples": examples, "rollouts": rollouts, "solved": easy,
                      "source_rollouts": source_rollouts,
                      "unavailable_source_count": len(unavailable_sources),
                      "last_step": log.get("steps", [{}])[-1].get("step") if log.get("steps") else None}
            self.cache[log_path] = (revision, time.monotonic(), result)
            if len(self.cache) > 2:
                oldest = next(key for key in self.cache if key != log_path)
                del self.cache[oldest]
            return result

    def evidence_path(self, log_path: Path | None, row: dict) -> Path | None:
        reference = row.get("evidence")
        if not reference:
            return None
        if log_path is None:
            raise ValueError("Policy evidence requires a training run")
        path = (log_path.parent / reference).resolve()
        root = (log_path.parent / "rollouts").resolve()
        if (not root.is_relative_to(log_path.parent.resolve())
                or not path.is_relative_to(root) or path.suffix != ".json"):
            raise ValueError("Invalid rollout evidence reference")
        return path

    def list(self, log_path: Path | None, query: dict) -> dict:
        index = self.index(log_path)
        view = query.get("view", "examples")
        if view not in ("examples", "rollouts", "solved"):
            raise ValueError("Invalid data view")
        if log_path is None and view != "examples":
            raise ValueError("Policy trajectories require a training run")
        allowed = {
            "task": ("all", "grasp", "view", "push", "place"),
            "difficulty": ("all", "unrated", "0", "1", "2", "3"),
            "usage": ("all", "used", "unused", "validation"),
            "bucket": ("all", "solved"), "outcome": ("all", "passed", "failed"),
        }
        for key, values in allowed.items():
            if query.get(key, "all") not in values:
                raise ValueError(f"Invalid {key} filter")
        offset, limit = int(query.get("offset", 0)), int(query.get("limit", 24))
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Expected offset >= 0 and limit 1..100")
        rows = []
        for row in index[view].values():
            example = index["examples"][row.get("example_id", row["id"])]
            if query.get("archive_release") and row.get("archive_release") != query["archive_release"]:
                continue
            if query.get("task", "all") not in ("all", row["task"]):
                continue
            if query.get("difficulty", "all") not in ("all", str(row["difficulty_level"])):
                continue
            if any(query.get(field, "all") not in ("all", str(row.get(field, "")))
                   for field in ("expert_outcome", "expert_acceptance", "object_count")):
                continue
            usage = query.get("usage", "all")
            if (usage == "used" and not row["used"] or usage == "unused" and row["used"]
                    or usage == "validation" and row["split"] != "validation"):
                continue
            bucket = query.get("bucket", "all")
            if bucket == "solved" and not example["solved_entries"]:
                continue
            outcome = query.get("outcome", "all")
            passed = int(bool(row.get("success"))) if view == "rollouts" else row["passed"]
            failed = int(not row.get("success")) if view == "rollouts" else row["failed"]
            if outcome == "passed" and not passed or outcome == "failed" and not failed:
                continue
            search = query.get("search", "").lower()
            if search and search not in f'{row["source"]} {row["target"]} {row.get("seed", "")}'.lower():
                continue
            rows.append(row)
        if view == "examples":
            rows.sort(key=generation_order)
        else:
            rows.sort(key=lambda row: (-(row.get("last_step") or -1), row["task"], row["source"], row["id"]))
        page = []
        for row in rows[offset:offset + limit]:
            value = {key: item for key, item in row.items() if key != "history"}
            evidence = self.evidence_path(log_path, row) if view == "rollouts" else None
            value["evidence_status"] = ("available" if evidence.exists() else "expired") if evidence else "not_recorded"
            page.append(value)
        return {
            "items": page, "total": len(rows), "offset": offset, "limit": limit,
            "last_step": index["last_step"],
            "unavailable_source_count": index["unavailable_source_count"],
            "curriculum_example_count": sum(row.get("origin") == "curriculum"
                                            for row in index["examples"].values()),
            "counts": {name: len(index[name]) for name in ("examples", "rollouts", "solved")},
            "facets": {field: sorted({str(row.get(field, "not recorded"))
                                     for row in index["examples"].values()})
                       for field in ("expert_outcome", "expert_acceptance", "object_count")},
        }

    def detail(self, log_path: Path | None, view: str, item_id: str) -> dict:
        index = self.index(log_path)
        if view not in ("examples", "rollouts", "solved") or item_id not in index[view]:
            raise FileNotFoundError("Example or rollout not found")
        row = index[view][item_id]
        example = index["examples"][row.get("example_id", row["id"])]
        if row.get("origin") == "curriculum":
            if self.curriculum is None:
                raise ValueError("Curriculum archive adapter is unavailable")
            archived = self.curriculum.list({"release": row["archive_release"], "item": row["archive_item"]})
            derived = row.get("media_origin") == "derived_cpu_raster"
            return {**row, "metadata": archived["item"], "example_id": row["id"],
                    "feedback": {key: archived[key] for key in ("release", "item", "frames")},
                    "frames": [{"step": frame["frame_index"], **frame} for frame in archived["frames"]],
                    "actions": [], "movie_available": bool(archived["frames"]) and all(
                        frame["wrist"] and frame["external"] for frame in archived["frames"]),
                    "original_recording": not derived, "paired_camera_images": True,
                    "source_history": [], "recorded_trajectories": [], "source_rollout_total": 0,
                    "playback_description": (
                        "Derived CPU raster views of archived physical states."
                        if derived else "Original synchronized wrist and external recordings."
                    )}
        metadata = json.loads((self.source_path(row["source"]) / "episode.json").read_text())
        result = {**row, "metadata": metadata, "source_history": example["history"][-100:],
                  "source_history_total": len(example["history"]), "example_id": example["id"]}
        recorded = []
        for key in index["source_rollouts"][example["id"]]:
            candidate = index["rollouts"][key]
            evidence = self.evidence_path(log_path, candidate)
            if evidence and evidence.exists():
                recorded.append({field: candidate[field] for field in (
                    "id", "task", "target", "step", "assistance", "success",
                    "group_index", "trajectory_index",
                )})
        result["recorded_trajectories"] = sorted(
            recorded, key=lambda item: (item["step"], item["group_index"], item["trajectory_index"]),
        )
        result["source_rollout_total"] = len(index["source_rollouts"][example["id"]])
        if view == "rollouts":
            path = self.evidence_path(log_path, row)
            if path is None or not path.exists():
                return {**result, "frames": [], "actions": [], "movie_available": False,
                        "evidence_status": "expired" if path else "not_recorded"}
            evidence = json.loads(path.read_text())
            description = ("Both views rendered from recorded physics states." if evidence.get("qpos")
                           else "Both views reconstructed from recorded commands; not original camera footage.")
            return {**result, **evidence, "evidence_status": "available",
                    "movie_available": bool(evidence["actions"]), "playback_description": description}
        path = self.source_path(row["source"]) / "frames.jsonl"
        frames = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return {**result, "frames": [{"step": i, "image": frame["image"]} for i, frame in enumerate(frames)],
                "actions": [frame["action"] for frame in frames], "evidence_status": "expert_only",
                "movie_available": bool(frames), "playback_description":
                    "Original recorded wrist images alongside an overview "
                    + ("rendered from recorded physics states." if frames and all("qpos" in frame for frame in frames)
                       else "reconstructed from recorded commands using the legacy scene "
                            "(not original overview footage or corrected physics).")}

    def movie_request(self, log_path: Path | None, view: str, item_id: str) -> tuple[Path, Path | None, Path]:
        index = self.index(log_path)
        if view not in ("examples", "rollouts", "solved") or item_id not in index[view]:
            raise FileNotFoundError("Example or rollout not found")
        row = index[view][item_id]
        cache = self.workspace / "outputs" / ".data-browser-playback"
        if cache.is_symlink():
            raise ValueError("Playback cache must not be a symlink")
        if row.get("origin") == "curriculum":
            if self.curriculum is None:
                raise ValueError("Curriculum archive adapter is unavailable")
            release = self.curriculum.release(row["archive_release"])
            archive = self.curriculum.contained(
                self.curriculum.episode_root / release["path"], self.curriculum.episode_root)
            revision = [release["artifact_sha256"], row["archive_item"],
                        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
            return archive, Path(row["source"]), cache / f"{identifier(json.dumps(revision))}.mp4"
        source = self.source_path(row["source"])
        evidence = self.evidence_path(log_path, row) if view == "rollouts" else None
        if view == "rollouts" and (evidence is None or not evidence.exists()):
            raise FileNotFoundError("This rollout has no retained recording to play")
        renderer = Path(__file__).with_name("simulation_playback.py")
        inputs = [source / "episode.json", source / "frames.jsonl", renderer,
                  Path(__file__).with_name("robot_sim.py")]
        if evidence:
            inputs.append(evidence)
        revision = [(str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in inputs]
        target = cache / f"{identifier(json.dumps(revision))}.mp4"
        return source, evidence, target

    def prepare_movie(self, log_path: Path | None, view: str, item_id: str) -> dict:
        """Poll one bounded render without holding a gateway request open."""
        _, _, target = self.movie_request(log_path, view, item_id)
        with self.preparation_lock:
            if target.exists():
                return {"ready": True, "status": "ready"}
            if self.preparation is not None:
                previous_target, future = self.preparation
                if previous_target == target:
                    if future.done():
                        self.preparation = None
                        future.result()
                        # The cached movie may have expired; prepare it again.
                    else:
                        return {"ready": False, "status": "preparing"}
                elif not future.done():
                    return {"ready": False, "status": "waiting"}
            future = Future()
            self.preparation = (target, future)

            def prepare() -> None:
                future.set_running_or_notify_cancel()
                try:
                    future.set_result(self.movie(log_path, view, item_id))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    future.set_exception(error)

            threading.Thread(target=prepare, name="data-browser-playback", daemon=True).start()
            return {"ready": False, "status": "preparing"}

    def movie(self, log_path: Path | None, view: str, item_id: str) -> Path:
        source, evidence, target = self.movie_request(log_path, view, item_id)
        cache = target.parent
        with self.movie_lock:
            cache.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target.touch()
                return target
            temporary = target.with_suffix(".partial.mp4")
            command = [sys.executable, "-m", "so101.simulation_playback", "--source", str(source),
                       "--model-root", str(self.data_root / "model"), "--output", str(temporary)]
            if source.suffix == ".sqlite":
                row = self.index(log_path)[view][item_id]
                digest = self.curriculum.release(row["archive_release"])["artifact_sha256"]
                command = [sys.executable, "-m", "so101.training_data_browser", "--archive", str(source),
                           "--logical-source", str(evidence), "--output", str(temporary),
                           "--archive-sha256", digest]
            elif evidence:
                command.extend(("--evidence", str(evidence)))
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
                if completed.returncode:
                    raise OSError(f"Cannot prepare playback: {completed.stderr[-3000:]}")
                temporary.replace(target)
            except subprocess.TimeoutExpired as error:
                raise OSError("Playback rendering exceeded its 180-second limit") from error
            finally:
                temporary.unlink(missing_ok=True)
            movies = sorted(cache.glob("*.mp4"), key=lambda path: path.stat().st_mtime_ns)
            for expired in movies[:-20]:
                expired.unlink()
            return target

    def media(self, log_path: Path | None, view: str, item_id: str, image: str) -> Path | tuple[bytes, str]:
        index = self.index(log_path)
        if view not in ("examples", "rollouts", "solved") or item_id not in index[view]:
            raise FileNotFoundError("Example or rollout not found")
        row = index[view][item_id]
        if row.get("origin") == "curriculum":
            if self.curriculum is None:
                raise ValueError("Curriculum archive adapter is unavailable")
            camera = "external" if image == "overview" or image.startswith("external:") else "wrist"
            frame = image.split(":", 1)[1] if image.startswith("external:") else (
                "0" if image in ("overview", "initial") else image)
            return self.curriculum.media({"release": row["archive_release"], "item": row["archive_item"],
                                          "frame": frame, "camera": camera})
        if view == "rollouts":
            evidence = self.evidence_path(log_path, row)
            if evidence is None:
                raise FileNotFoundError("Historical policy images were not recorded")
            root = evidence.parent.resolve()
            frames = json.loads(evidence.read_text())["frames"]
            frame_index = int(image)
            if frame_index < 0:
                raise ValueError("Negative frame index")
            image_name = frames[frame_index]["image"]
        else:
            root = self.source_path(row["source"])
            if image == "overview":
                image_name = "diagnostic_overview.jpg"
            elif image == "initial" and (root / "initial_wrist.jpg").exists():
                image_name = "initial_wrist.jpg"
            else:
                frame_index = 0 if image == "initial" else int(image)
                if frame_index < 0:
                    raise ValueError("Negative frame index")
                with (root / "frames.jsonl").open() as stream:
                    for number, line in enumerate(stream):
                        if number == frame_index:
                            image_name = json.loads(line)["image"]
                            break
                    else:
                        raise FileNotFoundError("Frame not found")
        path = (root / image_name).resolve()
        if not path.is_relative_to(root) or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            raise ValueError("Invalid image reference")
        return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode original archive camera frames without reconstruction")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--logical-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    encode_recorded_archive(args.archive, args.logical_source, args.output, args.archive_sha256)
