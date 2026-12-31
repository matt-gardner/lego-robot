"""Read-only, live dashboard for RL and supervised training logs."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import math
import re
import shlex
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from so101.jerk_reference import ReferenceJerkMargins
from typing import Any, BinaryIO
from urllib.parse import urlsplit, parse_qs

from so101.training_data_browser import TrainingDataBrowser
from so101.lego_data_browser import LegoDataBrowser
from so101.bucket_dashboard import BucketDashboard
from so101.loop_dashboard import loop_page
from so101.rl_cycles_dashboard import rl_page
from so101.sft_training_dashboard import sft_training


ASSETS = Path(__file__).with_name("dashboard")
LOG_NAMES = ("trajectory_rl.json", "rl_training.json", "sft_training.json", "grasp_evaluation.json")
LOGGER = logging.getLogger(__name__)


def active_run_outputs() -> set[Path]:
    processes = subprocess.run(
        ["ps", "-ax", "-o", "args="],
        capture_output=True, text=True, check=True, timeout=5,
    )
    outputs = set()
    modules = {"so101.train_trajectory_rl", "so101.train_entity_rl", "so101.train_entity_sim"}
    scripts = {"train_trajectory_rl.py", "train_entity_rl.py", "train_entity_sim.py"}
    trainers = modules | scripts
    for line in processes.stdout.splitlines():
        if not any(name in line for name in trainers):
            continue
        try:
            arguments = shlex.split(line)
        except ValueError:
            LOGGER.warning("Cannot parse trainer process command")
            continue
        if not arguments or not Path(arguments[0]).name.lower().startswith("python"):
            continue
        # Only Python's actual execution target counts, not a wrapper's arguments.
        script = 1
        while script < len(arguments) and arguments[script].startswith("-"):
            option = arguments[script]
            if option in {"-m", "-c", "--"}:
                break
            script += 2 if option in {"-W", "-X"} else 1
        module = script < len(arguments) and arguments[script] == "-m"
        if module:
            script += 1
        elif script < len(arguments) and arguments[script] == "--":
            script += 1
        if script >= len(arguments) or (
            arguments[script] not in modules if module else Path(arguments[script]).name not in scripts
        ):
            continue
        options = arguments[script + 1:]
        for i, option in enumerate(options):
            if option == "--output" and i + 1 < len(options):
                outputs.add(Path(options[i + 1]).resolve())
                break
            if option.startswith("--output="):
                outputs.add(Path(option.partition("=")[2]).resolve())
                break
    return outputs


def average(values: list[Any]) -> float | None:
    finite = [
        float(value) for value in values
        if isinstance(value, (int, float)) and math.isfinite(value)
    ]
    return mean(finite) if finite else None


def trajectory_metrics(rows: list[dict]) -> dict:
    successful = [row for row in rows if row.get("success")]
    return {
        "samples": len(rows),
        "success_rate": average([row.get("success") for row in rows]),
        "wrong_object_rate": average([row.get("wrong_object") for row in rows]),
        "completion_efficiency": average([
            row.get("completion_efficiency") for row in successful
        ]),
        "rms_jerk": average([row.get("rms_jerk") for row in rows]),
        "reward": average([row.get("reward") for row in rows]),
        "smoothness": average([row.get("smoothness") for row in successful]),
    }


def recognition_metrics(row: dict) -> dict:
    point = {key: row.get(key) for key in (
        "step", "n", "families", "top1", "top3", "top5", "macro_top1", "scope",
    )}
    for name in ("seen_id", "unseen_id"):
        metrics = row.get("seen_unseen", {}).get(name, {})
        for key in ("n", "top1", "top3", "top5"):
            point[f"{name}_{key}"] = metrics.get(key)
    for name, metrics in row.get("category_accuracy", {}).items():
        point[f"category_{name}_accuracy"] = metrics.get("accuracy")
        point[f"category_{name}_n"] = metrics.get("n")
    point["majority_baseline_top1"] = row.get("training_majority_baseline", {}).get("top1")
    return point


def normalize_grasp_evaluation(data: dict) -> dict:
    if data["optimizer"] is not None:
        raise ValueError("GRASP evaluation must not contain optimizer updates")
    series = []
    for partition, cells in data["cells_by_recovery_partition"].items():
        points = []
        for cell in cells:
            if cell["piece_count"] is not None:
                continue
            total, successes = cell["total"], cell["successes"]
            if not 0 <= successes <= total or total <= 0 or not 0 <= cell["assistance"] <= 1:
                raise ValueError("Invalid GRASP evaluation counts")
            points.append({
                "step": cell["assistance"] * 100,
                "samples": total,
                "success_rate": successes / total,
            })
        series.append({"phase": "eval", "task": partition,
                       "points": sorted(points, key=lambda point: point["step"])})
    heldout = next((item["points"] for item in series
                    if item["task"] == "recovery-heldout"), [])
    return {
        "kind": "evaluation", "axis": "Saved-state assistance (%)",
        "series": series, "latest_train": None,
        "latest_eval": heldout[-1] if heldout else None, "best_eval": None,
        "progress": {"completed": len(data["groups"]), "expected": data["expected_rollouts"],
                     "complete": data["complete"]},
        "config": {key: data[key] for key in (
            "optimizer", "policy_sha256_before", "horizon", "seed", "assistance_profile",
            "measured_assistance_levels", "recovery_training_scene_families",
            "partition_scope", "action_steps", "expert_prefix_assistance",
        )},
        "curriculum": None,
    }


def normalize_log(data: dict, jerk_references: ReferenceJerkMargins | None = None) -> dict:
    """Keep scalar plot data only; never ship per-frame or parameter data."""
    if data.get("kind") == "grasp_assistance_evaluation":
        return normalize_grasp_evaluation(data)
    series: dict[tuple[str, str], list[dict]] = defaultdict(list)
    steps = data.get("steps", [])
    recognition = data.get("kind") == "piece_recognition_sft"
    sft = data.get("kind") in ("sft", "grasp_recovery_sft") or recognition
    trajectory = not sft and "validation" in data
    axis = "Optimizer step"
    if sft:
        for row in steps:
            series[("train", "all")].append({
                "step": row["step"],
                **{key: row.get(key) for key in (
                    "loss", "action_loss", "box_loss",
                    "learning_rate", "gradient_norm",
                    "step_seconds", "completed_at", "eta_seconds", "samples_seen",
                    "train_top1", "train_top3", "train_top5", "train_accuracy_n",
                )},
            })
            if data.get("kind") == "grasp_recovery_sft":
                point = series[("train", "all")][-1]
                point["samples_seen"] = row["step"] * data["run_config"]["batch_size"]
                point["learning_rate"] = data["run_config"]["learning_rate"]
    elif trajectory:
        for row in steps:
            groups = row.get("groups", [])
            by_task: dict[str, list[dict]] = defaultdict(list)
            for group in groups:
                by_task[group["task"]].append(group)
            for task, task_groups in [("all", groups), *by_task.items()]:
                trajectories = [
                    item for group in task_groups
                    for item in group.get("trajectories", [])
                ]
                point = {
                    "step": row["step"],
                    **trajectory_metrics(trajectories),
                    "discard_rate": average([
                        group.get("discarded") for group in task_groups
                    ]),
                    "assistance": average([
                        group.get("start_proximity") for group in task_groups
                    ]),
                }
                jerk_gaps = []
                for group in task_groups:
                    margin = (group.get("jerk_margin")
                              if group.get("jerk_reference_scope") == "problem" else None)
                    if jerk_references is not None and group.get("source") is not None:
                        assistance = group.get("start_proximity")
                        if isinstance(assistance, (int, float)) and math.isfinite(assistance):
                            margin = jerk_references.summary(group["source"], assistance)["margin"]
                    if not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin < 0:
                        continue
                    jerk_gaps.extend(
                        item["rms_jerk"] - margin
                        for item in group.get("trajectories", [])
                        if item.get("steps", 0) >= 4
                        and isinstance(item.get("rms_jerk"), (int, float))
                        and math.isfinite(item["rms_jerk"])
                    )
                point["jerk_margin_gap"] = average(jerk_gaps)
                point["jerk_margin_samples"] = len(jerk_gaps)
                if task == "all":
                    for key in (
                        "learning_rate", "gradient_norm", "sft_loss",
                        "step_seconds", "completed_at", "eta_seconds", "sft_coefficient",
                    ):
                        point[key] = row.get(key)
                series[("train", task)].append(point)
    else:
        episode_rows = data.get("episode_metrics", [])
        if not episode_rows:
            # Old logs have decision-level outcomes, not full-episode outcomes.
            axis = "Episode index (decision-level metrics)"
            episode_rows = data.get("rollouts", [])
        grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
        for row in episode_rows:
            step = row["training_step"] if "training_step" in row else row["episode"]
            grouped[(step, row["task"])].append(row)
            grouped[(step, "all")].append(row)
        for (step, task), rows in sorted(grouped.items()):
            point = {
                "step": step,
                "samples": len(rows),
                "success_rate": average([row.get("success") for row in rows]),
                "wrong_object_rate": average([
                    row.get("wrong_object") for row in rows
                ]),
                "completion_efficiency": average([
                    row["completion_efficiency_percent"] / 100
                    for row in rows
                    if row.get("success")
                    and row.get("completion_efficiency_percent") is not None
                ]),
                "rms_jerk": average([
                    row.get("rms_arm_jerk_degrees_per_frame3")
                    for row in rows
                ]),
            }
            if task == "all":
                point["learning_rate"] = data.get("learning_rate")
            series[("train", task)].append(point)
        for row in steps:
            for point in series.get(("train", "all"), []):
                if point["step"] == row["training_step"]:
                    point.update({
                        key: row.get(key)
                        for key in (
                            "gradient_norm", "parameter_rms_drift",
                            "step_seconds", "completed_at",
                        )
                    })
    if recognition:
        samples_by_step = {row["step"]: row.get("samples_seen") for row in steps}
        for phase, rows in (("eval", data.get("validation", [])),
                            ("train_eval", data.get("training_evaluation", []))):
            for row in rows:
                point = recognition_metrics(row)
                point["samples_seen"] = row.get("samples_seen", samples_by_step.get(row["step"]))
                series[(phase, "all")].append(point)
    elif trajectory or sft:
        for row in data.get("validation", []):
            for task, metrics in [("all", row), *row.get("by_task", {}).items()]:
                point = {
                    "step": row["step"],
                    **{key: metrics.get(key) for key in (
                        "success_rate", "completion_efficiency", "rms_jerk", "wrong_object_rate",
                    )},
                    "samples": metrics.get("episodes"),
                }
                if metrics.get("success_rate") == 0:
                    point["completion_efficiency"] = None
                if sft:
                    point["samples_seen"] = row.get("samples_seen")
                    if task == "all":
                        point["supervised_loss"] = row.get("supervised_loss")
                        point["evaluation_seconds"] = row.get("evaluation_seconds")
                series[("eval", task)].append(point)
    normalized_series = [
        {"phase": phase, "task": task, "points": sorted(points, key=lambda p: p["step"])}
        for (phase, task), points in series.items()
    ]
    for item in normalized_series:
        for point in item["points"]:
            for key, value in point.items():
                if isinstance(value, float) and not math.isfinite(value):
                    point[key] = None
    training = series.get(("train", "all"), [])
    validation = series.get(("eval", "all"), [])
    return {
        "kind": "recognition" if recognition else "sft" if sft else "rl",
        "axis": axis,
        "series": normalized_series,
        "latest_train": training[-1] if training else None,
        "latest_eval": validation[-1] if validation else None,
        "training_evaluation": series.get(("train_eval", "all"), []),
        "best_eval": max(
            (row for row in validation if row.get("success_rate") is not None),
            key=lambda row: row["success_rate"],
            default=None,
        ),
        "config": {
            key: data[key] for key in (
                "algorithm", "group_size", "groups_per_task", "sft_coefficient",
                "advantage_weights", "branched_from", "learning_rate",
                "run_config", "policy_optimization", "policy_optimization_changes",
            ) if key in data
        },
        "curriculum": data.get("assistance_curriculum"),
    }


class RunStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.cache: dict[str, dict] = {}
        self.reference_cache: dict[str, tuple[str, ReferenceJerkMargins]] = {}
        self.paths: dict[str, Path] = {}
        self.lock = threading.RLock()

    def discover(self) -> dict[str, Path]:
        paths = {
            path for name in (*LOG_NAMES, "attempt*.json")
            for path in self.root.rglob(name)
            if path.resolve().is_relative_to(self.root)
        }
        self.paths = {
            hashlib.sha256(str(path.relative_to(self.root)).encode()).hexdigest()[:16]: path
            for path in paths
        }
        return self.paths

    def path_for(self, run_id: str) -> Path | None:
        with self.lock:
            path = self.paths.get(run_id)
            if path is None:
                path = self.discover().get(run_id)
            if path is not None and path.is_file() and path.resolve().is_relative_to(self.root):
                return path
            return None

    def load(self, run_id: str, path: Path) -> dict:
        cached = self.cache.get(run_id)
        try:
            stat = path.stat()
            revision = f"{stat.st_mtime_ns}:{stat.st_size}"
            test_path = path.with_name("test_results.json")
            if not test_path.resolve().is_relative_to(self.root):
                raise ValueError("Final-test results escape the outputs root")
            if test_path.exists():
                test_stat = test_path.stat()
                revision += f":test:{test_stat.st_mtime_ns}:{test_stat.st_size}"
            if cached and cached["revision"] == revision and not cached.get("error"):
                return cached
            data = json.loads(path.read_text())
            if not isinstance(data, dict) or not (
                data.get("kind") in ("sft", "piece_recognition_sft", "grasp_recovery_sft",
                                     "grasp_assistance_evaluation") or any(
                    key in data for key in ("validation", "rollouts", "episode_metrics")
                )
            ):
                raise ValueError("File does not contain a supported training or evaluation log")
            jerk_references = None
            split_path = path.with_name("data_split.json")
            if data.get("kind") not in ("sft", "piece_recognition_sft") and "validation" in data and split_path.exists():
                split_revision = f"{split_path.stat().st_mtime_ns}:{data.get('run_config', {}).get('horizon', 300)}"
                entry = self.reference_cache.get(run_id)
                if entry is None or entry[0] != split_revision:
                    split = json.loads(split_path.read_text())
                    jerk_references = ReferenceJerkMargins(
                        split["training"], data.get("run_config", {}).get("horizon", 300),
                        10, hold_final=False, workspace=self.root.parent,
                    )
                    self.reference_cache[run_id] = (split_revision, jerk_references)
                else:
                    jerk_references = entry[1]
            result = {
                "id": run_id,
                "name": str(path.parent.relative_to(self.root)),
                "path": str(path.relative_to(self.root)),
                "archived": path.name not in LOG_NAMES,
                "kind": "sft" if path.name == "sft_training.json" else "rl",
                "updated_at": datetime.fromtimestamp(
                    stat.st_mtime, timezone.utc
                ).isoformat(),
                "revision": revision,
                "error": None,
                **normalize_log(data, jerk_references),
            }
            if data.get("kind") == "piece_recognition_sft" and test_path.exists():
                test = json.loads(test_path.read_text())
                result["final_test"] = {
                    **recognition_metrics(test),
                    **{key: test[key] for key in (
                        "selected_step", "selection", "images_sha256", "checkpoint_files_sha256",
                    )},
                }
            latest = result["latest_train"]
            completed_at = latest.get("completed_at") if latest else None
            has_timestamp = (
                isinstance(completed_at, (int, float))
                and math.isfinite(completed_at) and completed_at > 0
            )
            previous = (cached or {}).get("latest_train")
            if has_timestamp:
                last_step_at = completed_at
            elif cached is not None and latest and previous and latest["step"] == previous["step"]:
                last_step_at = cached["last_step_at"]
            else:
                last_step_at = stat.st_mtime if latest else None
            result["last_step_at"] = last_step_at
            result["last_step_time_estimated"] = bool(latest) and not has_timestamp
            if result["archived"]:
                result["name"] += f" / {path.stem}"
            self.cache[run_id] = result
            return result
        except (OSError, ValueError, KeyError, TypeError) as error:
            LOGGER.warning("Cannot read %s: %s", path, error)
            # Writers currently replace JSON in-place. Preserve the last complete
            # snapshot, but explicitly mark it stale until the write finishes.
            return {
                **(cached or {
                    "id": run_id,
                    "name": str(path.relative_to(self.root)),
                    "path": str(path.relative_to(self.root)),
                    "archived": path.name not in LOG_NAMES,
                    "revision": None,
                    "series": [],
                }),
                "error": f"Cannot read latest log: {error}",
            }

    def update_activity(self, runs: list[dict]) -> None:
        activity_error = None
        try:
            outputs = active_run_outputs()
        except (OSError, subprocess.SubprocessError) as error:
            LOGGER.warning("Cannot check trainer activity: %s", error)
            outputs = set()
            activity_error = f"Cannot check trainer activity: {error}"
        for run in runs:
            status_path = (self.root / run["path"]).parent / "remote_status.json"
            if not run["archived"] and status_path.exists():
                try:
                    remote = json.loads(status_path.read_text())
                    now = time.time()
                    observed = remote.get("observed_at")
                    heartbeat = remote.get("heartbeat")
                    def recent(value):
                        return (
                            isinstance(value, (int, float))
                            and math.isfinite(value) and -30 <= now - value <= 90
                        )
                    fresh = recent(observed) and recent(heartbeat)
                    known = recent(observed) and (
                        recent(heartbeat) or remote["state"] not in ("running", "starting", "checkpointing")
                    )
                    run["remote"] = {
                        **remote,
                        "state": remote["state"] if known else "stale",
                        "contact_age_seconds": max(0, now - observed)
                        if isinstance(observed, (int, float)) and math.isfinite(observed) else None,
                    }
                    run["active"] = fresh and remote["state"] == "running"
                    run["activity_error"] = remote.get("error")
                    if remote.get("backup_error"):
                        run["activity_error"] = (
                            (run["activity_error"] + "; " if run["activity_error"] else "")
                            + "Checkpoint backup: " + remote["backup_error"]["error"]
                        )
                except (OSError, ValueError, KeyError, TypeError) as error:
                    run["active"] = False
                    run["remote"] = {"state": "error", "contact_age_seconds": None}
                    run["activity_error"] = f"Cannot read remote status: {error}"
                continue
            run.pop("remote", None)
            run["active"] = (
                None if activity_error else not run["archived"]
                and (self.root / run["path"]).parent.resolve() in outputs
            )
            run["activity_error"] = activity_error

    def catalog(self) -> list[dict]:
        with self.lock:
            runs = [
                self.load(run_id, path)
                for run_id, path in self.discover().items()
            ]
            self.update_activity(runs)
            return sorted(
                [
                    {key: value for key, value in run.items() if key != "series"}
                    for run in runs
                ],
                key=lambda run: run.get("updated_at", ""),
                reverse=True,
            )

    def get(self, run_id: str) -> dict | None:
        with self.lock:
            path = self.discover().get(run_id)
            if path is None:
                return None
            run = self.load(run_id, path)
            self.update_activity([run])
            return run


def dashboard_header(path: str) -> str:
    pages = {
        "/": ("TRAINING", "Live training"),
        "/data": ("DATA", "Data browser"),
        "/lego": ("PARTS", "LEGO parts"),
        "/examples": ("RECORDINGS", "Recorded examples"),
        "/buckets": ("DATA BUCKETS", "Data buckets"),
        "/design": ("DESIGN", "Design documents"),
        "/design/training": ("DESIGN", "Arm training design"),
        "/review": ("REVIEW", "Data review"),
        "/status": ("STATUS", "Project status"),
    }
    section, title = pages[path]
    active = "/design" if path.startswith("/design/") else path
    links = "".join(
        f'<a href="{route}"' + (' aria-current="page"' if route == active else "") + f'>{label}</a>'
        for route, label in (("/status", "Status"), ("/review", "Review"), ("/", "Training"), ("/play/", "Try the robot"), ("/design", "Design docs"))
    )
    return (
        f'<header class="dashboard-header"><div><span class="eyebrow">SO-101 / {section}</span>'
        f'<h1>{title}<span class="accent">.</span></h1></div>'
        f'<nav class="dashboard-nav" aria-label="Dashboard navigation">{links}</nav></header>'
    )


def read_status(status_path: Path) -> dict:
    """Overview from status.json plus one markdown file per area from sections/*.md."""
    status = json.loads(status_path.read_text())
    sections_dir = status_path.parent / "sections"
    status["sections"] = [{"id": path.stem, "markdown": path.read_text()}
                          for path in sorted(sections_dir.glob("*.md"))] if sections_dir.is_dir() else []
    return status


def make_server(root: Path, host: str, port: int, base_path: str = "",
                notice: str = "", lego_catalog_root: Path | None = None,
                lego_episode_root: Path | None = None,
                bucket_dashboard_root: Path | None = None,
                cache_buckets: bool = False,
                review_root: Path | None = None,
                status_file: Path | None = None) -> ThreadingHTTPServer:
    base_path = base_path.rstrip("/")
    if not re.fullmatch(r"(?:/[A-Za-z0-9_-]+)*", base_path):
        raise ValueError("Base path must contain only slash-separated letters, digits, _ or -")
    store = RunStore(root)
    browser = TrainingDataBrowser(root.resolve().parent)
    lego_browser = LegoDataBrowser(root.resolve().parent, lego_catalog_root, lego_episode_root)
    browser.curriculum = lego_browser
    buckets = BucketDashboard(bucket_dashboard_root or root.resolve().parent / "data" / "bucket_dashboard")
    review = (review_root or root.resolve().parent / "review").resolve()
    status_path = status_file or root.resolve().parent / "status" / "status.json"
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/live.css": ("live.css", "text/css; charset=utf-8"),
        "/rl.js": ("rl.js", "text/javascript; charset=utf-8"),
        "/rl.css": ("rl.css", "text/css; charset=utf-8"),
        "/sft.js": ("sft.js", "text/javascript; charset=utf-8"),
        "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
        "/data": ("data.html", "text/html; charset=utf-8"),
        "/data.js": ("data.js", "text/javascript; charset=utf-8"),
        "/data.css": ("data.css", "text/css; charset=utf-8"),
        "/lego": ("lego.html", "text/html; charset=utf-8"),
        "/examples": ("lego.html", "text/html; charset=utf-8"),
        "/lego.js": ("lego.js", "text/javascript; charset=utf-8"),
        "/lego.css": ("lego.css", "text/css; charset=utf-8"),
        "/part-viewer.js": ("part-viewer.js", "text/javascript; charset=utf-8"),
        "/buckets": ("buckets.html", "text/html; charset=utf-8"),
        "/buckets.js": ("buckets.js", "text/javascript; charset=utf-8"),
        "/buckets.css": ("buckets.css", "text/css; charset=utf-8"),
        "/design": ("design.html", "text/html; charset=utf-8"),
        "/design.css": ("design.css", "text/css; charset=utf-8"),
        **{f"/design/{name}.png": (f"{name}.png", "image/png")
           for name in ("one-decision", "window", "occlusion")},

        "/review": ("review.html", "text/html; charset=utf-8"),
        "/review.js": ("review.js", "text/javascript; charset=utf-8"),
        "/review.css": ("review.css", "text/css; charset=utf-8"),
        "/status": ("status.html", "text/html; charset=utf-8"),
        "/status.js": ("status.js", "text/javascript; charset=utf-8"),
        "/status.css": ("status.css", "text/css; charset=utf-8"),
        "/plan.js": ("plan.js", "text/javascript; charset=utf-8"),
        "/loop.js": ("loop.js", "text/javascript; charset=utf-8"),
        "/plan.css": ("plan.css", "text/css; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if base_path:
                if path == base_path:
                    self.send_body(308, b"", "text/plain", {"Location": base_path + "/"})
                    return
                if not path.startswith(base_path + "/"):
                    self.respond(404, {"error": "Not found"})
                    return
                path = path[len(base_path):]
            if path == "/plan":
                self.send_body(308, b"", "text/plain", {"Location": base_path + "/#plan"})
                return
            if path == "/design/training":
                self.send_body(308, b"", "text/plain", {"Location": base_path + "/design#wrist-training"})
                return
            if path == "/api/health":
                self.respond(200, {"healthy": True})
            elif path in ("/api/buckets", "/api/buckets/image", "/api/buckets/pile",
                          "/api/buckets/publication"):
                try:
                    query = parse_qs(urlsplit(self.path).query)
                    if path.endswith("/image"):
                        body, content_type = buckets.image(
                            query["problem"][0], int(query["index"][0]),
                        )
                        self.send_body(200, body, content_type)
                    elif path.endswith("/pile"):
                        self.send_body(200, buckets.pile_detail(query["pile"][0]), "application/json")
                    elif path.endswith("/publication"):
                        self.send_body(200, buckets.publication_detail(), "application/json")
                    elif query.get("view") == ["summary"]:
                        self.send_body(200, buckets.summary(query.get("search", [""])[0]), "application/json")
                    else:
                        # Preserve the full API without building its body in service memory.
                        with tempfile.TemporaryFile() as body:
                            buckets.write_response(body)
                            self.send_body(200, body, "application/json")
                except FileNotFoundError:
                    self.respond(404, {"error": "Current bucket data or initial image has not been published"})
                except (ValueError, KeyError, TypeError, IndexError) as error:
                    LOGGER.warning("Invalid bucket publication/request: %s", error)
                    self.respond(400, {"error": str(error)})
                except OSError as error:
                    LOGGER.exception("Cannot read bucket publication")
                    self.respond(500, {"error": str(error)})
            elif path == "/api/lego":
                query = {key: values[0] for key, values in parse_qs(urlsplit(self.path).query).items()}
                try:
                    with lego_browser.lock:
                        if "frame" in query:
                            body, content_type = lego_browser.media(query)
                            self.send_body(200, body, content_type)
                        elif query.get("preview") == "image":
                            self.send_body(200, lego_browser.preview(query), "image/png")
                        elif query.get("preview") == "geometry":
                            self.respond(200, lego_browser.geometry(query))
                        else:
                            self.respond(200, lego_browser.list(query))
                except FileNotFoundError as error:
                    self.respond(404, {"error": str(error)})
                except (ValueError, KeyError, TypeError) as error:
                    LOGGER.warning("Invalid LEGO catalog request or metadata: %s", error)
                    self.respond(400, {"error": str(error)})
                except (OSError, sqlite3.Error) as error:
                    LOGGER.exception("Cannot read LEGO catalog")
                    self.respond(500, {"error": str(error)})
            elif path.startswith("/api/data/"):
                query = {key: values[0] for key, values in parse_qs(urlsplit(self.path).query).items()}
                dataset_view = path == "/api/data/all"
                log_path = None if dataset_view else store.path_for(path.removeprefix("/api/data/"))
                if log_path is None and not dataset_view:
                    self.respond(404, {"error": "Run not found"})
                    return
                try:
                    view = query.get("view", "examples")
                    if "movie" in query:
                        if query["movie"] == "prepare":
                            status = browser.prepare_movie(log_path, view, query.get("item", ""))
                            self.respond(200 if status["ready"] else 202, status)
                        else:
                            movie = browser.movie(log_path, view, query.get("item", ""))
                            self.send_movie(movie)
                    elif "image" in query:
                        image = browser.media(log_path, view, query.get("item", ""), query["image"])
                        if isinstance(image, tuple):
                            self.send_body(200, image[0], image[1])
                        else:
                            content_type = "image/png" if image.suffix.lower() == ".png" else "image/jpeg"
                            self.send_body(200, image.read_bytes(), content_type)
                    elif "item" in query:
                        self.respond(200, browser.detail(log_path, view, query["item"]))
                    else:
                        self.respond(200, browser.list(log_path, query))
                except (FileNotFoundError, IndexError):
                    self.respond(404, {"error": "Data or recorded frame not found"})
                except (ValueError, KeyError, TypeError) as error:
                    LOGGER.warning("Invalid training data request or metadata: %s", error)
                    self.respond(400, {"error": f"Invalid training data request or metadata: {error}"})
                except OSError as error:
                    LOGGER.exception("Cannot read training data")
                    self.respond(500, {"error": f"Cannot read training data: {error}"})
            elif path == "/api/rl-training":
                self.respond(200, rl_page(root))
            elif path == "/api/sft-training":
                self.respond(200, sft_training(root))
            elif path == "/api/status":
                if status_path.is_file():
                    try:
                        self.respond(200, read_status(status_path))
                    except (OSError, ValueError) as error:
                        self.respond(500, {"error": f"Cannot read status: {error}"})
                else:
                    self.respond(404, {"error": "No status has been published yet"})
            elif path == "/api/plan":
                plan_path = status_path.parent / "training-plan.json"
                if plan_path.is_file():
                    try:
                        self.respond(200, json.loads(plan_path.read_text()))
                    except (OSError, ValueError) as error:
                        self.respond(500, {"error": f"Cannot read the training plan: {error}"})
                else:
                    self.respond(404, {"error": "No training plan has been published yet"})
            elif path == "/api/loop":
                self.respond(200, loop_page(root))
            elif path == "/api/review":
                index = review / "index.json"
                geometry = review / "geometry" / "manifest.json"
                if index.is_file():
                    body = json.loads(index.read_text())
                    # review_build rewrites index.json; geometry is published separately by review_geometry.
                    if geometry.is_file():
                        body["geometry"] = json.loads(geometry.read_text())
                    self.respond(200, body)
                else:
                    self.respond(404, {"error": f"No review data has been generated in {review.name}/"})
            elif path == "/api/review/media":
                name = parse_qs(urlsplit(self.path).query).get("path", [""])[0]
                media = (review / name).resolve()
                types = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg"}
                if (not name or not media.is_relative_to(review) or media.suffix.lower() not in types
                        or not media.is_file()):
                    self.respond(404, {"error": "Review media not found"})
                elif media.suffix.lower() == ".mp4":
                    self.send_movie(media)
                else:
                    self.send_body(200, media.read_bytes(), types[media.suffix.lower()])
            elif path == "/api/runs":
                self.respond(200, {
                    "runs": store.catalog(),
                    "server_time": datetime.now(timezone.utc).isoformat(),
                })
            elif path.startswith("/api/runs/"):
                run = store.get(path.removeprefix("/api/runs/"))
                self.respond(200 if run is not None else 404, run or {"error": "Run not found"})
            elif path in assets:
                filename, content_type = assets[path]
                body = (ASSETS / filename).read_bytes()
                if filename.endswith(".html"):
                    page = body.decode().replace(
                        'data-base-path=""', f'data-base-path="{base_path}"',
                    )
                    page = page.replace("<!-- dashboard-header -->", dashboard_header(path))
                    if path == "/examples":
                        page = page.replace('data-browser-mode="parts"', 'data-browser-mode="examples"')
                    # Family authentication lives at the origin root, not the dashboard mount.
                    page = re.sub(r'href="/(?!family(?:/|"))', f'href="{base_path}/', page)
                    page = page.replace('src="/', f'src="{base_path}/')
                    if notice:
                        page = page.replace(
                            "<body>",
                            f'<body><p class="context" role="status">{html.escape(notice)}</p>',
                        )
                    body = page.encode()
                self.send_body(200, body, content_type)
            else:
                self.respond(404, {"error": "Not found"})

        def respond(self, status: int, value: Any) -> None:
            self.send_body(
                status,
                json.dumps(value, allow_nan=False).encode(),
                "application/json",
            )

        def send_movie(self, path: Path) -> None:
            size = path.stat().st_size
            start, end = 0, size - 1
            requested = self.headers.get("Range")
            if requested:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
                if not match or not any(match.groups()):
                    self.send_body(416, b"", "video/mp4", {"Content-Range": f"bytes */{size}"})
                    return
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), size - 1) if last else size - 1
                else:
                    start = max(0, size - int(last))
                if not 0 <= start <= end < size:
                    self.send_body(416, b"", "video/mp4", {"Content-Range": f"bytes */{size}"})
                    return
            with path.open("rb") as stream:
                stream.seek(start)
                body = stream.read(end - start + 1)
            headers = {"Accept-Ranges": "bytes"}
            if requested:
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            self.send_body(206 if requested else 200, body, "video/mp4", headers)

        def send_body(self, status: int, body: bytes | BinaryIO, content_type: str,
                      headers: dict[str, str] | None = None) -> None:
            try:
                if isinstance(body, bytes):
                    size = len(body)
                else:
                    body.seek(0, 2)
                    size = body.tell()
                    body.seek(0)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(size))
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'self'; style-src 'self'; "
                    "connect-src 'self'; img-src 'self'; media-src 'self'; frame-ancestors 'none'",
                )
                self.end_headers()
                if isinstance(body, bytes):
                    self.wfile.write(body)
                else:
                    while chunk := body.read(64 * 1024):
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                LOGGER.debug("Client disconnected while receiving %s", self.path)

        def log_message(self, format: str, *args: Any) -> None:
            LOGGER.debug(format, *args)

    class DashboardServer(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            buckets.stop_cache()

    server = DashboardServer((host, port), Handler)
    if cache_buckets:
        buckets.start_cache()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--base-path", default="", help="Reverse-proxy prefix, e.g. /lego-robot")
    parser.add_argument("--notice", default="", help="Deployment status shown on both pages")
    parser.add_argument("--lego-catalog-root", type=Path,
                        help="Read-only directory containing versioned LEGO catalog releases")
    parser.add_argument("--lego-episode-root", type=Path,
                        help="Read-only directory containing immutable episode SQLite releases")
    parser.add_argument("--bucket-dashboard-root", type=Path,
                        help="Read-only directory containing the current.sqlite3 dashboard store")
    parser.add_argument("--review-root", type=Path,
                        help="Read-only review media from so101.review_build (default <workspace>/review)")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Run directory does not exist: {args.root}")
    logging.basicConfig(level=logging.INFO)
    try:
        server = make_server(args.root, args.host, args.port, args.base_path, args.notice,
                             args.lego_catalog_root, args.lego_episode_root, args.bucket_dashboard_root,
                             cache_buckets=True, review_root=args.review_root)
    except ValueError as error:
        parser.error(str(error))
    print(f"RL dashboard: http://{args.host}:{server.server_port}{args.base_path.rstrip('/')}/",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
