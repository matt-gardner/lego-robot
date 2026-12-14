"""Precompute the dashboard Review tab: sampled trajectories, pile replays and part QC.

Writes ``<review-root>/index.json`` plus media under ``trajectories/``, ``piles/`` and
``parts/``. Sampling is deterministic for a given ``--seed``. Nothing is rendered on request
by the dashboard; it only serves these files read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from so101 import pile_task_generator, review_parts, review_piles, review_teacher, review_trajectories

RENDER_NOTE = ("Review videos use MuJoCo's fast rasterizer (cheap preview settings), not the "
               "path-traced photoreal renderer used for training. Panels labelled TRAINING show "
               "the actual photoreal frames used for SFT where they exist.")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=float))
    temporary.chmod(0o644)
    temporary.replace(path)


def target_label(piles_root: Path, pile: str | None, instance: str | None) -> str | None:
    """``object_00040 (part 3563, teal)`` from the pile's scene plan."""
    if not instance:
        return None
    plan = piles_root / pile / "scene_plan.json" if pile else None
    if plan is None or not plan.is_file():
        return instance
    for obj in json.loads(plan.read_text()).get("objects", []):
        if obj.get("instance_id") == instance:
            details = ", ".join(filter(None, [f"part {obj.get('part_id')}", obj.get("color")]))
            return f"{instance} ({details})"
    return instance


def task_summary(piles_root: Path, pile: str | None, key: str | None) -> dict | None:
    if not pile or not key:
        return None
    path = piles_root / pile / "tasks" / f"{key}.json"
    if not path.is_file():
        return None
    task = json.loads(path.read_text())
    keep = ("task_id", "kind", "instruction", "target", "target_part_id", "difficulty",
            "success", "assistance", "assistance_checkpoints", "tags")
    return {key: task[key] for key in keep if key in task}


def build_trajectories(piles_root: Path, output: Path, limit: int | None) -> dict:
    directory = output / "trajectories"
    directory.mkdir(parents=True, exist_ok=True)
    discovered = review_trajectories.discover(piles_root)
    # Show admitted trajectories and rendered ones awaiting the spot check that admits them;
    # rejected ones are never saved.
    records = [record for record in discovered if record["review_state"] is not None]
    pending = sum(record["review_state"] == "needs_spot_check" for record in records)
    excluded = len(discovered) - len(records)
    records.sort(key=lambda record: (record["pile_id"] or "", record["id"]))
    if limit is not None:
        records = records[:limit]
    for record in records:
        started = time.monotonic()
        record["task_detail"] = task_summary(piles_root, record["pile_id"], record["task_key"])
        record["target_label"] = target_label(piles_root, record["pile_id"], record["target"])
        try:
            record.update(review_trajectories.render_trajectory(
                record, piles_root, directory / f"{record['id']}.mp4"))
        except Exception as error:  # surfaced in the UI rather than aborting the build
            record["render_error"] = f"{type(error).__name__}: {error}"
        record["render_seconds"] = time.monotonic() - started
        print(f"trajectory {record['id']} {record['pile_id']} {record.get('video') or record.get('render_error')}",
              flush=True)
    photoreal = sum(record["training_admission"] for record in records)
    withdrawn = sorted({json.loads(path.read_text()).get("withdrawal_reason")
                        for path in (piles_root / "sft").glob("*/*/admission.json")} - {None})
    return {
        "items": records, "count": len(records), "photoreal_admitted": photoreal,
        "needs_spot_check": pending,
        "excluded_not_admitted": excluded, "withdrawals": withdrawn, "render_note": RENDER_NOTE,
        "coverage_notes": [
            "Recorded trajectories exist only for the continuous-grasp SFT collection: a grasp "
            "approach/closure window, not a full pick-and-place task.",
            "No full-task (lift/transport/place) trajectories have been recorded for any pile.",
            "No assisted-RL trajectories or assistance levels are recorded; pile task files carry "
            "assistance checkpoints but no assistance values.",
            f"{photoreal} traces admitted to training and {pending} rendered traces awaiting the "
            f"spot check that admits them are shown; {excluded} rejected or "
            "failed traces are excluded because they are never saved.",
        ],
    }


def build_piles(piles_root: Path, manifest: Path, model_root: Path, output: Path,
                count: int, seed: int) -> dict:
    directory = output / "piles"
    directory.mkdir(parents=True, exist_ok=True)
    piles = sorted(path for path in piles_root.glob("pile_*") if (path / "scene_plan.json").is_file())
    # Only the current generator can re-run a pile; older generators' piles are not replayable.
    current = hashlib.sha256(Path(pile_task_generator.__file__).read_bytes()).hexdigest()
    eligible = [path for path in piles if json.loads((path / "problem.json").read_text()).get(
        "generator_sha256") == current] if all((path / "problem.json").is_file() for path in piles) else []
    skipped = len(piles) - len(eligible)
    piles = eligible or piles
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(len(piles), size=min(count, len(piles)), replace=False).tolist())
    items = []
    for index in chosen:
        pile = piles[index]
        try:
            item = review_piles.replay_pile(pile, manifest, model_root, directory / f"{pile.name}.mp4")
        except Exception as error:
            item = {"pile_id": pile.name, "status": "error", "reason": f"{type(error).__name__}: {error}"}
        saved = pile / "rendered.png"
        if saved.is_file():
            shutil.copyfile(saved, directory / f"{pile.name}-saved.png")
            (directory / f"{pile.name}-saved.png").chmod(0o644)
            item["saved_image"] = f"{pile.name}-saved.png"
        print(f"pile {pile.name} {item['status']} {item.get('reason') or ''}", flush=True)
        items.append(item)
    return {
        "items": items, "count": len(items), "not_replayable_older_generator": skipped,
        "tolerance": review_piles.REPLAY_TOLERANCE,
        "policy": ("A settling video is shown only when re-running the generator reproduces the saved "
                   "settled state (every qpos within tolerance and identical settle time). Otherwise "
                   "the mismatch is reported and only the saved settled render is shown."),
        "render_note": RENDER_NOTE,
    }


def build_new_piles(pieces_root: Path, model_root: Path, output: Path, count: int, seed: int,
                    max_pieces: int = 60) -> dict:
    directory = output / "new_piles"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    items = []
    for sequence in range(count):
        # Clamped rather than redrawn so earlier piles keep their counts. An 80-piece pile
        # exceeded the 6 GiB container limit during generation.
        pieces = min(int(rng.integers(24, 81)), max_pieces)
        saved = directory / f"new_{seed}_{sequence:04d}.json"
        # Each pile takes about an hour, so a restarted build resumes from their records.
        if saved.is_file():
            items.append(json.loads(saved.read_text()))
            continue
        try:
            item = review_piles.record_new_pile(pieces_root / "catalog.json", model_root, directory,
                                                seed=seed, sequence=sequence, count=pieces)
        except Exception as error:
            item = {"pile_id": f"new_{seed}_{sequence:04d}", "status": "error",
                    "reason": f"{type(error).__name__}: {error}"}
        print(f"new pile {item['pile_id']} {item['status']} {item.get('reason') or ''}", flush=True)
        # Deterministic generator rejections are recorded too; only exceptions are retried.
        if item["status"] != "error":
            write_json(saved, item)
        items.append(item)
    # Failed generations are never saved as piles, so they stay in the manifest only, not as cards.
    shown = [item for item in items if item["status"] == "recorded_at_generation"]
    failed = [{key: item.get(key) for key in ("pile_id", "status", "reason")}
              for item in items if item["status"] != "recorded_at_generation"]
    return {"items": shown, "count": len(shown), "failed": failed, "render_note": RENDER_NOTE,
            "policy": ("Fresh piles generated here by the current pile_task_generator (airborne, full "
                       "catalog, obstacles) with the frame recorder attached to the real generation "
                       "run. Each video is the actual process that produced the pile it shows. These "
                       "are review samples, not members of the training pile pool.")}


def build_teacher(workspace: Path, output: Path) -> dict | None:
    """Copy the newest scripted-vs-LM-teacher comparison (JSON, videos, command images)."""
    root = workspace.parent / "outputs" / "teacher_vs_scripted"
    runs = sorted(root.glob("*/comparison.json"), key=lambda path: path.stat().st_mtime)
    if not runs:
        return None
    source = runs[-1].parent
    target = output / "teacher" / source.name
    comparison = json.loads(runs[-1].read_text())
    counts: dict[str, dict[str, int]] = {}
    for task in comparison.get("tasks", []):
        task["target_label"] = target_label(workspace / "piles", task.get("pile"), task.get("target"))
        for name, summary in task.get("runs", {}).items():
            accepted = summary.get("outcome") == "success"
            tally = counts.setdefault(name, {"accepted": 0, "rejected": 0})
            tally["accepted" if accepted else "rejected"] += 1
            summary["accepted"] = accepted
            summary["review_media"] = []
            # Failed runs are never saved, so only their numbers are kept, not their media.
            if not accepted:
                continue
            directory = Path(summary.get("directory") or "")
            names = [summary.get("video")] + [str(directory / f"command_{view}.jpg")
                                              for view in ("overview", "closeup", "wrist")]
            copied = []
            for name in filter(None, names):
                path = (source / name).resolve()
                if path.is_relative_to(source.resolve()) and path.is_file():
                    destination = target / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
                    copied.append(name)
            summary["review_media"] = [f"{source.name}/{name}" for name in copied]
            if summary.get("video") in copied:
                # Replace the copied video with one carrying the target/goal boxes, rendered from
                # the run's recorded qpos; on any mismatch the original unboxed video stays.
                boxed = target / f"{summary['video']}.boxed.mp4"
                try:
                    summary["video_boxes"] = review_teacher.render_boxed_run(
                        source / directory, workspace / "piles" / str(task.get("pile")) / "model.mjb", boxed)
                    boxed.replace(target / summary["video"])
                except Exception as error:
                    boxed.unlink(missing_ok=True)
                    summary["video_box_error"] = f"{type(error).__name__}: {error}"
    return {"run": source.name, "source": str(source), "comparison": comparison, "counts": counts,
            "note": ("Scripted expert vs simulated LM teacher on the same task. Only runs the "
                     "physics grader accepted are shown; rejected runs are counted per side. The "
                     "teacher's own claim is shown beside the grade so false claims are visible. "
                     "Videos: wrist | angled overview, MuJoCo preview render; the overview is "
                     "re-rendered from the recorded states with the target piece boxed in magenta.")}


def build_parts(pieces_root: Path, output: Path, count: int, seed: int) -> dict:
    directory = output / "parts"
    directory.mkdir(parents=True, exist_ok=True)
    catalog = review_parts.load_catalog_json(pieces_root)
    items = []
    for entry in review_parts.sample_parts(catalog, count, seed):
        try:
            item = review_parts.review_part(entry, pieces_root, directory)
        except Exception as error:
            item = {"part_id": entry["part_id"], "description": entry.get("description"),
                    "error": f"{type(error).__name__}: {error}"}
        print(f"part {entry['part_id']} {item.get('error') or 'ok'}", flush=True)
        items.append(item)
    counts = catalog.get("status_counts") or {}
    return {"items": items, "count": len(items), "catalog_status_counts": counts,
            "catalog_id": catalog.get("catalog_id"), "render_note": RENDER_NOTE}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Data workspace containing pieces/ and piles/")
    parser.add_argument("--output", type=Path, help="Review root (default <workspace>/review)")
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--parts", type=int, default=20)
    parser.add_argument("--piles", type=int, default=10)
    parser.add_argument("--new-piles", type=int, default=6,
                        help="Fresh piles recorded during generation")
    parser.add_argument("--new-pile-max-pieces", type=int, default=60,
                        help="Cap on sampled piece counts (memory scales with pieces)")
    parser.add_argument("--trajectories", type=int, default=None, help="Limit traces (default all)")
    parser.add_argument("--sections", default="trajectories,teacher,new_piles",
                        help="Also available: piles (re-run existing piles; diverges across platforms), "
                             "parts (catalog part QC review)")
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    workspace = args.workspace.resolve()
    output = (args.output or workspace / "review").resolve()
    output.mkdir(parents=True, exist_ok=True)
    piles_root, pieces_root = workspace / "piles", workspace / "pieces"
    index_path = output / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else {}
    sections = set(args.sections.split(","))
    if "trajectories" in sections:
        index["trajectories"] = build_trajectories(piles_root, output, args.trajectories)
        write_json(index_path, index)
    if "piles" in sections:
        index["piles"] = build_piles(piles_root, pieces_root / "catalog.json",
                                     piles_root / "assets" / "robot-model", output, args.piles, args.seed)
        write_json(index_path, index)
    if "new_piles" in sections:
        index["new_piles"] = build_new_piles(pieces_root, piles_root / "assets" / "robot-model",
                                             output, args.new_piles, args.seed, args.new_pile_max_pieces)
        write_json(index_path, index)
    if "teacher" in sections:
        index["teacher"] = build_teacher(workspace, output)
        write_json(index_path, index)
    if "parts" in sections:
        index["parts"] = build_parts(pieces_root, output, args.parts, args.seed)
    index.update(schema_version=1, seed=args.seed,
                 generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    write_json(index_path, index)
    for path in output.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


if __name__ == "__main__":
    main()
