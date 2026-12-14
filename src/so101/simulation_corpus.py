"""Policy-free simulation catalog loading and trajectory reference statistics."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from so101.collection_sources import collection_sources

TASKS = ("grasp", "view", "push", "place")


def validate_clean_expert(metadata: dict, rows: list[dict]) -> None:
    """Reject recovered passes rather than relabeling their failed prefixes."""
    version = metadata.get("initial", {}).get("expert_acceptance_version")
    if version is None:
        return
    if version != 1:
        raise ValueError(f"Unsupported expert acceptance version: {version}")
    if metadata.get("outcome") != "success":
        raise ValueError("Clean expert episode did not succeed")
    retry_phases = {"grasp_retry", "retry_open", "retry_retreat", "push_realign"}
    if any(row.get("phase") in retry_phases for row in rows):
        raise ValueError("Clean expert episode contains a failed pass/retry")
    pushes = sum(
        row.get("phase") == "push" and (index == 0 or rows[index - 1].get("phase") != "push")
        for index, row in enumerate(rows)
    )
    if pushes > 1:
        raise ValueError("Clean expert episode contains multiple push passes")


@dataclass(frozen=True)
class CorpusEpisode:
    source: Path
    metadata: dict[str, Any]

    @property
    def task(self) -> str:
        return str(self.metadata["task"])


def load_catalog(collection: Path) -> dict:
    report = json.loads((collection / "collection.json").read_text())
    if "status" in report and report["status"] != "complete":
        raise ValueError(f"Simulation dataset is not complete: {collection}")
    return report


def load_corpus(collection: Path) -> dict[str, list[CorpusEpisode]]:
    report = load_catalog(collection)
    if report.get("kind") == "grasp-window-sft-v1":
        raise ValueError("Grasp-window SFT demonstrations are not full-task rollout references")
    episodes: dict[str, list[CorpusEpisode]] = defaultdict(list)
    for source_name in collection_sources(collection, report):
        source = Path(source_name)
        metadata = json.loads((source / "episode.json").read_text())
        if metadata.get("initial", {}).get("expert_acceptance_version") is not None:
            rows = [json.loads(line) for line in (source / "frames.jsonl").read_text().splitlines()]
            validate_clean_expert(metadata, rows)
        task = metadata["task"]
        if task in TASKS and metadata.get("outcome", "success") == "success":
            if "scene_version" in report and metadata["initial"]["scene_version"] != report["scene_version"]:
                raise ValueError(f"Mixed physics versions in simulation dataset: {source}")
            episodes[task].append(CorpusEpisode(source, metadata))
    missing = [task for task in TASKS if not episodes[task]]
    if missing:
        raise ValueError(f"Corpus has no episodes for: {missing}")
    return dict(episodes)


def episode_actions(episode: CorpusEpisode) -> np.ndarray:
    with (episode.source / "frames.jsonl").open() as stream:
        actions = [json.loads(line)["action"][:5] for line in stream]
    return np.asarray(actions, dtype=np.float32)


def expert_bounds(episodes: dict[str, list[CorpusEpisode]]) -> dict[str, dict[str, float]]:
    result = {}
    for task, task_episodes in episodes.items():
        lengths, jerks = [], []
        for episode in task_episodes:
            actions = episode_actions(episode)
            lengths.append(len(actions))
            jerk = np.diff(actions, n=3, axis=0)
            jerks.append(float(np.sqrt(np.mean(jerk ** 2))) if jerk.size else 0.)
        result[task] = {
            "optimal_steps": float(np.quantile(lengths, .1)),
            "jerk_p10": float(np.quantile(jerks, .1)),
            "jerk_p90": float(np.quantile(jerks, .9)),
        }
    return result
