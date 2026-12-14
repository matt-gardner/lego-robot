"""Resolve episode sources recorded in ``collection.json`` and data-split files.

Collections with ``"source_base": "collection"`` record each episode source relative to the
collection directory, so the same files load under any data root. Older collections record
sources exactly as readers should use them and are returned unchanged.
"""
from __future__ import annotations

from pathlib import Path

SOURCE_BASE = "collection"


def resolve_sources(collection: Path, sources, base: str | None) -> list[str]:
    if base is None:
        return list(sources)
    if base != SOURCE_BASE:
        raise ValueError(f"Unsupported episode source base: {base}")
    resolved = []
    for source in sources:
        path = Path(source)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Collection-relative source must stay inside the collection: {source}")
        resolved.append(str(Path(collection) / path))
    return resolved


def collection_sources(collection: Path, report: dict) -> list[str]:
    """Successful episode directories of ``collection/collection.json`` as readable paths."""
    return resolve_sources(collection, report["successful_episodes"], report.get("source_base"))


def split_sources(collection: Path, split: dict) -> dict:
    """Training/validation sources of a data split, resolved against its collection."""
    base = split.get("source_base")
    resolved = dict(split)
    resolved.pop("source_base", None)
    if "validation" in split:
        resolved["validation"] = resolve_sources(collection, split["validation"], base)
    if isinstance(split.get("training"), dict):
        resolved["training"] = {task: resolve_sources(collection, sources, base)
                                for task, sources in split["training"].items()}
    elif "training" in split:
        resolved["training"] = resolve_sources(collection, split["training"], base)
    return resolved


def relative_name(collection: Path, source: str) -> str:
    path = Path(source)
    relative = path.relative_to(collection) if path.is_absolute() else path
    if ".." in relative.parts or not relative.parts:
        raise ValueError(f"Episode is not inside the collection: {source}")
    return relative.as_posix()


def relativize_collection(collection: Path, report: dict) -> dict:
    """Same collection report with every episode source stored relative to ``collection``.

    ``collection`` is the directory the absolute sources were recorded under, which may be
    another host's path for the same files.
    """
    if report.get("source_base") is not None:
        raise ValueError("Collection sources are already relative")
    rewritten = dict(report, source_base=SOURCE_BASE)
    rewritten["successful_episodes"] = [
        relative_name(collection, source) for source in report["successful_episodes"]]
    if "episodes" in report:
        rewritten["episodes"] = [
            dict(row, source=relative_name(collection, row["source"])) if "source" in row else row
            for row in report["episodes"]]
    if "physical_generation" in report:
        rewritten["physical_generation"] = relative_name(collection, report["physical_generation"])
    return rewritten
