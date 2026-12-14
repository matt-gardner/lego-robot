import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest

from so101 import cloud_training as cloud
from so101.collection_sources import collection_sources, relativize_collection, split_sources
from so101.control_model.simulation_dataset import EntityTrajectoryDataset
from so101.episode_storage import EpisodeStorage, consolidate
from so101.simulation_corpus import TASKS, load_corpus


def relative_collection(root):
    collection = root / "data/collection"
    sources = []
    for index, task in enumerate(task for task in TASKS for _ in range(2)):
        source = collection / f"episode_{index}"
        source.mkdir(parents=True)
        sources.append(str(source))
        (source / "episode.json").write_text(json.dumps({
            "task": task, "pair_id": str(index // 2), "initial": {},
        }))
        rows = []
        for frame in range(3):
            image = f"{frame}.jpg"
            assert cv2.imwrite(str(source / image), np.full((8, 8, 3), index * 30 + frame, np.uint8))
            rows.append({
                "image": image, "phase": "approach", "state": [float(index + frame)] * 6,
                "action": [float(index - frame)] * 6,
                "command_boxes": [[.5, .5, .1, 0., 0.]], "command_visibility": [1],
                "command_depth_m": [.2], "command_depth_valid": [1], "command_roles": ["object"],
            })
        (source / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = relativize_collection(collection, {"successful_episodes": sources})
    (collection / "collection.json").write_text(json.dumps(report))
    split = {"source_base": "collection", "training": {"grasp": ["episode_0"]},
             "validation": ["episode_1"]}
    (collection / "split.json").write_text(json.dumps(split))
    return collection


def test_relativized_collection_loads_identically_through_every_reader_from_two_roots(tmp_path):
    first = relative_collection(tmp_path / "container")
    second = tmp_path / "host/data/collection"
    shutil.copytree(first.parent.parent, second.parent.parent)
    storage = tmp_path / "episodes.sqlite"
    consolidate(first, storage)
    loaded = []
    for collection in (first, second):
        report = json.loads((collection / "collection.json").read_text())
        sources = collection_sources(collection, report)
        assert all(Path(source).parent == collection for source in sources)
        corpus = load_corpus(collection)
        assert {episode.source.parent for rows in corpus.values() for episode in rows} == {collection}
        split = split_sources(collection, json.loads((collection / "split.json").read_text()))
        assert split["validation"] == [str(collection / "episode_1")]
        plain = EntityTrajectoryDataset(collection, 2, 2, excluded_sources=tuple(split["validation"]))
        packed = EntityTrajectoryDataset(collection, 2, 2, excluded_sources=tuple(split["validation"]),
                                         storage_path=storage)
        assert [source.parent for source, _, _ in packed.episodes] == [collection] * 7
        assert [row for _, _, row in plain.episodes] == [row for _, _, row in packed.episodes]
        assert plain.samples == packed.samples
        np.testing.assert_array_equal(plain[0]["images"].numpy(), packed[0]["images"].numpy())
        with EpisodeStorage(storage) as opened:
            opened.verify_sources(collection)
        loaded.append(plain.samples)
    assert loaded[0] == loaded[1]


def test_cloud_staging_uses_resolved_workspace_relative_sources(tmp_path, monkeypatch):
    collection = relative_collection(tmp_path)
    monkeypatch.setattr(cloud, "ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "outputs/base").mkdir(parents=True)
    files = cloud.stage_files(
        {"checkpoint": "outputs/base", "collection": "data/collection"},
        json.loads((collection / "split.json").read_text()),
    )
    assert Path("data/collection/episode_1/frames.jsonl") in files
    assert not any(path.is_absolute() for path in files)
    with pytest.raises(ValueError, match="workspace-relative"):
        cloud.stage_files({"checkpoint": "outputs/base", "collection": str(collection)},
                          {"training": {}, "validation": []})


def test_relative_sources_cannot_escape_the_collection(tmp_path):
    with pytest.raises(ValueError, match="inside the collection"):
        collection_sources(tmp_path, {"source_base": "collection", "successful_episodes": ["../x"]})
