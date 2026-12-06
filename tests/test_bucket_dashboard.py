import hashlib
import json
import tempfile
import tracemalloc

import pytest

from so101.bucket_dashboard import BucketDashboard


def current(root):
    image = b"\x89PNG\r\n\x1a\npile"
    directory = root / "piles/pile_0001"
    (directory / "tasks").mkdir(parents=True)
    (directory / "rendered.png").write_bytes(image)
    document = {
        "schema_version": 1, "manifest": {"datasets": []}, "buckets": [],
        "distance_pilots": [], "calibration": {"groups": []},
    }
    (root / "piles/metadata.json").write_text(json.dumps(document))
    (directory / "pile.json").write_text(json.dumps({
        "id": "pile_0001", "scene_id": "scene", "tags": {},
        "qualification": "unmeasured", "pieces": [],
        "rendered": {"sha256": hashlib.sha256(image).hexdigest()},
    }))
    return image


def test_reader_uses_only_canonical_directories_even_when_legacy_files_exist(tmp_path):
    image = current(tmp_path)
    (tmp_path / "current.json").write_text("invalid retired pointer")
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots/broken.json").write_text("invalid retired snapshot")
    (tmp_path / "current.sqlite3").write_text("invalid retired database")
    browser = BucketDashboard(tmp_path)
    assert len(json.loads(browser.response())["admitted_piles"]) == 1
    assert browser.image("pile_0001", 0) == (image, "image/png")
    with pytest.raises(ValueError, match="Unknown"):
        browser.image("pile_0001", -1)


def test_cache_surfaces_read_failure_instead_of_serving_stale_success(tmp_path):
    current(tmp_path)
    browser = BucketDashboard(tmp_path)
    browser.refresh_cache()
    assert len(json.loads(browser.cached())["admitted_piles"]) == 1
    (tmp_path / "piles/metadata.json").unlink()
    browser.refresh_cache()
    with pytest.raises(OSError):
        browser.cached()


def test_image_digest_is_checked_on_read(tmp_path):
    current(tmp_path)
    (tmp_path / "piles/pile_0001/rendered.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest differs"):
        BucketDashboard(tmp_path).image("pile_0001", 0)


def test_refresh_keeps_only_serialized_inventory_and_does_not_decode_large_documents(tmp_path, monkeypatch):
    current(tmp_path)
    browser = BucketDashboard(tmp_path)

    def reject_decode(*args):
        raise AssertionError("Cache refresh must not retain a second decoded inventory")

    monkeypatch.setattr("so101.bucket_dashboard.current_inventory", reject_decode)
    browser.refresh_cache()
    before = browser.cached()
    browser.refresh_cache()
    assert isinstance(before, bytes)
    assert browser.cached() == before


def task_fixture(root, piles=1, tasks=2, rich=False):
    current(root)
    metadata = json.loads((root / "piles/metadata.json").read_text())
    metadata["calibration"]["groups"] = [
        {"problem_id": "pile_0001:0", "assistance": 0, "successes": 2,
         "trajectories": [{}, {}, {}, {}], "provenance": {"seed": 123}},
        {"problem_id": "pile_0001:1", "assistance": 0, "successes": 4, "attempts": 4},
    ]
    if rich:
        metadata["distance_pilots"] = [{
            "id": f"pilot-{i}", "problems": [{"provenance": "p" * 450000}],
            "groups": [{"provenance": "g" * 60000}], "manifest": {"provenance": "m" * 60000},
        } for i in range(3)]
        metadata["manifest"]["datasets"] = [{
            "dataset_id": f"dataset-{i}", "label": f"Dataset {i}",
            "protocol": {"horizon": 300, "measurement_scope": "screening"},
            "provenance": "d" * 100000,
        } for i in range(2)]
        metadata["buckets"] = [{
            "id": "current:40-pieces", "label": "40 pieces", "provenance": "b" * 100000,
            "tasks": [{"task": kind, "provenance": "t" * 10000}
                      for kind in ("grasp", "push", "place", "lift")],
        }]
    (root / "piles/metadata.json").write_text(json.dumps(metadata))
    for i in range(1, piles + 1):
        directory = root / f"piles/pile_{i:04d}"
        (directory / "tasks").mkdir(parents=True, exist_ok=True)
        (directory / "pile.json").write_text(json.dumps({
            "id": directory.name, "scene_id": f"scene-{i}",
            "tags": {"piece_count": 40, **({"provenance": "a" * 3500} if rich else {})},
            "qualification": "unmeasured",
            "piece_coordinates": {"pieces": [
                {"id": f"piece-{p}", "position_m": [0.1, 0.2, 0.3],
                 "target_bbox_xyxy": [1, 2, 3, 4]} for p in range(40)],
                "piece_image_width": 320, "piece_image_height": 240,
                **({"piece_camera": {"provenance": "c" * 750},
                    "piece_coordinate_provenance": "r" * 400} if rich else {})},
        }))
        for t in range(tasks):
            (directory / f"tasks/task_{t:03d}.json").write_text(json.dumps({
                "schema_version": 1, "id": f"{directory.name}:{t}",
                "task": ("grasp", "push", "place", "lift")[t % 4] if rich else "grasp",
                "bucket": "current:40-pieces", "source": {"scene_id": f"scene-{i}"},
                "tags": {"scene": {"piece_count": 40, **({
                    "unique_piece_count": 4, "unique_color_count": 2,
                    "color_counts": {"red": 20, "blue": 20},
                    "view_obstructions": {"count": 1, "provenance": "v" * 2000},
                    "provenance": "s" * 2000,
                } if rich else {})}, "provenance": "x" * 2000,
                         "needle": "unique-search-term" if t == 0 and i == 1 else ""},
                "feasibility": {"measured": False},
            }))


def test_summary_counts_search_and_detail_preserve_full_api(tmp_path):
    task_fixture(tmp_path)
    metadata_path = tmp_path / "piles/metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["manifest"] = {"progress": None, "datasets": [{"progress": None, "protocol": None}]}
    metadata_path.write_text(json.dumps(metadata))
    browser = BucketDashboard(tmp_path)
    summary = json.loads(browser.summary())
    full = json.loads(browser.response())
    row = summary["problems"]["problems"][0]
    assert row["problem_count"] == 2
    assert row["measured_problem_count"] == 2
    assert row["groups"] == [
        {"attempts": 4, "successes": 2, "assistance": 0},
        {"attempts": 4, "successes": 4, "assistance": 0},
    ]
    assert summary["manifest"]["snapshot_id"] == full["manifest"]["snapshot_id"]
    assert summary["manifest"]["progress"] is None
    assert summary["manifest"]["datasets"] == [{"progress": None, "protocol": None}]
    assert "pieces" not in summary["admitted_piles"][0]
    assert summary["admitted_piles"][0]["piece_count"] == 40
    assert json.loads(browser.pile_detail("pile_0001")) == full["admitted_piles"][0]
    assert full["problems"]["problems"][0]["tags"]["provenance"] == "x" * 2000
    assert full["calibration"]["groups"][0]["provenance"] == {"seed": 123}
    with tempfile.TemporaryFile() as output:
        browser.write_response(output)
        output.seek(0)
        assert output.read() == browser.response()
    searched = json.loads(browser.summary("UNIQUE-SEARCH-TERM"))
    assert searched["problems"]["problems"][0]["problem_count"] == 1
    assert searched["problems"]["problems"][0]["measured_problem_count"] == 1
    assert json.loads(browser.summary("absent"))["problems"]["problems"] == []
    with pytest.raises(ValueError, match="Unknown"):
        browser.pile_detail("../pile_0001")
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "piles/pile_9999").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        browser.pile_detail("pile_9999")


def test_summary_payload_is_bounded_by_piles_not_task_provenance(tmp_path):
    # Same order of population as the live report: 155 piles, ~32k tasks.
    task_fixture(tmp_path, piles=155, tasks=208, rich=True)
    browser = BucketDashboard(tmp_path)
    full = browser.response()
    lean = browser.summary()
    summary = json.loads(lean)
    assert sum(row["problem_count"] for row in summary["problems"]["problems"]) == 32240
    assert len(summary["problems"]["problems"]) == 620
    assert len(summary["admitted_piles"]) == 155
    # 384 KiB allows over 2 KiB per pile for four task-kind rows and previews.
    # Large pilot, dataset, camera and tag receipts must remain on demand too.
    assert len(lean) < 384 * 1024
    assert len(lean) < len(full) / 50
    assert summary["distance_pilots"] == {"count": 3, "detail_available": True}
    assert summary["manifest"]["datasets"][0] == {
        "dataset_id": "dataset-0", "label": "Dataset 0",
        "protocol": {"horizon": 300, "measurement_scope": "screening"},
    }
    assert summary["admitted_piles"][0]["tags"] == {"piece_count": 40}
    assert "piece_camera" not in summary["admitted_piles"][0]
    assert json.loads(browser.pile_detail("pile_0001"))["tags"]["provenance"] == "a" * 3500
    publication = json.loads(browser.publication_detail())
    assert publication["distance_pilots"][0]["problems"][0]["provenance"] == "p" * 450000
    assert publication["manifest"]["datasets"][0]["provenance"] == "d" * 100000
    assert json.loads(browser.summary("a" * 100))["admitted_piles"][0]["id"] == "pile_0001"
    print(f"synthetic 155 piles / 32240 tasks: full={len(full)} summary={len(lean)} bytes")
    tracemalloc.start()
    try:
        with tempfile.TemporaryFile() as output:
            browser.write_response(output)
            assert output.tell() == len(full)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The legacy HTTP path must not allocate another ~72 MB response body.
    assert peak < 32 * 1024 * 1024
    print(f"synthetic full-response spool peak Python allocation={peak} bytes")
