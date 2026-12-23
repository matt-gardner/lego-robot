import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from so101.rl_dashboard import make_server
from so101 import review_build
from so101.review_build import build_teacher


@pytest.fixture
def review_server(tmp_path):
    review = tmp_path / "review"
    (review / "piles").mkdir(parents=True)
    (review / "index.json").write_text(json.dumps({"schema_version": 1, "piles": {"items": []}}))
    (review / "piles/pile_0001.mp4").write_bytes(b"0123456789")
    (tmp_path / "secret.png").write_bytes(b"secret")
    runs = tmp_path / "outputs"
    runs.mkdir()
    server = make_server(runs, "127.0.0.1", 0, "/lego-robot", review_root=review)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/lego-robot"
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_review_page_index_and_ranged_media(review_server):
    with urlopen(review_server + "/review") as response:
        page = response.read().decode()
    assert 'data-base-path="/lego-robot"' in page
    assert 'href="/lego-robot/review" aria-current="page"' in page
    assert '<script src="/lego-robot/review.js">' in page
    with urlopen(review_server + "/lego") as response:
        assert 'href="/lego-robot/review"' in response.read().decode()
    with urlopen(review_server + "/api/review") as response:
        assert json.load(response)["schema_version"] == 1
    request = Request(review_server + "/api/review/media?path=piles/pile_0001.mp4",
                      headers={"Range": "bytes=2-4"})
    with urlopen(request) as response:
        assert response.status == 206 and response.read() == b"234"


def test_review_merges_separately_published_geometry(review_server, tmp_path):
    geometry = tmp_path / "review/geometry"
    geometry.mkdir()
    (geometry / "manifest.json").write_text(json.dumps({"solid_geoms": 61, "images": []}))
    with urlopen(review_server + "/api/review") as response:
        body = json.load(response)
    assert body["schema_version"] == 1 and body["geometry"]["solid_geoms"] == 61


def test_review_current_catalog_manifest_and_media_preserve_other_sections(review_server, tmp_path):
    geometry = tmp_path / "review/geometry"
    images = geometry / "current"
    images.mkdir(parents=True)
    media = b"catalog image route fixture"
    (images / "3684c-comparison.png").write_bytes(media)
    manifest = {
        "schema": "catalog-review-v2", "part": "Current catalog work", "part_count": 1,
        "generated_at": "2026-12-15T00:00:00+00:00",
        "notes": ["Source/CAD only; independent checks and Rust test pending."],
        "images": [{"file": "current/3684c-comparison.png", "caption": "3684c — source beside collision"}],
    }
    (geometry / "manifest.json").write_text(json.dumps(manifest))
    with urlopen(review_server + "/api/review") as response:
        body = json.load(response)
    assert body["geometry"] == manifest
    assert body["piles"] == {"items": []}
    with urlopen(review_server + "/api/review/media?path=geometry/current/3684c-comparison.png") as response:
        assert response.headers["Content-Type"] == "image/png"
        assert response.read() == media


@pytest.mark.parametrize("name", ["../secret.png", "index.json", "piles/missing.mp4", ""])
def test_review_media_is_contained_to_review_media(review_server, name):
    with pytest.raises(HTTPError) as caught:
        urlopen(review_server + "/api/review/media?path=" + name)
    assert caught.value.code == 404


def test_status_page_serves_published_status(review_server, tmp_path):
    with urlopen(review_server + "/status") as response:
        assert 'href="/lego-robot/status" aria-current="page"' in response.read().decode()
    with pytest.raises(HTTPError) as caught:
        urlopen(review_server + "/api/status")
    assert caught.value.code == 404
    (tmp_path / "status").mkdir()
    (tmp_path / "status/status.json").write_text(json.dumps({"running": [{"title": "x"}]}))
    (tmp_path / "status/sections").mkdir()
    (tmp_path / "status/sections/10-render.md").write_text("# Rendering\nstate: running\n")
    with urlopen(review_server + "/api/status") as response:
        body = json.load(response)
    assert body["running"][0]["title"] == "x"
    assert body["sections"] == [{"id": "10-render", "markdown": "# Rendering\nstate: running\n"}]


def test_teacher_review_keeps_only_accepted_run_media(tmp_path):
    run = tmp_path / "outputs/teacher_vs_scripted/run1"
    for name in ("good", "bad"):
        (run / name).mkdir(parents=True)
        (run / name / "video.mp4").write_bytes(b"mp4")
    runs = {"scripted": {"outcome": "success", "directory": "good", "video": "good/video.mp4"},
            "teacher-x": {"outcome": "failed", "directory": "bad", "video": "bad/video.mp4"}}
    (run / "comparison.json").write_text(json.dumps({"tasks": [{"runs": runs}]}))
    workspace = tmp_path / "lego-canonical"
    section = build_teacher(workspace, tmp_path / "review")
    assert section["counts"] == {"scripted": {"accepted": 1, "rejected": 0},
                                 "teacher-x": {"accepted": 0, "rejected": 1}}
    kept = section["comparison"]["tasks"][0]["runs"]
    assert kept["scripted"]["review_media"] == ["run1/good/video.mp4"]
    assert kept["teacher-x"]["review_media"] == []
    assert not (tmp_path / "review/teacher/run1/bad").exists()


def test_new_piles_hide_failed_generations(tmp_path, monkeypatch):
    def record(catalog, models, directory, seed, sequence, count):
        if sequence == 1:
            return {"pile_id": "b", "status": "generation_failed", "reason": "did not settle"}
        if sequence == 2:
            raise RuntimeError("boom")
        return {"pile_id": "a", "status": "recorded_at_generation"}

    monkeypatch.setattr(review_build.review_piles, "record_new_pile", record)
    section = review_build.build_new_piles(tmp_path, tmp_path, tmp_path / "out", 3, seed=1)
    assert [item["pile_id"] for item in section["items"]] == ["a"]
    assert section["count"] == 1
    assert [(f["pile_id"], f["status"]) for f in section["failed"]] == [
        ("b", "generation_failed"), ("new_1_0002", "error")]
    # Rejections are saved so a restart skips them; exceptions are retried.
    assert (tmp_path / "out/new_piles/new_1_0001.json").is_file()
    assert not (tmp_path / "out/new_piles/new_1_0002.json").exists()


def test_overlay_boxes_the_target_and_flags_hidden_goal():
    mujoco = pytest.importorskip("mujoco")
    from so101 import review_overlay
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <camera name="top" pos="0 0 1" xyaxes="1 0 0 0 1 0"/>
      <body name="piece" pos=".05 0 0"><geom type="box" size=".01 .01 .01"/></body>
    </worldbody></mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 120, 160) as renderer:
        renderer.update_scene(data, camera="top")
        image = renderer.render()
        boxes = review_overlay.task_boxes(model, data, "piece", {"destination_xy": [5., 5.], "tolerance_m": .02})
        drawn = review_overlay.draw(image.copy(), renderer, boxes)
    magenta = np.argwhere(np.all(drawn == review_overlay.TARGET_RGB, axis=-1))
    assert len(magenta)
    centre = magenta.mean(axis=0)
    assert centre[1] > 80 and abs(centre[0] - 60) < 6  # piece sits right of image centre
    assert np.any(drawn[100:, :80] != image[100:, :80])  # off-screen goal: "goal: not visible" text


@pytest.mark.parametrize("admitted", [False, True])
def test_review_discovers_grasp_window_collections_pending_spot_check(tmp_path, admitted):
    from so101 import review_trajectories

    piles = tmp_path / "lego-canonical/piles"
    collection = piles / "sft/set-v2/full/collection"
    episode = collection / "abc"
    episode.mkdir(parents=True)
    trace = {"accepted": True, "parent_task_id": "scene:task", "task": "grasp", "rows": [],
             "entry": {"root": "/elsewhere/lego-canonical/piles/sft/set-v2/families/f1"}}
    (episode / "physical-trace.json").write_text(json.dumps(trace))
    (episode / "episode.json").write_text(json.dumps(
        {"trace_sha256": review_trajectories.sha256(episode / "physical-trace.json")}))
    (collection / "collection.json").write_text(json.dumps({
        "kind": "grasp-window-sft-v1", "status": "complete", "source_base": "collection",
        "successful_episodes": ["abc"], "episodes": [{"source": "abc"}]}))
    if admitted:
        (collection / "admission.json").write_text(json.dumps({"training_admission": True}))
    [record] = review_trajectories.discover(piles)
    assert record["review_state"] == ("admitted" if admitted else "needs_spot_check")
    assert record["training_admission"] is admitted
    assert record["photoreal_episode"] == "sft/set-v2/full/collection/abc"
    assert record["family"] == "sft/set-v2/families/f1"
