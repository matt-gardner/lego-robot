import importlib.util
from pathlib import Path


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/pile_failure_index.py"
    spec = importlib.util.spec_from_file_location("pile_failure_index", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def metrics(env_mm, onset=None):
    return dict(top_movers=[dict(index=3, part_id="3070b", envelope_mm=env_mm, peak_speed_mm_s=1.0, onset_s=onset)],
                parts_moving_over_floor=2, parts=10, gate=dict(worst_path_m=0.002))


def test_run_version():
    mod = module()
    assert mod.run_version("piles-rust-v10-066-list23") == "v10"
    assert mod.run_version("piles-rust-v9-066") == "v9"
    assert mod.run_version("piles-rust-v11b-067-list23-settle40") == "v11b"


def test_join_marks_visible_sorts_and_attaches_classes():
    mod = module()
    rows = mod.join_rows(
        [("seed_1/failed_a", metrics(0.05)), ("seed_2/failed_b", metrics(4.0, 31.2)), ("seed_3/failed_c", metrics(2.0))],
        {"seed_1/failed_a": dict(class_="x", **{"class": "JITTER", "net_mm": 0.01, "dominant_hz": 250.0})}, 1.5)
    assert [r["pile"] for r in rows] == ["seed_2/failed_b", "seed_3/failed_c", "seed_1/failed_a"]
    assert [r["visible"] for r in rows] == [True, True, False]
    assert rows[2]["klass"] == "JITTER" and rows[2]["dominant_hz"] == 250.0 and rows[0]["klass"] is None
    md = mod.markdown("run", rows, 1.5)
    assert "2 visibly moving" in md and "still moving" in md and "(seed_1_failed_a/note.md)" in md
