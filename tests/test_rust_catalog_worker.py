"""A computed response is not a pass unless its bounded worker exits cleanly."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from so101 import rust_catalog as rc


def driver_module():
    path = Path(__file__).resolve().parents[1]/"scripts/migrate_rust_catalog.py"
    spec = importlib.util.spec_from_file_location("catalog_driver_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(tmp_path):
    return SimpleNamespace(output=tmp_path/"output", catalog=tmp_path/"canonical/catalog.json",
        solid_root=tmp_path/"solids", maximum_samples=43, slice_m=.00005, memory_mb=2048,
        source_primitive_material=False, structural_family=True, hollow_shell_family=True,
        stepped_shell_family=True, underside_pin_family=False, cut_ceiling_family=False, top_hollow_stud_family=False, protruding_tube_family=False, timeout_s=.1)


@pytest.mark.parametrize("lifecycle", ["nonzero_exit", "timeout_after_response", "clean_rejection"])
def test_completed_response_never_overrides_timeout_or_nonzero_exit(tmp_path, monkeypatch, lifecycle):
    module = driver_module()
    args = arguments(tmp_path)
    instances = []

    class Worker:
        def __init__(self, command, **kwargs):
            assert command[2] == "--_conversion-worker"
            self.request = json.loads(Path(command[3]).read_text())
            self.returncode = None
            self.waits, self.terminated = 0, False
            rc.atomic_json(self.request["destination"],
                {"ok": False, "error": "synthetic geometry rejection"} if lifecycle == "clean_rejection" else
                {"ok": True, "structure": {"synthetic_complete_response": True}})
            instances.append(self)

        def wait(self, timeout=None):
            self.waits += 1
            if lifecycle == "timeout_after_response" and self.waits == 1:
                raise subprocess.TimeoutExpired("synthetic worker", timeout)
            self.returncode = 0 if lifecycle == "clean_rejection" else (-15 if self.terminated else 17)
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            raise AssertionError("graceful termination fixture should not need kill")

    monkeypatch.setattr(module.subprocess, "Popen", Worker)
    outcome = module.convert_bounded(args, {"part_id": "fixture"}, False, scan=True)
    assert outcome["ok"] is False
    assert outcome["worker"]["transport"] == "subprocess_exec"
    assert outcome["worker"]["response_written"] is True
    if lifecycle == "clean_rejection":
        assert outcome["worker"]["exitcode"] == 0
        assert outcome["error"] == "synthetic geometry rejection"
        assert not list(args.output.glob(".worker-*.json"))
    else:
        assert outcome["worker"]["exitcode"] != 0
        assert (args.output/".worker-fixture.json").is_file()
        assert (args.output/".worker-request-fixture.json").is_file()
        expected = "wall budget" if lifecycle == "timeout_after_response" else "exited 17"
        assert expected in outcome["error"]
        assert instances[0].terminated == (lifecycle == "timeout_after_response")


def test_unreconciled_worker_files_are_retained_before_reexecution(tmp_path, monkeypatch):
    module = driver_module()
    args = arguments(tmp_path)
    stale = args.output/".worker-fixture.json"
    rc.atomic_json(stale, {"ok": False, "error": "retained previous result"})

    class Worker:
        returncode = 0

        def __init__(self, command, **kwargs):
            request = json.loads(Path(command[3]).read_text())
            rc.atomic_json(request["destination"], {"ok": False, "error": "new independent result"})

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(module.subprocess, "Popen", Worker)
    outcome = module.convert_bounded(args, {"part_id": "fixture"}, False, scan=True)
    assert outcome["error"] == "new independent result"
    retained = list((args.output/"retained-workers").glob("*"))
    assert len(retained) == 1
    assert json.loads(retained[0].read_text())["error"] == "retained previous result"


def test_real_parallel_exec_workers_exit_and_checkpoint_all_geometry_rejections(tmp_path):
    root = Path(__file__).resolve().parents[1]
    catalog_root = tmp_path/"canonical"
    parts, primitives = catalog_root/"source/ldraw/parts", catalog_root/"source/ldraw/p"
    parts.mkdir(parents=True)
    primitives.mkdir(parents=True)
    (primitives/"stud.dat").write_text("0 fake primitive must reject\n")
    (primitives/"box5.dat").write_text("0 fake primitive must reject\n")
    content = "1 16 0 0 0 1 0 0 0 1 0 0 0 1 stud.dat\n0 BFC INVERTNEXT\n1 16 0 8 0 6 0 0 0 -4 0 0 0 6 box5.dat\n"
    entries = []
    for number in range(40):
        part_id = f"parallel_{number:02}"
        path = parts/f"{part_id}.dat"
        path.write_text(content)
        entries.append({"part_id": part_id, "status": "imported", "source": {
            "path": str(path.relative_to(catalog_root)), "sha256": rc.digest(path)}})
    rc.atomic_json(catalog_root/"catalog.json", {"parts": entries})
    rc.atomic_json(tmp_path/"solids/catalog.json", {"parts": []})
    output = tmp_path/"scan"
    run = subprocess.run([sys.executable, str(root/"scripts/migrate_rust_catalog.py"),
        "--catalog", str(catalog_root/"catalog.json"), "--solid-root", str(tmp_path/"solids"),
        "--output", str(output), "--structural-family", "--hollow-shell-family", "--stepped-shell-family",
        "--scan-structural-families", "--scan-workers", "4", "--timeout-s", "5"],
        env=dict(os.environ, PYTHONPATH=str(root/"src")), capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    report = json.loads((output/"structural-scan.json").read_text())
    assert report["phase"] == "complete"
    assert report["entry_status_counts"] == {"structure_rejected": 40}
    receipts = list((output/"structural-receipts").glob("*.json"))
    assert len(receipts) == 40
    for path in receipts:
        receipt = json.loads(path.read_text())
        assert receipt["worker"]["exitcode"] == 0
        assert receipt["worker"]["response_written"] is True
        assert "primitive identity" in receipt["result"]["reason"]
    assert not list(output.glob(".worker-*.json"))


@pytest.mark.parametrize("error", [ValueError("current limit exceeds maximum limit"), OSError(22, "EINVAL")])
def test_refused_memory_limit_is_skipped_on_darwin_not_a_rejection(error):
    driver = driver_module()

    def refuse(*_):
        raise error

    assert driver.apply_memory_limit(64, platform="darwin", setrlimit=refuse) is False
    with pytest.raises(type(error)):
        driver.apply_memory_limit(64, platform="linux", setrlimit=refuse)
    calls = []
    assert driver.apply_memory_limit(64, platform="linux", setrlimit=lambda *a: calls.append(a)) is True
    assert calls[0][1] == (64*1024*1024, 64*1024*1024)
