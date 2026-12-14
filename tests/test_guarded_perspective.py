"""CPU-only controls for the opt-in isolated camera (no GPU test side effects)."""
import importlib.util
import os
from pathlib import Path
import sys
import types

import mujoco
import pytest

from so101.pathtrace_recordings import FrameRenderer

ROOT = Path(__file__).resolve().parents[1]


def fake_backends(monkeypatch):
    monkeypatch.setitem(sys.modules, "mitsuba", types.SimpleNamespace(set_variant=lambda _: None))
    monkeypatch.setitem(sys.modules, "drjit", types.SimpleNamespace(set_thread_count=lambda _: None))


@pytest.mark.parametrize("plugin", ["perspective", "so101_perspective_reference", "so101_perspective_guarded"])
def test_explicit_sensor_choice_preserves_default_and_never_resolves_plugins(monkeypatch, plugin):
    fake_backends(monkeypatch)
    model = mujoco.MjModel.from_xml_string("<mujoco/>")
    renderer = FrameRenderer(model, {"threads": 1}, sensor_plugin=plugin)
    assert renderer.sensor_plugin == plugin and renderer.scene is None
    assert FrameRenderer(model, {"threads": 1}).sensor_plugin == "perspective"


def test_unknown_sensor_fails_closed(monkeypatch):
    fake_backends(monkeypatch)
    with pytest.raises(ValueError, match="Unsupported pathtrace sensor"):
        FrameRenderer(None, {"threads": 1}, sensor_plugin="silently_replace_stock")


@pytest.mark.skipif(not os.environ.get("SO101_TEST_GUARDED_PLUGIN_ROOT"), reason="requires explicit owned plugin build, CPU only")
def test_scalar_camera_exact_controls():
    spec = importlib.util.spec_from_file_location("check_guarded", ROOT / "scripts/check_guarded_perspective.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.check(Path(os.environ["SO101_TEST_GUARDED_PLUGIN_ROOT"]))
    assert result["variant"] == "scalar_rgb"
    assert len(result["cases"]) == 26
    assert sum(case["pixels"] * case["exact_fields"] for case in result["cases"]) == 18850
    assert result["scaled_camera_rejected"] == 3
