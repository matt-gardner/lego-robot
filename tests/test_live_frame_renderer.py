"""PrefilledFrameRenderer: pinned production renderer untouched; prefill logic on a fake base."""
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "2c47e02b51a6c3b8e5d791486f540ccc60224c88"


def test_pathtrace_recordings_byte_identical_to_base():
    base = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{BASE}:src/so101/pathtrace_recordings.py"])
    assert (ROOT/"src/so101/pathtrace_recordings.py").read_bytes() == base


def test_provider_pins_match_sources():
    from so101 import behavior_live_provider as blp
    d = ROOT/"src/so101"
    assert hashlib.sha256((d/"pathtrace_recordings.py").read_bytes()).hexdigest() == blp._SOURCE_HASHES["pathtrace_recordings.py"]
    assert hashlib.sha256((d/"live_frame_renderer.py").read_bytes()).hexdigest() == blp._LIVE_RENDERER_SHA256


def _fake_model():
    names = ["table", "part"]
    return SimpleNamespace(geom_matid=np.array([-1, -1]), mat_rgba=np.zeros((0, 4)),
                           geom_rgba=np.array([[.82, .82, .79, 1], [.1, .3, .9, 1]]),
                           geom=lambda g: SimpleNamespace(name=names[g]))


def test_prefill_only_on_scene_build_and_matches_base_update_key(monkeypatch):
    from so101 import live_frame_renderer as live
    from so101.pathtrace_recordings import FrameRenderer
    calls = []
    def fake_render(self, data, frame):
        calls.append(frame)
        if self.scene is None: self.scene = object()   # first call builds a scene
        return np.zeros((240, 320, 3), np.uint8)
    monkeypatch.setattr(FrameRenderer, "render", fake_render)
    r = live.PrefilledFrameRenderer.__new__(live.PrefilledFrameRenderer)
    r.model, r.visible, r.reuse_meshes, r.scene, r.previous_materials = _fake_model(), [0, 1], True, None, {}
    r.profile = dict(table_linear_rgb=[.48, .46, .42], table_roughness=.25, plastic_roughness=.09, plastic_ior=1.49)
    r.render(None, 0)
    assert r.previous_materials[0] == ((.48, .46, .42), .25, 1.49)
    assert r.previous_materials[1] == (tuple(np.array([.1, .3, .9])), .09, 1.49)
    r.previous_materials[1] = "changed-by-base-update"
    r.render(None, 1)   # incremental frame: no rebuild, no prefill overwrite
    assert r.previous_materials[1] == "changed-by-base-update" and calls == [0, 1]
