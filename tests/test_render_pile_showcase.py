import importlib.util
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/render_pile_showcase.py"
    spec = importlib.util.spec_from_file_location("render_pile_showcase", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_film_proxy_resizes_only_the_sensor_film():
    mod = module()

    class FakeMi:
        loaded = None
        other = 7

        def load_dict(self, d, **kw):
            FakeMi.loaded = d
            return "ok"

    proxy = mod._FilmSizeMitsuba(FakeMi(), 1280, 720)
    scene = {"type": "scene", "sensor": {"fov": 40, "film": {"width": 320, "height": 240, "pixel_format": "rgb"}}}
    assert proxy.load_dict(scene, optimize=False) == "ok"
    assert FakeMi.loaded["sensor"]["film"] == {"width": 1280, "height": 720, "pixel_format": "rgb"}
    assert scene["sensor"]["film"]["width"] == 320                         # caller's dict untouched
    assert proxy.load_dict({"type": "diffuse"}) == "ok" and FakeMi.loaded == {"type": "diffuse"}
    assert proxy.other == 7


def test_orbit_keeps_radius_height_and_turns_once():
    mod = module()
    centre, eye = np.array([0.1, 0.2, 0.0]), np.array([0.1, -0.1, 0.35])
    eyes = mod.orbit_eyes(centre, eye, 8)
    assert eyes[0] == pytest.approx(eye)
    assert np.linalg.norm(eyes[:, :2] - centre[:2], axis=1) == pytest.approx(np.full(8, 0.3))
    assert eyes[:, 2] == pytest.approx(np.full(8, 0.35))
    assert eyes[4] == pytest.approx([0.1, 0.5, 0.35])                     # half a turn: opposite side


def test_look_at_quaternion_points_camera_minus_z_at_target():
    mod = module()
    import mujoco
    centre = np.array([0.0, 0.05, 0.0])
    for eye in mod.orbit_eyes(centre, np.array([0.0, -0.3, 0.4]), 12):      # all orbit angles, incl. 180 deg
        q = mod.look_at_quat(eye, centre)
        mat = np.zeros(9); mujoco.mju_quat2Mat(mat, q / np.linalg.norm(q))
        R = mat.reshape(3, 3)
        fwd = (centre - eye) / np.linalg.norm(centre - eye)
        assert -R[:, 2] == pytest.approx(fwd, abs=1e-9)                   # camera looks along -z
        assert R[2, 0] == pytest.approx(0, abs=1e-9)                       # x axis horizontal: no roll
        assert R[2, 1] > 0                                                 # image up has +z component
