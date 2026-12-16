import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts/pile_failure_diagnostics.py"
    spec = importlib.util.spec_from_file_location("pile_failure_diagnostics", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def recording(n_bodies=3, seconds=4.0, rate=30):
    t = np.round(np.arange(0, seconds + 1e-9, 1 / rate), 6)
    poses = np.zeros((len(t), n_bodies, 7))
    poses[:, :, 3] = 1.0
    poses[:, :, 0] = np.arange(n_bodies) * 0.05
    return t, poses


def test_window_uses_gate_ticks_not_frame_count():
    mod = module()
    pile = {"settlement": {"start_tick": 15500, "end_tick": 16000, "dt": 0.002}}
    assert mod.window_bounds(pile, np.array([0, 31.958, 31.992, 32.0])) == (31.0, 32.0)


def test_metrics_separate_static_jitter_and_slide():
    mod = module()
    t, p = recording()
    w = t >= 3.0
    p[w, 1, 1] += 0.002 * (np.arange(w.sum()) % 2)                   # 2 mm jitter: long path, small envelope
    p[w, 2, 1] += 0.010 * (t[w] - 3.0)                                # 10 mm steady slide
    m = mod.motion_metrics(t, p, 3.0, 4.0, 1e-4)
    assert m["path_m"][0] == 0 and m["envelope_m"][0] == 0
    assert m["path_m"][1] > 5 * m["envelope_m"][1]                    # jitter signature
    assert m["envelope_m"][2] == pytest.approx(0.010, rel=0.02)
    assert m["path_m"][2] == pytest.approx(m["envelope_m"][2], rel=0.02)  # slide: path ~= envelope
    assert m["peak_speed_mps"][2] == pytest.approx(0.010, rel=0.05)
    assert mod.rank_movers(m, gate_worst=2, top=2) == [2, 1]          # gate's worst first
    assert mod.rank_movers(m, top=1) == [1]


def test_onset_is_end_of_last_rest_and_nan_when_at_rest():
    mod = module()
    t, p = recording(1)
    p[:, 0, 0] += np.where(t > 2.5, 0.01 * (t - 2.5), 0)              # starts sliding at 2.5 s
    assert mod.onset_time(t, p[:, 0, :3], 1e-4) == pytest.approx(2.5, abs=1 / 30 + 1e-9)
    t2, still = recording(1)
    assert math.isnan(mod.onset_time(t2, still[:, 0, :3], 1e-4))
    parked = still[:, 0, :3].copy(); parked[:30, 2] = -10              # unspawned frames are ignored
    assert math.isnan(mod.onset_time(t2, parked, 1e-4))


def test_off_table_fall_is_detected_after_spawn_only():
    mod = module()
    t, p = recording(1, seconds=4.0)
    p[:15, 0, 2] = -10                                                # parked before spawn: ignored
    fall = t > 2.0
    p[fall, 0, 2] = -0.5 * 9.81 * (t[fall] - 2.0) ** 2               # rolls off at 2 s and falls
    left = mod.off_table_time(t, p[:, 0, :3])
    assert 2.0 < left < 2.2
    t2, still = recording(1)
    assert mod.off_table_time(t2, still[:, 0, :3]) is None


def test_angular_speed_from_quaternions():
    mod = module()
    t, p = recording(1, seconds=1.0)
    ang = 0.5 * t                                                     # 0.5 rad/s about z
    p[:, 0, 3], p[:, 0, 6] = np.cos(ang / 2), np.sin(ang / 2)
    m = mod.motion_metrics(t, p, 0, 1.0, 1e-4)
    assert m["peak_ang_speed_rps"][0] == pytest.approx(0.5, rel=0.02)


def test_heat_colours_grey_below_gate_floor_and_monotone_above():
    mod = module()
    rgba, top = mod.heat_rgba([0, 5e-5, 1e-4, 1e-3, 1e-2], 1e-4)
    assert rgba[0] == rgba[1] == ".62 .62 .62 1" and top == 1e-2
    reds = [float(c.split()[0]) for c in rgba[2:]]
    blues = [float(c.split()[2]) for c in rgba[2:]]
    assert reds == sorted(reds) and blues == sorted(blues, reverse=True)


def test_occluders_are_parts_on_the_sight_line_only():
    mod = module()
    target = np.array([0., 0., 0.])
    _, eye, _ = mod.closeup_camera(target, 0.01)
    mid = (target + eye) / 2
    positions = np.array([target, mid, mid + [0.2, 0, 0], eye + mod.DIRECTION * 0.1])
    radii = np.full(4, 0.01)
    assert mod.occluders(positions, target, eye, radii, 0) == [1]     # not target, aside, or behind eye


def test_projection_centre_maps_to_image_centre():
    mod = module()
    centre = np.array([0.1, 0.2, 0.0])
    _, eye, fovy = mod.closeup_camera(centre, 0.01)
    x, y = mod.project(centre, eye, centre, fovy)
    assert (x, y) == pytest.approx((160, 120))
    assert mod.project(eye + mod.DIRECTION, eye, centre, fovy) is None   # behind camera
