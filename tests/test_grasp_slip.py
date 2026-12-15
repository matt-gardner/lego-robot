import json
import math
from pathlib import Path

import pytest

from so101 import grasp_slip as g

FIXTURE = Path(__file__).parent / "fixtures" / "grasp_slip_hold_seed2000_d029.json"
I = [1., 0., 0., 0.]


def yaw(a):
    return [math.cos(a/2), 0., 0., math.sin(a/2)]


def test_limits_are_the_original_unchanged_gate():
    assert (g.SLIP_LIMIT_M, g.MIN_LIFT_M, g.MAX_ARM_DEPTH_M, g.ANCHOR_TIME_S) == (1e-4, .060, 5e-5, 1.9)


def test_rigid_hold_under_gripper_motion_is_zero_slip():
    times, link, body = [], [], []
    for k in range(20):
        a = .05 * k
        q = yaw(a)
        p = [.2 + .01*k, .0, .1 + .003*k]
        off = g._rotate(tuple(q), (0., 0., -.1))
        times.append(1.8 + .02*k)
        link.append(p + q)
        body.append([p[i] + off[i] for i in range(3)] + q)
    assert g.grasp_slip_m(times, link, body) == pytest.approx(0., abs=1e-15)


def test_known_displacement_in_link_frame_and_anchor_semantics():
    link = [[0., 0., 0.] + yaw(math.pi/2)] * 4
    # body moves 30um along world X before anchor (ignored), then 80um after anchor
    body = [[.001, 0, 0] + I, [.00103, 0, 0] + I, [.00103, 0, 0] + I, [.00111, 0, 0] + I]
    assert g.grasp_slip_m([1.0, 1.9, 2.0, 2.1], link, body) == pytest.approx(8e-5, abs=1e-15)


def test_never_anchored_is_none_and_fails_gate():
    assert g.grasp_slip_m([0., 1.], [[0]*3 + I]*2, [[0]*3 + I]*2) is None
    assert not g.grade(.1, None, 0.)["passed"]


def test_gate_is_strict_at_limits():
    assert g.grade(.060, 9.99e-5, 4.99e-5)["passed"]
    assert not g.grade(.060, 1e-4, 0.)["passed"]
    assert not g.grade(.0599, 0., 0.)["passed"]
    assert not g.grade(.07, 0., 5e-5)["passed"]


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        g.grasp_slip_m([0., 1.], [[0]*3 + I], [[0]*3 + I]*2)
    with pytest.raises(ValueError):
        g.grasp_slip_m([1., 0.], [[0]*3 + I]*2, [[0]*3 + I]*2)
    with pytest.raises(ValueError):
        g.grasp_slip_m([0.], [[0, 0, float("nan")] + I], [[0]*3 + I])


def test_fixed_recorded_hold_trajectory_regression():
    f = json.loads(FIXTURE.read_text())
    s = f["samples"]
    t = [x["time_s"] for x in s]
    rel = g._inv_mul(g._pose(s[-1]["link4"]), g._pose(s[-1]["target"]))[0]
    # agrees with the collector's recorded native relative position
    assert rel == pytest.approx(f["last_native_relative_position_m"], abs=1e-15)
    slip = g.grasp_slip_m(t, [x["link4"] for x in s], [x["target"] for x in s], anchor_time_s=t[0])
    assert slip == pytest.approx(1.6437514124265044e-05, rel=1e-9)
    assert slip < g.SLIP_LIMIT_M
