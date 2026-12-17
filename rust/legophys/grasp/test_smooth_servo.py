"""Unit tests for SmoothServo speed/acceleration limits (no engine: a fake world records the commanded goals).
Run: python test_smooth_servo.py   (or pytest)."""
import numpy as np
from smooth_servo import SmoothServo, QUINTIC_PEAK_V


class FakeWorld:
    def __init__(self, dt, q0):
        self.dt = dt; self.q = list(q0); self.goals = []

    def joints(self):
        return list(self.q)

    def control(self, g):
        self.goals.append(np.asarray(g, float))

    def step(self, n):
        pass


def _speeds(cmds, dt, fk=None):
    X = np.asarray([fk(c) for c in cmds]) if fk else np.asarray(cmds)
    v = np.linalg.norm(np.diff(X, axis=0), axis=1) / dt
    a = np.abs(np.diff(v)) / dt
    return v, a


def _run(waypoints, dt, q0, **kw):
    w = FakeWorld(dt, q0)
    s = SmoothServo(w, q0=q0)
    s.path(waypoints, **kw)
    return w, s


def test_cruise_honours_peak_speed_and_accel_cartesian():
    # A 134 mm straight sweep in 5 mm waypoints at 20 mm/s, 0.1 m/s^2. The waypoints are "joints" of a linear fake
    # kinematics (fk = A q), so the commanded tool speed is exactly measurable.
    dt = 0.002
    A = np.array([[0.1, 0.02, 0.0], [0.0, 0.08, 0.01], [0.0, 0.0, 0.05]])
    fk = lambda q: A @ q[:3]
    x0, x1 = np.zeros(3), np.array([0.134, 0.0, 0.0])
    xs = [x0 + (x1 - x0) * k / 26 for k in range(27)]
    qs = [np.r_[np.linalg.solve(A, x), 0.0, 0.0, 0.3] for x in xs]
    w, s = _run(qs[1:], dt, qs[0], max_speed=0.020, max_accel=0.1, points=xs)
    v, a = _speeds([qs[0]] + w.goals, dt, fk)
    assert v.max() <= 0.020 * (1 + 1e-9), v.max()
    assert v.max() >= 0.020 * 0.99, ("cruise not reached", v.max())
    assert a.max() <= 0.1 * 1.02, a.max()                  # finite-difference of a smooth law: O(dt) excess at most
    assert np.allclose(w.goals[-1], qs[-1])
    assert s.last_profile["kind"] == "cruise"
    # mean speed close to the cruise: the old budget call spread the same chain over 4 s (33.5 mm/s mean, 63 peak)
    assert abs(0.134 / (len(w.goals) * dt) - 0.020) < 0.002


def test_short_move_is_a_time_scaled_quintic_within_limits():
    dt = 0.0005
    q0 = np.zeros(6); q1 = np.r_[0.02, -0.01, 0.0, 0.0, 0.0, 0.0]
    w, s = _run([q1], dt, q0, max_speed=0.5, max_accel=2.0)
    v, a = _speeds([q0] + w.goals, dt)
    L = np.linalg.norm(q1 - q0)
    assert s.last_profile["kind"] == "quintic"
    assert v.max() <= 0.5 * (1 + 1e-9) and a.max() <= 2.0 * 1.02, (v.max(), a.max())
    # accel-limited here: peak accel at the bound (to the tick rounding), peak speed 1.875 L / T
    assert abs(v.max() - QUINTIC_PEAK_V * L / (len(w.goals) * dt)) < 0.01 * v.max()


def test_speed_only_and_min_ticks():
    dt = 0.002
    q0 = np.zeros(6); q1 = np.r_[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]
    w, s = _run([q1], dt, q0, max_speed=0.1)
    v, _ = _speeds([q0] + w.goals, dt)
    assert v.max() <= 0.1 * (1 + 1e-9) and v.max() > 0.098
    w2, _ = _run([q1], dt, q0, max_speed=0.1, ticks=10 * len(w.goals))   # ticks = minimum duration only
    v2, _ = _speeds([q0] + w2.goals, dt)
    assert len(w2.goals) == 10 * len(w.goals) and v2.max() < 0.1 / 5


def test_legacy_budget_call_unchanged():
    dt = 0.002
    q0 = np.zeros(6); q1 = np.r_[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]
    w, _ = _run([q1], dt, q0, ticks=100)
    assert len(w.goals) == 100
    v, _ = _speeds([q0] + w.goals, dt)
    assert abs(v.max() - QUINTIC_PEAK_V * 0.3 / 0.2) < 0.02


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
