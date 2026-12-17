"""VENDORED COPY of A's controller: helper/physics-a/push-interp @8753afc rust/legophys/grasp/smooth_servo.py (unmodified
below this note). Replace with the upstream module once push-interp merges.

Shared smooth scripted-arm controller for legophys trajectories (videos, scripted demos, probes).

Every servo goal is interpolated per tick; nothing steps. A motion PHASE moves the commanded joint vector from its
current value through a list of joint-space waypoints along the polyline, arc-length parametrised with the minimum-jerk
(quintic) time law s(u) = 10u^3 - 15u^4 + 6u^5, so commanded velocity and acceleration are zero at both phase ends.
Holds keep the command constant. Engine dynamics are untouched: this only shapes w.control() goals.

  servo = SmoothServo(w, on_tick=callback)        # command starts at the world's current joint goal / joints
  servo.move(goal, ticks)                         # one quintic phase to a goal
  servo.path([q1, q2, ...], ticks, stop=fn)       # one quintic phase through waypoints; stop(w) ends it early
  servo.hold(ticks)
  play_schedule(w, schedule)                      # any captured (goal, ticks) schedule, same total timing:
                                                  # consecutive moving segments with an unchanged gripper value merge
                                                  # into one phase (e.g. the 5 mm IK waypoint chain of a transport);
                                                  # zero-motion segments are holds.
jerk_stats(q, dt, every) reports peak joint jerk of a per-tick joint trajectory (third difference at dt*every).
"""
import numpy as np


def min_jerk(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


class SmoothServo:
    def __init__(self, w, q0=None, on_tick=None):
        self.w = w
        self.cmd = np.asarray(q0 if q0 is not None else w.joints(), float).copy()
        self.on_tick = on_tick
        self.cmd_log = []

    def _tick(self):
        self.w.control(list(map(float, self.cmd)))
        self.w.step(1)
        self.cmd_log.append(self.cmd.copy())
        if self.on_tick:
            self.on_tick()

    def hold(self, ticks):
        for _ in range(int(ticks)):
            self._tick()

    def move(self, goal, ticks, stop=None):
        return self.path([goal], ticks, stop)

    def path(self, waypoints, ticks, stop=None):
        """Quintic phase through waypoints over `ticks`. Returns the tick index where stop() fired, else None."""
        P = np.vstack([self.cmd] + [np.asarray(q, float) for q in waypoints])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        L = float(seg.sum())
        cum = np.r_[0.0, np.cumsum(seg)]
        ticks = int(ticks)
        for k in range(1, ticks + 1):
            if L > 0:
                d = min_jerk(k / ticks) * L
                j = int(min(np.searchsorted(cum, d, side="right") - 1, len(seg) - 1))
                while j < len(seg) - 1 and seg[j] == 0:
                    j += 1
                u = (d - cum[j]) / seg[j] if seg[j] > 0 else 1.0
                self.cmd = P[j] + (P[j + 1] - P[j]) * min(max(u, 0.0), 1.0)
            self._tick()
            if stop is not None and stop(self.w):
                return k
        if L > 0:
            self.cmd = P[-1].copy()
        return None


def phases(schedule, eps=1e-9):
    """Group a captured (goal, ticks) schedule into phases: ('start', goal, ticks, ids), ('hold', ticks, ids) or
    ('path', [goals], ticks, ids, phase_start_goal). Consecutive moving segments merge into one phase while the gripper
    goal is unchanged and the joint-space direction continues (cos > COS_MERGE); every other boundary is a stop."""
    out, prev = [], None
    for i, (g, n) in enumerate(schedule):
        g = np.asarray(g, float)
        if prev is None:
            out.append(("start", g, int(n), [i]))
        elif float(np.abs(g - prev).max()) <= eps:
            out.append(("hold", int(n), [i]))
        elif out[-1][0] == "path" and abs(g[-1] - prev[-1]) <= eps and abs(out[-1][1][0][-1] - g[-1]) <= eps \
                and _cos(prev - (out[-1][1][-2] if len(out[-1][1]) > 1 else out[-1][4]), g - prev) > COS_MERGE:
            last = out[-1]                            # waypoint chain continuing in the same direction: one phase
            out[-1] = ("path", last[1] + [g], last[2] + int(n), last[3] + [i], last[4])
        else:
            out.append(("path", [g], int(n), [i], prev))
        prev = g
    return out


COS_MERGE = 0.9     # merge consecutive moving segments only if the joint-space direction turns by < ~26 deg


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else -1.0


def play_schedule(w, schedule, on_tick=None):
    """Play a captured schedule smoothly with the same total duration. Returns the SmoothServo (cmd_log inside)."""
    ph = phases(schedule)
    first = ph[0]
    servo = SmoothServo(w, q0=first[1], on_tick=on_tick)
    servo.hold(first[2])
    for p in ph[1:]:
        if p[0] == "hold":
            servo.hold(p[1])
        else:
            servo.path(p[1], p[2])
    return servo


def jerk_stats(q, dt, every=1):
    """Peak |d^3 q/dt^3| per joint of a per-tick joint trajectory q [T, J], sampled every `every` ticks."""
    x = np.asarray(q, float)[::every]
    h = dt * every
    if len(x) < 4:
        return np.zeros(x.shape[1]), 0
    j = np.diff(x, n=3, axis=0) / h ** 3
    a = np.abs(j)
    return a.max(axis=0), int(a.max(axis=1).argmax()) * every
