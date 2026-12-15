"""Original legophys grasp-slip metric, as a pure function (no engine import).

Definition reproduced exactly from rust/legophys/src/arm/coupled.rs (pick path):

    relative = frames[4].inv_mul(&poses[target])          # target in link-4 frame
    if t >= 1.9 { held = hold.get_or_insert(relative);     # first sample at/after anchor
                  slip = max(slip, |held.inv_mul(&relative).translation|) }

and its unchanged gate (rust/legophys/qualify_impulse_ledger.py):
    lift_m >= 0.060 and slip_m < 0.0001 and arm_depth_m < 0.00005

Poses are (x, y, z, qw, qx, qy, qz) in metres. The engine stores millimetres
and reports slip*0.001; this module works in metres throughout.
"""
from __future__ import annotations

import math
from typing import Sequence

SLIP_LIMIT_M = 1e-4        # strict: slip_m < 0.0001
MIN_LIFT_M = .060          # lift_m >= 0.060
MAX_ARM_DEPTH_M = 5e-5     # arm_depth_m < 0.00005
ANCHOR_TIME_S = 1.9        # coupled.rs anchors the hold at the first t >= 1.9 s


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
            w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2)


def _qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def _qnorm(q):
    n = math.sqrt(sum(v*v for v in q))
    if not math.isfinite(n) or n == 0:
        raise ValueError("invalid quaternion")
    return tuple(v/n for v in q)


def _rotate(q, v):
    w, x, y, z = _qmul(_qmul(q, (0., *v)), _qconj(q))
    return (x, y, z)


def _inv_mul(a, b):
    """a^-1 * b for rigid poses (p, q)."""
    pa, qa = a
    pb, qb = b
    qi = _qconj(qa)
    d = tuple(pb[i]-pa[i] for i in range(3))
    return (_rotate(qi, d), _qmul(qi, qb))


def _pose(row: Sequence[float]):
    if len(row) != 7 or not all(math.isfinite(v) for v in row):
        raise ValueError("pose must be 7 finite values xyz+wxyz")
    return (tuple(row[:3]), _qnorm(tuple(row[3:])))


def grasp_slip_m(times_s: Sequence[float], link4_poses: Sequence[Sequence[float]],
                 target_poses: Sequence[Sequence[float]], anchor_time_s: float = ANCHOR_TIME_S):
    """Max |held^-1 * relative| translation after the anchor; None if never anchored."""
    if not (len(times_s) == len(link4_poses) == len(target_poses)):
        raise ValueError("length mismatch")
    if any(b < a for a, b in zip(times_s, times_s[1:])):
        raise ValueError("times must be nondecreasing")
    held, slip = None, 0.
    for t, f, p in zip(times_s, link4_poses, target_poses):
        relative = _inv_mul(_pose(f), _pose(p))
        if t >= anchor_time_s:
            if held is None:
                held = relative
            d = _inv_mul(held, relative)[0]
            slip = max(slip, math.sqrt(sum(v*v for v in d)))
    return None if held is None else slip


def grade(lift_m: float, slip_m: float | None, arm_depth_m: float) -> dict:
    """Unchanged original gate. Missing slip (never anchored) fails."""
    ok = (slip_m is not None and lift_m >= MIN_LIFT_M and slip_m < SLIP_LIMIT_M
          and arm_depth_m < MAX_ARM_DEPTH_M)
    return {"lift_m": lift_m, "slip_m": slip_m, "arm_depth_m": arm_depth_m,
            "limits": {"min_lift_m": MIN_LIFT_M, "max_slip_m_strict": SLIP_LIMIT_M,
                       "max_arm_depth_m_strict": MAX_ARM_DEPTH_M},
            "slip_passed": slip_m is not None and slip_m < SLIP_LIMIT_M, "passed": bool(ok)}
