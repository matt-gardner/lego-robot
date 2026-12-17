"""Reusable pick planning for SO-101 pile picks (data collection + surveys).

choose_targets(P, texts, pile_plan) -> ranked list of dict(target, heading_idx, heading, part, width_mm, top_mm, ...)
  A target qualifies when:
  - nothing else is above it in its footprint (+3 mm);
  - it is flat-ish (|z.z| >= 0.7) and within the arm's reach radius;
  - its width across the jaws (extent along the closing axis) is <= MAX_GRASP_WIDTH;
  - for that heading, both jaw sides are clear: no other part's sample point in a band
    [half, half + JAW_BAND] along +-closing axis, |lateral| <= JAW_HALF_WIDTH, above (top - JAW_DEPTH).
choose_goal(P, texts, target_xy) -> (goal_xy, clearance_mm): nearest table point whose WRIST_CLEAR radius holds no
  part sample point (the wrist/forearm footprint descends there), inside reach.
Headings match pp_record.py's order: [yaw+90, yaw-90, yaw, yaw+180] (deg) with yaw the target's x-axis yaw.
"""
import math
import numpy as np
from pile_pick import shape_points, world_points, exposure, quat_rot

MAX_GRASP_WIDTH = 0.018
JAW_BAND = 0.012
JAW_HALF_WIDTH = 0.012
JAW_DEPTH = 0.012
WRIST_CLEAR = 0.055
REACH = (0.14, 0.29)


def _yaw(P_i):
    R = quat_rot(P_i[3:]); return math.atan2(R[1, 0], R[0, 0])


def choose_targets(P, texts, plan, max_n=6):
    locs = [shape_points(t) for t in texts]
    wp = world_points(P, locs)
    out = []
    for i in range(len(P)):
        me = wp[i]; lo, hi = me.min(0), me.max(0); c = (lo + hi) / 2
        r = float(np.hypot(c[0], c[1]))
        if not (REACH[0] <= r <= REACH[1]) or abs(quat_rot(P[i][3:])[2, 2]) < 0.7:
            continue
        if exposure(i, wp, margin=0.003, depth=0.0)[0]:
            continue
        top = float(hi[2]); yaw = _yaw(P[i])
        others = np.vstack([wp[j] for j in range(len(P)) if j != i])
        hi_o = others[others[:, 2] > top - JAW_DEPTH]
        for k, h in enumerate([yaw + math.pi / 2, yaw - math.pi / 2, yaw, yaw + math.pi]):
            gx = np.array([math.cos(h), math.sin(h)]); gy = np.array([-gx[1], gx[0]])
            rel = me[:, :2] - c[:2]
            half = float(np.abs(rel @ gx).max()); width = 2 * half
            if width > MAX_GRASP_WIDTH:
                continue
            ro = hi_o[:, :2] - c[:2]
            a, b = ro @ gx, ro @ gy
            blocked = ((np.abs(a) >= half - 1e-4) & (np.abs(a) <= half + JAW_BAND) & (np.abs(b) <= JAW_HALF_WIDTH)).any()
            if blocked:
                continue
            out.append(dict(target=i, part=plan[i]["part_id"], heading_idx=k, heading_deg=math.degrees(h),
                            width_mm=width * 1e3, top_mm=top * 1e3, xy=c[:2].tolist()))
            break
    out.sort(key=lambda d: -d["top_mm"])
    return out[:max_n]


def choose_goal(P, texts, target_xy):
    wp = np.vstack(world_points(P, [shape_points(t) for t in texts]))
    best = None
    for rr in np.arange(0.15, 0.27, 0.01):
        for a in np.radians(np.arange(-75, 76, 5)):
            g = np.array([rr * math.cos(a), rr * math.sin(a)])
            clr = float(np.linalg.norm(wp[:, :2] - g, axis=1).min())
            if clr >= WRIST_CLEAR:
                d = float(np.linalg.norm(g - np.asarray(target_xy)))
                if best is None or d < best[2]:
                    best = (g, clr, d)
    return (best[0].tolist(), best[1] * 1e3) if best else (None, None)
