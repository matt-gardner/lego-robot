"""Reusable pick planning for SO-101 pile picks (data collection + surveys).

plan_targets(w, robot, P, texts, plan) -> (ranked candidates, rule_counts)
  Rules, applied in order (rule_counts records the first rule that removes each part):
    reach    : target centre radius in REACH (arm base frame = world origin)
    flat     : |z.z| >= 0.7
    covered  : another part's sample point above the target's top within its footprint + 3 mm
    width    : no heading with width across the jaws <= MAX_GRASP_WIDTH
    jaw_band : no heading whose two jaw-side bands are clear (other parts above top - JAW_DEPTH within
               [half, half + JAW_BAND] along the closing axis, |lateral| <= JAW_HALF_WIDTH)
    ik       : grasp pose or approach pose (>= 15 mm above) not reachable
    swept    : the full arm collision geometry (every link's boxes/meshes/spheres/capsules from the robot file,
               posed by native arm_fk) contains another part's collision sample point somewhere along
               approach (home -> above), descend (above -> grasp) or close (jaw open -> closed), sampled in joint
               space (the servo is minimum-jerk in joint space, so the path is the joint-linear segment)
  Headings match pp_record.py: [yaw+90, yaw-90, yaw, yaw+180]; the grasp geometry (contact point, approach height)
  is computed exactly as pp_record.py does (grasp_pose()).
choose_goal(P, texts, target_xy) -> (goal_xy, clearance_mm) with WRIST_CLEAR around the goal free of parts.
"""
import json, math
import numpy as np
from pile_pick import shape_points, world_points, exposure, quat_rot

MAX_GRASP_WIDTH = 0.018
JAW_BAND = 0.012
JAW_HALF_WIDTH = 0.012
JAW_DEPTH = 0.012
WRIST_CLEAR = 0.055
REACH = (0.14, 0.29)
SWEPT_MARGIN = 0.001
CLOSE = -0.17453
RULES = ("reach", "flat", "covered", "width", "jaw_band", "ik", "swept")


def headings(P_i):
    R = quat_rot(P_i[3:]); yaw = math.atan2(R[1, 0], R[0, 0])
    return [yaw + math.pi / 2, yaw - math.pi / 2, yaw, yaw + math.pi]


def grasp_pose(w, robot, me, heading, q0):
    """pp_record.py's grasp geometry: returns (at, above, dz_above) joint vectors (5 joints) or None."""
    top = float(me[:, 2].max()); p = (me.min(0) + me.max(0)) / 2
    gx = np.array([math.cos(heading), math.sin(heading)])
    half = float(np.abs((me[:, :2] - p[:2]) @ gx).max())
    contact = np.r_[p[:2] - gx * (half + 0.001 - 0.00735), top + .0024]

    def ik(pos, seed):
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), heading, seed=list(map(float, seed)))
        return np.asarray(q[:5]) if ok else None
    at = ik(contact, q0)
    if at is None:
        return None
    for dz in np.arange(0.05, 0.009, -0.0025):
        above = ik(contact + [0, 0, dz], np.r_[at, q0[5]])
        if above is not None:
            return (at, above, float(dz)) if dz >= 0.015 else None
    return None


class ArmVolumes:
    """Robot-file collision geometry per link, for point-containment tests in each geom's frame."""

    def __init__(self, robot_doc):
        from scipy.spatial import Delaunay
        self.geoms = []
        for li, link in enumerate(robot_doc["description"]["links"]):
            for g in link:
                pos = np.asarray(g["pose"]["xyz"], float); R = quat_rot(np.asarray(g["pose"]["quat"], float))
                k = g["kind"]
                if k == "box":
                    data = np.asarray(g["size"], float)
                elif k == "mesh":
                    data = Delaunay(np.asarray(g["vertices"], float).reshape(-1, 3))
                elif k in ("sphere", "capsule"):
                    data = (float(g["size"][0]), float(g["size"][1]) if k == "capsule" else 0.0)
                else:
                    continue
                self.geoms.append((li, k, pos, R, data))

    def hits(self, links, pts):
        """links: 6 link frames (x,y,z,w,x,y,z) from arm_fk; pts (N,3) world -> boolean mask of contained points."""
        hit = np.zeros(len(pts), bool); who = np.full(len(pts), -1)
        for li, k, pos, R, data in self.geoms:
            Lp, LR = np.asarray(links[li][:3]), quat_rot(np.asarray(links[li][3:]))
            c, Rw = Lp + LR @ pos, LR @ R
            loc = (pts - c) @ Rw
            if k == "box":
                m = (np.abs(loc) <= data + SWEPT_MARGIN).all(1)
            elif k == "mesh":
                m = data.find_simplex(loc) >= 0
            else:
                r, hl = data
                z = np.clip(loc[:, 2], -hl, hl)
                m = np.linalg.norm(loc - np.c_[np.zeros(len(loc)), np.zeros(len(loc)), z], axis=1) <= r + SWEPT_MARGIN
            who[m & ~hit] = li; hit |= m
        return hit, who


def swept_clear(w, vols, q_path, pts):
    for q in q_path:
        links = w.arm_fk(list(map(float, q)))
        hit, who = vols.hits(links, pts)
        if hit.any():
            return False, int(np.bincount(who[hit]).argmax())
    return True, None


def _segment(a, b, n):
    return [a + (b - a) * s for s in np.linspace(0, 1, n)]


def plan_targets(w, robot, robot_doc, P, texts, plan, opened, max_n=6, n_path=16):
    locs = [shape_points(t) for t in texts]
    wp = world_points(P, locs)
    vols = ArmVolumes(robot_doc)
    q0 = np.asarray(w.joints(), float)
    counts = {r: 0 for r in RULES}
    out = []
    for i in range(len(P)):
        me = wp[i]; lo, hi = me.min(0), me.max(0); c = (lo + hi) / 2
        if not (REACH[0] <= float(np.hypot(c[0], c[1])) <= REACH[1]):
            counts["reach"] += 1; continue
        if abs(quat_rot(P[i][3:])[2, 2]) < 0.7:
            counts["flat"] += 1; continue
        if exposure(i, wp, margin=0.003, depth=0.0)[0]:
            counts["covered"] += 1; continue
        top = float(hi[2])
        others = np.vstack([wp[j] for j in range(len(P)) if j != i])
        near = others[np.linalg.norm(others[:, :2] - c[:2], axis=1) < 0.15]
        hi_o = near[near[:, 2] > top - JAW_DEPTH]
        stage = "width"; found = None
        for k, h in enumerate(headings(P[i])):
            gx = np.array([math.cos(h), math.sin(h)]); gy = np.array([-gx[1], gx[0]])
            half = float(np.abs((me[:, :2] - c[:2]) @ gx).max())
            if 2 * half > MAX_GRASP_WIDTH:
                continue
            stage = max(stage, "jaw_band", key=RULES.index)
            ro = hi_o[:, :2] - c[:2]; a, b = ro @ gx, ro @ gy
            if ((np.abs(a) >= half - 1e-4) & (np.abs(a) <= half + JAW_BAND) & (np.abs(b) <= JAW_HALF_WIDTH)).any():
                continue
            stage = max(stage, "ik", key=RULES.index)
            g = grasp_pose(w, robot, me, h, np.r_[q0[:5], opened])
            if g is None:
                continue
            at, above, dz = g
            stage = max(stage, "swept", key=RULES.index)
            path = (_segment(np.r_[q0[:5], opened], np.r_[above, opened], n_path) + _segment(np.r_[above, opened], np.r_[at, opened], n_path)
                    + _segment(np.r_[at, opened], np.r_[at, CLOSE], n_path // 2))
            ok, link = swept_clear(w, vols, path, near)
            if not ok:
                continue
            found = dict(target=i, part=plan[i]["part_id"], heading_idx=k, heading_deg=math.degrees(h), width_mm=2 * half * 1e3,
                         top_mm=top * 1e3, xy=c[:2].tolist(), approach_dz_mm=dz * 1e3)
            break
        if found:
            out.append(found)
        else:
            counts[stage] += 1
    out.sort(key=lambda d: -d["top_mm"])
    return out[:max_n], dict(counts, graspable=len(out), parts=len(P))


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
