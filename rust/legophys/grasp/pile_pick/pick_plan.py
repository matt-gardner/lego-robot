"""Reusable pick planning for SO-101 pile picks (data collection + surveys).

plan_targets(w, robot, P, texts, plan) -> (ranked candidates, rule_counts)
  Rules, applied in order (rule_counts records the first rule that removes each part):
    reach    : target centre radius in REACH (arm base frame = world origin)
    flat     : some body axis within 10 deg of vertical (FLAT_VERTICAL = cos 10 deg); tilted parts go to plan_tilted
               (a vertical grasp on a tilted plate closes above its upper edge: s1370 2445 at 35 deg)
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
import json, math, os
import numpy as np
from pile_pick import shape_points, world_points, exposure, quat_rot

MAX_GRASP_WIDTH = 0.018
JAW_BAND = 0.012
JAW_HALF_WIDTH = 0.012
JAW_DEPTH = 0.012
WRIST_CLEAR = 0.055
REACH = (0.14, 0.29)
FLAT_VERTICAL = math.cos(math.radians(10))
SWEPT_MARGIN = float(os.environ.get("SWEPT_MARGIN_MM", "1")) * 1e-3
# jaw_band is a box proxy (12 mm deep x 12 mm out x +-12 mm) for the space the jaws need. The 'swept' rule tests the
# exact posed collision geometry of every arm link (jaw hulls included) along approach/descend/close, so it already
# decides whether the fingers fit. JAW_BAND_RULE=swept drops the proxy (dense piles: neighbours sit within 12 mm of
# nearly every top part's sides, so the proxy rejected grasps the real fingers clear).
JAW_BAND_ON = os.environ.get("JAW_BAND_RULE", "swept") != "swept"   # default swept (coordinator 2026-12-18): finger-mesh swept check decides
PAD_STOP_GAP = float(os.environ.get("PAD_STOP_GAP_MM", "1.5")) * 1e-3   # tilted grasps: pad bottom stays this far above the part's bottom
# Minimum pad depth below the top face for tilted grasps. Was 2.0 mm (the assignment's suggestion); measured on exact
# 2 ms dense picks: depth 2.0 mm -> 0/4 picked (3010pt1 x2, 3010p924, 4755), 3.7 mm -> 0/1, >= 4.8 mm -> 6/7 picked;
# a shallow pinch lets the hinged moving jaw tip the part over its top edge. Default 4.5 mm.
PATCH_MIN = float(os.environ.get("PATCH_MIN_MM", "4.5")) * 1e-3     # preferred minimum pad patch (ranking only)
PATCH_FLOOR = float(os.environ.get("PATCH_FLOOR_MM", "1.0")) * 1e-3  # shallowest pad patch tried (physics decides if it holds)
TILT_DEPTHS = [float(x) * 1e-3 for x in os.environ.get("TILT_DEPTHS_MM", "6,5,4,3,2.5").split(",")]
TILT_CLEARS = [float(x) * 1e-3 for x in os.environ.get("TILT_CLEARS_MM", "3.5,2.5").split(",")]
PLANE_TOL_DEG = float(os.environ.get("PLANE_TOL_DEG", "90"))  # Matt 2026-12-18: no orientation restriction (any approach vertical..horizontal); IK/swept/width/patch are the gates. Max angle between the part's up axis and the reachable approach
LOCAL_WIDTH = os.environ.get("LOCAL_WIDTH", "1") == "1"      # jaw opening = local section between the pads, not whole-part extent
# GRASP_SHIFTS_MM: extra grasp-centre offsets (mm) along the jaw faces tried by plan_tilted after the default (0) one,
# composed with the local-section centre; first that passes swept + patch wins. Default "0" = unchanged behaviour.
GRASP_SHIFTS = [float(x) * 1e-3 for x in os.environ.get("GRASP_SHIFTS_MM", "0").split(",")]
COVERED_GATE = os.environ.get("COVERED_GATE", "0") == "1"    # blanket 'covered' rejection off: swept/patch decide (Matt)
ALLOW_FLAT = [False]   # plan_tilted also on flat parts (local-section width; used when the vertical planner rejects them)
CLOSE = -0.17453
RULES = ("reach", "flat", "covered", "width", "jaw_band", "ik", "swept")


def headings(P_i):
    R = quat_rot(P_i[3:]); yaw = math.atan2(R[1, 0], R[0, 0])
    return [yaw + math.pi / 2, yaw - math.pi / 2, yaw, yaw + math.pi]


PAD_BELOW_SITE = 0.0084   # fixed-jaw pad (link 4 mesh, robot 2102a9b): z from site-8.4 mm to site+2.1 mm (gripper down)
PAD_ABOVE_SITE = 0.0021
PAD_TABLE_CLEAR = 0.0010  # pad bottom stays >= 1 mm above the table
TOP_MARGIN = 0.003        # grip centre >= 3 mm below the full-width band's top edge when the part is tall enough
# Fixed-jaw pad inner face clearance outside the part along the closing axis at the descent end. 1 mm (old) is below
# the measured-servo arm's +-2 mm static-friction xy error: the pad landed on the part's top edge (sparse survey).
JAW_CLEAR = float(os.environ.get("JAW_CLEAR_MM", "3.5")) * 1e-3
WHY = []   # plan_tilted per-candidate rejection reasons (debug)
JAW_TABLE = None   # jaw_geom.jaw_table rows; set by the caller when JAW_PARALLEL=1 (grasp_contact then uses it)
JAW_PARALLEL_DEG = float(os.environ.get("JAW_PARALLEL_DEG", "4"))


def grasp_contact(me, heading, table_z=-0.003):
    """Grasp-site position for a target with world sample points `me` (dense) and jaw heading; jaws close along gx.

    Rule (coordinator, after the sparse survey's top-edge escapes): find the FULL-WIDTH SIDE BAND = horizontal slabs
    where the target's true cross-section along gx is >= 80% of its full width (non-box parts: studs, arches and
    slopes are narrower at the top). Aim the pad's grip centre at min(middle of that band, centroid height of `me`),
    capped >= TOP_MARGIN below the band's top edge, then place the site so the pad (PAD_BELOW/ABOVE_SITE about the
    site) is centred there, but never lower than PAD_TABLE_CLEAR above the table. The old rule (site 2.4 mm above
    the HIGHEST full-width level) put the pads ~2.4 mm higher, at the top edge after a few mm of arm error.
    Tilted parts that never reach 80% use the widest slab if it is >= 50% of the full width, else (None, half)."""
    p = (me.min(0) + me.max(0)) / 2
    gx = np.array([math.cos(heading), math.sin(heading)])
    a = (me[:, :2] - p[:2]) @ gx
    half = float(np.abs(a).max()); full = float(a.max() - a.min())
    top = float(me[:, 2].max()); bot = float(me[:, 2].min())
    band = []; best = (0.0, top)
    for z in np.arange(top, bot - 1e-9, -0.0005):
        sl = np.abs(me[:, 2] - z) <= 0.0005
        if sl.sum() < 2:
            continue
        wz = float(a[sl].max() - a[sl].min())
        if wz > best[0]:
            best = (wz, float(z))
        if wz >= 0.8 * full:
            band.append(float(z))
    if not band:
        if best[0] < 0.5 * full:
            return None, half
        band = [best[1]]
    b_hi, b_lo = max(band), min(band)
    zc = min((b_hi + b_lo) / 2, float(me[:, 2].mean()), b_hi - TOP_MARGIN)
    zc = max(zc, b_lo)
    site = zc + (PAD_BELOW_SITE - PAD_ABOVE_SITE) / 2
    pred = None
    if JAW_TABLE is not None:   # jaw-parallel rule: put the hinged moving jaw's predicted FIRST contact at the grip centre
        import jaw_geom
        r = jaw_geom.close_on(JAW_TABLE, full)
        if r is not None:
            site = zc - r[1]
            pred = dict(q_close=round(r[0], 4), moving_contact_site_z_mm=round(r[1] * 1e3, 2), face_tilt_deg=round(r[2], 2))
    site = max(site, table_z + PAD_TABLE_CLEAR + PAD_BELOW_SITE)
    if os.environ.get("GRASP_RULE") == "top":   # pre-fix rule: 2.4 mm above the highest full-width level
        site = b_hi + 0.0024
    site += float(os.environ.get("GRASP_DZ_MM", "0")) * 1e-3
    grasp_contact.last = dict(band_mm=(round(b_lo * 1e3, 2), round(b_hi * 1e3, 2)), grip_centre_mm=round(zc * 1e3, 2), width_mm=round(full * 1e3, 2),
                              jaw_parallel=pred,
                              site_mm=round(site * 1e3, 2), pad_mm=(round((site - PAD_BELOW_SITE) * 1e3, 2), round((site + PAD_ABOVE_SITE) * 1e3, 2)))
    return np.r_[p[:2] - gx * (half + JAW_CLEAR - 0.00735), site], half


def grasp_pose(w, robot, me, heading, q0):
    """pp_record.py's grasp geometry: returns (at, above, dz_above) joint vectors (5 joints) or None."""
    contact, half = grasp_contact(me, heading)
    if contact is None:
        return None

    def ik(pos, seed):
        q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), heading, seed=list(map(float, seed)))
        return np.asarray(q[:5]) if ok else None
    at = ik(contact, q0)
    if at is None:
        return None
    for dz in np.arange(0.05, 0.009, -0.0025):
        above = ik(contact + [0, 0, dz], np.r_[at, q0[5]])
        if above is not None:
            return (at, above, float(dz)) if dz >= 0.015 - 1e-9 else None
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
                    # inflate the hull by SWEPT_MARGIN (vertices pushed out from the centroid) so jaw/gripper meshes get
                    # the same clearance margin as boxes/capsules (before: exact hull, 0 margin -> approach clips, s01712)
                    V = np.asarray(g["vertices"], float).reshape(-1, 3); cV = V.mean(0); dV = V - cV
                    nV = np.linalg.norm(dV, axis=1, keepdims=True)
                    data = Delaunay(cV + dV * (1 + SWEPT_MARGIN / np.maximum(nV, 1e-6)))
                elif k in ("sphere", "capsule"):
                    data = (float(g["size"][0]), float(g["size"][1]) if k == "capsule" else 0.0)
                else:
                    continue
                if k == "box":
                    rad = float(np.linalg.norm(data))
                elif k == "mesh":
                    rad = float(np.linalg.norm(np.asarray(g["vertices"], float).reshape(-1, 3), axis=1).max()) + SWEPT_MARGIN
                else:
                    rad = data[0] + data[1]
                self.geoms.append((li, k, pos, R, data, rad + SWEPT_MARGIN + 1e-4))

    def hits(self, links, pts):
        """links: 6 link frames (x,y,z,w,x,y,z) from arm_fk; pts (N,3) world -> boolean mask of contained points."""
        hit = np.zeros(len(pts), bool); who = np.full(len(pts), -1)
        for li, k, pos, R, data, rad in self.geoms:
            Lp, LR = np.asarray(links[li][:3]), quat_rot(np.asarray(links[li][3:]))
            c, Rw = Lp + LR @ pos, LR @ R
            sel = np.nonzero(np.abs(pts - c).max(1) <= rad)[0]   # bounding-sphere prefilter (exact test below)
            if not len(sel):
                continue
            loc = (pts[sel] - c) @ Rw
            if k == "box":
                m = (np.abs(loc) <= data + SWEPT_MARGIN).all(1)
            elif k == "mesh":
                m = data.find_simplex(loc) >= 0
            else:
                r, hl = data
                z = np.clip(loc[:, 2], -hl, hl)
                m = np.linalg.norm(loc - np.c_[np.zeros(len(loc)), np.zeros(len(loc)), z], axis=1) <= r + SWEPT_MARGIN
            mm = np.zeros(len(pts), bool); mm[sel] = m
            who[mm & ~hit] = li; hit |= mm
        return hit, who


def swept_clear(w, vols, q_path, pts):
    for swept_clear.k, q in enumerate(q_path):
        links = w.arm_fk(list(map(float, q)))
        hit, who = vols.hits(links, pts)
        if hit.any():
            swept_clear.hit_idx = np.nonzero(hit)[0]
            return False, int(np.bincount(who[hit]).argmax())
    return True, None


def _segment(a, b, n):
    return [a + (b - a) * s for s in np.linspace(0, 1, n)]


def dense_points(text, spacing=0.002):
    """shape_points plus face samples: box faces on a grid, hull triangle centroids/edge midpoints, cylinder caps."""
    from scipy.spatial import ConvexHull
    man = json.loads(text); pts = [shape_points(text)]
    for s in man["shapes"]:
        pos, R = np.asarray(s["pose"]["xyz"], float), quat_rot(np.asarray(s["pose"]["quat"], float))
        if s["kind"] == "box":
            h = np.asarray(s["half_extents_m"], float)
            for ax in range(3):
                u, v = [a for a in range(3) if a != ax]
                gu = np.linspace(-h[u], h[u], max(2, int(2 * h[u] / spacing) + 1))
                gv = np.linspace(-h[v], h[v], max(2, int(2 * h[v] / spacing) + 1))
                U, Vv = np.meshgrid(gu, gv)
                for sgn in (-1, 1):
                    q = np.zeros((U.size, 3)); q[:, u] = U.ravel(); q[:, v] = Vv.ravel(); q[:, ax] = sgn * h[ax]
                    pts.append(pos + q @ R.T)
        elif s["kind"] == "convex_hull":
            v = np.asarray(s["vertices_m"], float).reshape(-1, 3)
            try:
                hl = ConvexHull(v)
            except Exception:
                continue
            tri = v[hl.simplices]
            pts.append(pos + tri.mean(1) @ R.T)
            for a, b in ((0, 1), (1, 2), (0, 2)):
                pts.append(pos + ((tri[:, a] + tri[:, b]) / 2) @ R.T)
        elif s["kind"] in ("cylinder", "annular_tube"):
            r = s["radius_m"] if s["kind"] == "cylinder" else s["outer_radius_m"]; hlen = s["half_length_m"]
            for rr in np.linspace(0, r, 3):
                for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                    for z in (-hlen, hlen):
                        pts.append((pos + R @ np.array([rr * math.cos(a), rr * math.sin(a), z]))[None])
    return np.vstack(pts)


def _local_points(texts, fn, geometry_cache):
    if geometry_cache is None:return [fn(t) for t in texts]
    cache=geometry_cache.setdefault(fn,{})
    for t in texts:
        if t not in cache:cache[t]=fn(t)  # only cache a completed local shape, never a path verdict
    return [cache[t] for t in texts]


def plan_targets(w, robot, robot_doc, P, texts, plan, opened, max_n=6, n_path=16, only=None, geometry_cache=None):
    locs = _local_points(texts,shape_points,geometry_cache)
    wp = world_points(P, locs)
    wd = world_points(P, _local_points(texts,dense_points,geometry_cache))
    vols = ArmVolumes(robot_doc)
    q0 = np.asarray(w.joints(), float)
    counts = {r: 0 for r in RULES}
    out = []
    for i in range(len(P)):
        if only is not None and i not in only:
            continue
        me = wp[i]; lo, hi = me.min(0), me.max(0); c = (lo + hi) / 2
        if not (REACH[0] <= float(np.hypot(c[0], c[1])) <= REACH[1]):
            counts["reach"] += 1; WHY.append((i, -1, 0, "flat_reach")); continue
        if float(np.abs(quat_rot(P[i][3:])[2, :]).max()) < FLAT_VERTICAL:
            counts["flat"] += 1; continue
        if COVERED_GATE and exposure(i, wp, margin=0.003, depth=0.0)[0]:
            counts["covered"] += 1; continue
        top = float(hi[2])
        others = np.vstack([wd[j] for j in range(len(P)) if j != i])
        near = others[np.linalg.norm(others[:, :2] - c[:2], axis=1) < 0.15]
        hi_o = near[near[:, 2] > top - JAW_DEPTH]
        stage = "width"; found = None
        for k, h in enumerate(headings(P[i])):
            gx = np.array([math.cos(h), math.sin(h)]); gy = np.array([-gx[1], gx[0]])
            half = float(np.abs((me[:, :2] - c[:2]) @ gx).max())
            if 2 * half > MAX_GRASP_WIDTH:
                continue        # (local-section widths for wide flat parts: plan_tilted with ALLOW_FLAT, see dense_tilt.plan_one)
            stage = max(stage, "jaw_band", key=RULES.index)
            ro = hi_o[:, :2] - c[:2]; a, b = ro @ gx, ro @ gy
            if JAW_BAND_ON and ((np.abs(a) >= half - 1e-4) & (np.abs(a) <= half + JAW_BAND) & (np.abs(b) <= JAW_HALF_WIDTH)).any():
                continue
            stage = max(stage, "ik", key=RULES.index)
            g = grasp_pose(w, robot, wd[i], h, np.r_[q0[:5], opened])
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
            WHY.append((i, -1, 0, "flat_" + stage))
    out.sort(key=lambda d: -d["top_mm"])
    return out[:max_n], dict(counts, graspable=len(out), parts=len(P))


def _rot_between(a, b):
    """Minimal rotation taking unit a to unit b."""
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def plan_tilted(w, robot, robot_doc, P, texts, plan, opened, max_tilt_deg=float(os.environ.get("MAX_TILT_DEG", "90")), n_path=16, only=None, geometry_cache=None):
    """Tilted-approach extension for parts the vertical planner rejects as 'flat' only: approach along the part's
    top-face normal u (the body axis closest to world up), jaws closing along one of the other two body axes,
    grasp-site rotation = (minimal rotation z -> u) x (vertical grasp rotation at that heading), IK with that
    desired rotation (5-DOF arm: unreachable tilts fail IK), same covered / width / jaw-band (in the plane normal
    to u) / swept checks. Returns (candidates with a TILT_JSON payload, rule counts over the 'flat' parts)."""
    locs = _local_points(texts,shape_points,geometry_cache); wp = world_points(P, locs)
    wd = world_points(P,_local_points(texts,dense_points,geometry_cache))
    vols = ArmVolumes(robot_doc); q0 = np.asarray(w.joints(), float)
    counts = {r: 0 for r in ("tilt", "covered", "width", "jaw_band", "ik", "swept")}; out = []
    for i in range(len(P)):
        if only is not None and i not in only:
            continue
        me = wp[i]; lo, hi = me.min(0), me.max(0); c0 = (lo + hi) / 2
        if not (REACH[0] <= float(np.hypot(c0[0], c0[1])) <= REACH[1]):
            continue
        R = quat_rot(P[i][3:])
        if float(np.abs(R[2, :]).max()) >= FLAT_VERTICAL and not ALLOW_FLAT[0]:
            continue                                   # vertical planner's domain
        k_up = int(np.argmax(np.abs(R[2, :]))); u = R[:, k_up] * np.sign(R[2, k_up])
        if math.degrees(math.acos(min(1.0, u[2]))) > max_tilt_deg:
            counts["tilt"] += 1; continue
        if COVERED_GATE and exposure(i, wp, margin=0.003, depth=0.0)[0]:
            counts["covered"] += 1; continue
        D = wd[i]; s = D @ u; t_top = float(s.max())
        face = D[s >= t_top - 0.001]; ctr0 = face.mean(0)
        others = np.vstack([wd[j] for j in range(len(P)) if j != i])
        owner = np.concatenate([np.full(len(wd[j]), j) for j in range(len(P)) if j != i])
        _nm = np.linalg.norm(others[:, :2] - c0[:2], axis=1) < 0.15
        near = others[_nm]; near_owner = owner[_nm]
        hi_o = near[(near - ctr0) @ u > -JAW_DEPTH]
        stage = "width"; found = None
        _axes = [(k_ax, sgn, sgn * R[:, k_ax]) for k_ax in [a for a in range(3) if a != k_up] for sgn in (1, -1)]
        if LOCAL_WIDTH:
            # thin-section grasps (walls/panels): also jaw axes along sampled directions in the plane normal to u, the
            # locally thinnest first, so the pads land on the two opposite faces of the section (face normal)
            e1 = R[:, [a for a in range(3) if a != k_up][0]]; e2 = np.cross(u, e1)
            sd_ = t_top - s; top_ = sd_ <= 0.006
            extra = []
            for ang in np.radians(np.arange(0, 180, 10)):
                g_ = math.cos(ang) * e1 + math.sin(ang) * e2
                if min(abs(float(g_ @ R[:, kk])) for kk in range(3) if kk != k_up) > 0.999:
                    continue
                aa_ = (D - ctr0) @ g_; bb_ = (D - ctr0) @ np.cross(u, g_)
                best_ = None
                for b0 in np.arange(bb_[top_].min(), bb_[top_].max() + 1e-9, 0.002):
                    m_ = top_ & (np.abs(bb_ - b0) <= JAW_HALF_WIDTH)
                    if m_.sum() >= 4:
                        wv = float(np.ptp(aa_[m_]))
                        best_ = wv if best_ is None else min(best_, wv)
                if best_ is not None and best_ <= MAX_GRASP_WIDTH:
                    extra.append((best_, g_))
            extra.sort(key=lambda t: t[0])
            _ex = [(-1, sg, sg * g_) for _, g_ in extra[:4] for sg in (1, -1)]
            _whole_ok = any(2 * float(np.abs((D - ctr0) @ g3).max()) <= MAX_GRASP_WIDTH for _, _, g3 in _axes)
            _axes = (_axes + _ex) if _whole_ok else (_ex + _axes)
        for k_ax, sgn, gx_ax in _axes:
            for gshift in GRASP_SHIFTS:
                ctr = ctr0.copy()
                gx = gx_ax; gy = np.cross(u, gx)
                a = (D - ctr) @ gx; half = float(np.abs(a).max())
                if 2 * half > MAX_GRASP_WIDTH and LOCAL_WIDTH:
                    # local-thickness rule (coordinator/Matt): the jaw opening is the part's section between the pads
                    # (|b - b0| <= JAW_HALF_WIDTH across the jaw, pad depth 6 mm below the top face), not the
                    # whole-part extent; slide the section along gy from the face centre outward and re-centre on it
                    b = (D - ctr) @ gy; sd = t_top - s
                    sec = None
                    for b0 in sorted(np.arange(b.min() + JAW_HALF_WIDTH, b.max() - JAW_HALF_WIDTH + 1e-9, 0.002), key=abs) or [0.0]:
                        m = (np.abs(b - b0) <= JAW_HALF_WIDTH) & (sd <= 0.006)
                        if m.sum() < 4:
                            continue
                        if float(np.ptp(a[m])) <= MAX_GRASP_WIDTH:
                            sec = (b0, float(a[m].min()), float(a[m].max())); break
                    if sec is not None:
                        b0, amin, amax = sec
                        ctr = ctr + gy * b0 + gx * (amin + amax) / 2
                        a = (D - ctr) @ gx
                        m = (np.abs((D - ctr) @ gy) <= JAW_HALF_WIDTH) & (sd <= 0.006)
                        half = float(np.abs(a[m]).max())
                        # both pads must land on the target: section points near each pad plane
                        if (a[m] <= -half + 0.0015).sum() < 3 or (a[m] >= half - 0.0015).sum() < 3:
                            WHY.append((i, k_ax, sgn, "pad_contact")); continue
                if gshift:
                    # GRASP_SHIFTS_MM (covered parts): move the grasp centre along gy (along the jaw faces) onto another
                    # section, e.g. the part's end exposed outside a cover; jaw opening = that local section
                    ctr = ctr + gy * gshift
                    a = (D - ctr) @ gx
                    m = (np.abs((D - ctr) @ gy) <= JAW_HALF_WIDTH) & ((t_top - s) <= 0.006)
                    if m.sum() < 4:
                        continue
                    half = float(np.abs(a[m]).max()) if LOCAL_WIDTH else half
                if 2 * half > MAX_GRASP_WIDTH:
                    continue
                stage = max(stage, "jaw_band", key=list(counts).index)
                ro = hi_o - ctr; aa, bb = ro @ gx, ro @ gy
                if JAW_BAND_ON and ((np.abs(aa) >= half - 1e-4) & (np.abs(aa) <= half + JAW_BAND) & (np.abs(bb) <= JAW_HALF_WIDTH)).any():
                    continue
                stage = max(stage, "ik", key=list(counts).index)
                h = math.atan2(gx[1], gx[0])
                # Pad depth along -u from the top face: 6 mm (pads span top-6 .. top+4.5 mm, the old rule), but never more
                # than the part's own thickness along u minus PAD_STOP_GAP, so on thin parts the fingertips stop above the
                # part below instead of sweeping into it (real grippers pinch the upper portion). Patch >= PATCH_MIN.
                thick = float(s.max() - s.min())
                if thick - PAD_STOP_GAP < PATCH_FLOOR:
                    # no patch at all above the pad-stop gap: shallow pinch of what there is (physics decides)
                    pass
                if thick < 0.0008:
                    WHY.append((i, k_ax, sgn, "patch", round(thick * 1e3, 2))); continue
                c_ref = ctr - gx * (half + JAW_CLEAR - 0.00735)
                for dz_v in (0.05, 0.03, 0.08, 0.015, 0.0):   # vertical reference pose only fixes Rv(heading); any reachable height
                    qv, ep, er, ok = robot.ik(w, "grasp", list(map(float, c_ref + [0, 0, dz_v])), h, seed=list(map(float, np.r_[q0[:5], opened])))
                    if ok:
                        break
                if not ok:
                    # the vertical pose only defines Rv(heading) (position-independent: world-fixed heading, approach
                    # down) and the arm plane (radial through the base). Take Rv from a vertical IK at a comfortable
                    # point on the same azimuth instead of rejecting (coordinator: ik_vertical_ref is a planner artefact).
                    az_ = math.atan2(c_ref[1], c_ref[0])
                    for rr_ in (0.20, 0.17, 0.23):
                        qv, ep, er, ok = robot.ik(w, "grasp", [rr_ * math.cos(az_), rr_ * math.sin(az_), 0.06], h,
                                                  seed=list(map(float, np.r_[q0[:5], opened])))
                        if ok:
                            break
                if not ok:
                    WHY.append((i, k_ax, sgn, "ik_vertical_ref")); continue
                Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:]))
                # 5-DOF: the approach can only tilt in the arm plane at this position. Use the projection of u onto
                # that plane (deviation recorded, <= PLANE_TOL_DEG); exact alignment is not needed physically.
                qd = list(map(float, qv)); qd[3] += 1e-3
                tz = quat_rot(np.asarray(robot.site_pose(w, "grasp", qd)[3:]))[:, 2] - Rv[:, 2]
                tz = np.r_[tz[:2], 0.0]; tz /= np.linalg.norm(tz); nperp = np.cross([0., 0., 1.], tz)
                a_app = u - (u @ nperp) * nperp; a_app /= np.linalg.norm(a_app)
                dev = math.degrees(math.acos(min(1.0, float(a_app @ u))))
                if dev > PLANE_TOL_DEG:
                    WHY.append((i, k_ax, sgn, "arm_plane", round(dev, 1))); continue
                rot = (_rot_between(np.array([0., 0., 1.]), a_app) @ Rv).tolist()
                def ik(pos, seed):
                    q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), h, seed=list(map(float, seed)), desired_rot=rot)
                    return np.asarray(q[:5]) if ok else None
                # Pad-stop search: pad depth below the top face (6 mm = old rule, down to PATCH_MIN: fingertips stop
                # above lower parts) x fixed-jaw clearance; the exact swept test of the posed arm geometry decides.
                # Pad depth search: start with the pad centred on the part's mid-height along u (centroid of the
                # dense samples; a high grip lets the hinged moving jaw tip the part over its top edge, s1726), capped
                # at thick - PAD_STOP_GAP; then shallower in 1.5 mm steps down to PATCH_MIN (fingertips stop above
                # lower parts). TILT_DEPTHS_MM overrides with an explicit list.
                pad_len = PAD_BELOW_SITE + PAD_ABOVE_SITE
                mid = float(t_top - (D @ u).mean())
                cap = thick - PAD_STOP_GAP if thick - PAD_STOP_GAP >= PATCH_FLOOR else 0.6 * thick
                ideal = min(cap, mid + pad_len / 2)   # depth = pad bottom below the top face
                if os.environ.get("TILT_DEPTHS_MM"):
                    depths = [d_ for d_ in TILT_DEPTHS if d_ <= cap + 1e-9] or [cap]
                else:
                    # deepest first (ranking preference, PATCH_MIN no longer a gate: coordinator/Matt), down to PATCH_FLOOR
                    depths = [x for x in np.arange(ideal, min(PATCH_MIN, ideal) - 1e-9, -0.0015)] or [ideal]
                    depths += [x for x in np.arange(min(PATCH_MIN, ideal) - 0.0015, PATCH_FLOOR - 1e-9, -0.0015) if x < depths[-1] - 1e-9]
                for depth, clr in [(d_, c_) for d_ in depths for c_ in TILT_CLEARS]:
                    contact = ctr - gx * (half + clr - 0.00735) + u * (PAD_BELOW_SITE - depth)
                    at = ik(contact, np.r_[qv[:5], opened])
                    if at is None:
                        WHY.append((i, k_ax, sgn, "ik_at", depth * 1e3, clr * 1e3)); continue
                    above, dz = None, 0.0
                    for dz_ in np.arange(0.05, 0.0149, -0.0025):
                        above = ik(contact + a_app * dz_, np.r_[at, opened])
                        if above is not None:
                            dz = float(dz_); break
                    if above is None:
                        WHY.append((i, k_ax, sgn, "ik_above", depth * 1e3, clr * 1e3)); continue
                    stage = max(stage, "swept", key=list(counts).index)
                    path = (_segment(np.r_[q0[:5], opened], np.r_[above, opened], n_path) + _segment(np.r_[above, opened], np.r_[at, opened], n_path)
                            + _segment(np.r_[at, opened], np.r_[at, CLOSE], n_path // 2))
                    okp, _lk = swept_clear(w, vols, path, near)
                    if not okp:
                        _hp = near[swept_clear.hit_idx]
                        WHY.append((i, k_ax, sgn, "swept", depth * 1e3, clr * 1e3, _lk, swept_clear.k, sorted(set(near_owner[swept_clear.hit_idx].tolist())),
                                    round(float(((_hp - ctr) @ a_app).max()) * 1e3, 1))); continue
                    found = dict(target=i, part=plan[i]["part_id"], tilt_deg=math.degrees(math.acos(min(1.0, u[2]))), width_mm=2 * half * 1e3,
                                 top_mm=float(hi[2]) * 1e3, xy=c0[:2].tolist(), heading_idx=0, approach_dz_mm=dz * 1e3,
                                 pad_depth_mm=depth * 1e3, jaw_clear_mm=clr * 1e3, plane_dev_deg=dev, grasp_shift_mm=gshift * 1e3,
                                 tilt_json=json.dumps({"contact": contact.tolist(), "n": a_app.tolist(), "u": u.tolist(), "plane_dev_deg": dev,
                                                       "pad_depth_mm": depth * 1e3, "jaw_clear_mm": clr * 1e3, "rot": rot, "heading": h}))
                    break
                if found:
                    break
            if found:
                break
        if found:
            out.append(found)
        else:
            counts[stage] += 1
    out.sort(key=lambda d: -d["top_mm"])
    return out, dict(counts, graspable=len(out))


def goal_candidates(P, texts, ref_xy, clear=None):
    """All grid goals (radius 0.15-0.26 m, azimuth within +-GOAL_ANG_MAX deg, default 150; was 75, which left no
    goal near targets beside the base on sparse piles) with >= WRIST_CLEAR (or `clear`) free of parts, nearest to
    ref_xy first."""
    wp = np.vstack(world_points(P, [shape_points(t) for t in texts]))
    out = []
    amax = float(os.environ.get("GOAL_ANG_MAX", "150"))
    for rr in np.arange(0.15, 0.27, 0.01):
        for a in np.radians(np.arange(-amax, amax + 1, 5)):
            g = np.array([rr * math.cos(a), rr * math.sin(a)])
            clr = float(np.linalg.norm(wp[:, :2] - g, axis=1).min())
            if clr >= (WRIST_CLEAR if clear is None else clear):
                out.append((float(np.linalg.norm(g - np.asarray(ref_xy))), g, clr))
    out.sort(key=lambda x: x[0])
    return [(g, c) for _, g, c in out]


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
