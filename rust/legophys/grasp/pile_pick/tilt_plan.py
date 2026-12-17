"""Tilted-approach grasp planning for UPRIGHT parts (Matt: the gripper need not come straight down; tilting lets it take
parts off the top of a dense pile).

plan_approach(w, robot, robot_doc, P, texts, plan, opened, pitches) -> (records, counts)
  For every reachable upright part (some body axis within 10 deg of vertical; tilted parts stay with plan_tilted) and
  every heading (pick_plan.headings: jaw closing axis gx along the part's width directions) and every approach pitch
  theta in `pitches` (0 = vertical) and tilt side (+/-), the approach direction is
      a = cos(theta) z + sin(theta) s,   s = +/- gy,   gy = z x gx   (tilt ABOUT the closing axis gx)
  so the jaw pads stay on the same two vertical side faces (normal to gx) and only the approach comes in from the side.
  The grasp-site rotation is Rot(gx, -/+theta) @ R_vertical(heading); IK uses desired_rot (5-DOF SO-101: wrist yaw is
  coupled to base azimuth, so unreachable tilt/heading combinations fail IK - recorded as rule 'ik').
  Grasp site: the vertical rule's grip centre (pick_plan.grasp_contact: side-band height, JAW_CLEAR) is kept; the
  site is placed at grip_centre + a * (site - grip_centre)_vertical-length, so the pads straddle the same band.
  Rules, per candidate, applied along the TILTED approach (first failing rule recorded; best stage over candidates):
    width    : part width across gx <= MAX_GRASP_WIDTH
    covered  : another part's sample point beyond the part's extreme along a (s > s_top - 0 mm) inside the part's
               footprint in the plane normal to a, grown by 3 mm (vertical case == pick_plan's 'covered')
    jaw_band : other parts' points with s > s_top - JAW_DEPTH in the two jaw bands along gx
               ([half + JAW_CLEAR - 1 mm, half + JAW_CLEAR - 1 mm + JAW_BAND], |along a x gx| <= JAW_HALF_WIDTH)
    table    : lowest pad point (site - a * PAD_BELOW_SITE) >= table + PAD_TABLE_CLEAR
    ik       : grasp pose or approach pose (>= 15 mm back along a) not reachable with the desired rotation
    swept    : full arm collision geometry along home -> above -> grasp -> close (joint-linear, ArmVolumes)
  A record gives the vertical-only result (pitch 0 stage) and the best tilted result, so the census can say which
  vertical rule each newly enabled grasp would have failed.
"""
import json, math
import numpy as np
from scipy.spatial import Delaunay
import pick_plan as pp
from pile_pick import shape_points, world_points, quat_rot

STAGES = ("width", "align", "covered", "jaw_band", "table", "ik", "swept", "ok")
JAW_AXIS_TOL_DEG = float(__import__("os").environ.get("JAW_AXIS_TOL_DEG", "10"))


def _rot_axis(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _covered(D, others, a, margin=0.003):
    s = D @ a; s_top = float(s.max())
    e1 = np.cross(a, [1., 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    uv = np.c_[D @ e1, D @ e2]; c = uv.mean(0)
    grown = c + (uv - c) * (1 + margin / max(1e-4, float(np.linalg.norm(uv - c, axis=1).max())))
    try:
        hull = Delaunay(grown)
    except Exception:
        return True
    sel = others[others @ a > s_top]
    return bool(len(sel) and (hull.find_simplex(np.c_[sel @ e1, sel @ e2]) >= 0).any())


def plan_approach(w, robot, robot_doc, P, texts, plan, opened, pitches=(0, 15, 30, 45, 60), n_path=16, only=None):
    wp = world_points(P, [shape_points(t) for t in texts])
    wd = world_points(P, [pp.dense_points(t) for t in texts])
    vols = pp.ArmVolumes(robot_doc); q0 = np.asarray(w.joints(), float)
    z = np.array([0., 0., 1.])
    recs = []; counts = {"reach": 0, "flat": 0}
    for i in range(len(P)):
        if only is not None and i not in only:
            continue
        me = wp[i]; lo, hi = me.min(0), me.max(0); c = (lo + hi) / 2
        if not (pp.REACH[0] <= float(np.hypot(c[0], c[1])) <= pp.REACH[1]):
            counts["reach"] += 1; continue
        if float(np.abs(quat_rot(P[i][3:])[2, :]).max()) < pp.FLAT_VERTICAL:
            counts["flat"] += 1; continue
        D = wd[i]; rhat = np.r_[c[:2] / np.linalg.norm(c[:2]), 0.]
        others = np.vstack([wd[j] for j in range(len(P)) if j != i])
        near = others[np.linalg.norm(others[:, :2] - c[:2], axis=1) < 0.15]
        near_s = np.vstack([wp[j] for j in range(len(P)) if j != i])
        near_s = near_s[np.linalg.norm(near_s[:, :2] - c[:2], axis=1) < 0.15]
        best = {}   # pitch -> (stage index, record)
        for k, h in enumerate(pp.headings(P[i])):
            gx = np.array([math.cos(h), math.sin(h), 0.]); gy = np.cross(z, gx)
            half = float(np.abs((me - c) @ gx).max())
            contact_v, _ = pp.grasp_contact(D, h)
            if contact_v is None:
                continue
            gc = dict(getattr(pp.grasp_contact, "last", {}))
            zc = gc.get("grip_centre_mm", contact_v[2] * 1e3) * 1e-3
            grip = np.r_[contact_v[:2], zc]; lever = float(contact_v[2] - zc)
            Rv = None; tdir = rhat
            if len(pitches) > 1:
                qv, _, _, okv = robot.ik(w, "grasp", list(map(float, contact_v + [0, 0, 0.05])), h, seed=list(map(float, np.r_[q0[:5], opened])))
                if okv:
                    Rv = quat_rot(np.asarray(robot.site_pose(w, "grasp", qv)[3:])); qv0 = qv
                    # the arm's reachable tilt plane at this base yaw: d(approach axis)/d(wrist flex) (5-DOF SO-101)
                    qd = list(map(float, qv)); qd[3] += 1e-3
                    dz_ = quat_rot(np.asarray(robot.site_pose(w, "grasp", qd)[3:]))[:, 2] - Rv[:, 2]
                    if np.linalg.norm(dz_[:2]) > 1e-6:
                        tdir = np.r_[dz_[:2] / np.linalg.norm(dz_[:2]), 0.]
                        tdir = tdir if tdir @ rhat >= 0 else -tdir
            for th_deg in pitches:
                for side in ((1,) if th_deg == 0 else (1, -1)):
                    th = math.radians(th_deg)
                    a = math.cos(th) * z + math.sin(th) * side * tdir
                    gxe = gx - (gx @ a) * a; gxe /= np.linalg.norm(gxe)
                    jaw_tilt = math.degrees(math.asin(min(1.0, abs(gxe[2]))))
                    stage = 0; rec = None
                    while True:
                        if 2 * half > pp.MAX_GRASP_WIDTH:
                            break
                        stage = 1
                        if jaw_tilt > JAW_AXIS_TOL_DEG:
                            break
                        stage = 2
                        if _covered(me, near_s, a):
                            break
                        stage = 3
                        s_top = float((me @ a).max()); gyt = np.cross(a, gxe)
                        o = near[near @ a > s_top - pp.JAW_DEPTH] - c
                        aa, bb = o @ gxe, o @ gyt; inner = half - 1e-4
                        if ((np.abs(aa) >= inner) & (np.abs(aa) <= half + pp.JAW_BAND) & (np.abs(bb) <= pp.JAW_HALF_WIDTH)).any():
                            break
                        stage = 4
                        site = grip + a * lever
                        if (site - a * pp.PAD_BELOW_SITE)[2] < -0.003 + pp.PAD_TABLE_CLEAR:
                            site = site + a * ((-0.003 + pp.PAD_TABLE_CLEAR) - (site - a * pp.PAD_BELOW_SITE)[2]) / max(a[2], 1e-3)
                        stage = 5
                        if th_deg == 0:   # identical to pick_plan.grasp_pose (vertical, no desired_rot)
                            g = pp.grasp_pose(w, robot, D, h, np.r_[q0[:5], opened])
                            if g is None:
                                break
                            at, above, dz = g; site = contact_v; rot = None
                        else:
                          if Rv is None:
                            break
                          F0 = np.c_[gx, np.cross(z, gx), z]; F1 = np.c_[gxe, np.cross(a, gxe), a]
                          rot = F1 @ F0.T @ Rv
                          def ik(pos, seed):
                            q, ep, er, ok = robot.ik(w, "grasp", list(map(float, pos)), h, seed=list(map(float, seed)),
                                                     desired_rot=np.asarray(rot).tolist())
                            return np.asarray(q[:5]) if ok else None
                          at = ik(site, np.r_[qv0[:5], opened])
                          if at is None:
                            break
                          above, dz = None, 0.0
                          for dz_ in np.arange(0.05, 0.0149, -0.0025):
                            above = ik(site + a * dz_, np.r_[at, opened])
                            if above is not None:
                                dz = float(dz_); break
                          if above is None:
                            break
                        stage = 6
                        path = (pp._segment(np.r_[q0[:5], opened], np.r_[above, opened], n_path) + pp._segment(np.r_[above, opened], np.r_[at, opened], n_path)
                                + pp._segment(np.r_[at, opened], np.r_[at, pp.CLOSE], n_path // 2))
                        okp, link = pp.swept_clear(w, vols, path, near)
                        if not okp:
                            break
                        stage = 7
                        rec = dict(target=i, part=plan[i]["part_id"], pitch_deg=th_deg, side=side, jaw_tilt_deg=jaw_tilt, heading_idx=k, heading_deg=math.degrees(h),
                                   width_mm=2 * half * 1e3, top_mm=float(hi[2]) * 1e3, xy=c[:2].tolist(), approach_dz_mm=dz * 1e3,
                                   tilt_json=json.dumps({"contact": site.tolist(), "n": a.tolist(), "rot": np.asarray(rot).tolist(), "heading": h}))
                        break
                    if stage > best.get(th_deg, (-1, None))[0]:
                        best[th_deg] = (stage, rec)
        if not best:
            continue
        vert = best.get(0, (0, None))
        ok_tilt = sorted([(p, r) for p, (s, r) in best.items() if s == 7 and p > 0])
        recs.append(dict(target=i, part=plan[i]["part_id"], vertical=STAGES[vert[0]], vertical_rec=vert[1],
                         tilted=ok_tilt[0][1] if ok_tilt else None,
                         stage_by_pitch={str(p): STAGES[s] for p, (s, r) in sorted(best.items())}))
    return recs, counts
