"""Hinged moving-jaw geometry in the grasp-site frame (robot file meshes), for the jaw-parallel grasp rule.
jaw_table(robot_doc, w, robot, q_arm) -> list of (q_grip, gap_min_m, z_contact_m (site frame), face_tilt_deg)
  gap(z) = moving-jaw inner x(z) - fixed-jaw inner x(z) over the pad height (site z in [-PAD_BELOW, +PAD_ABOVE]);
  closing on a part of width W stops at the q where min_z gap = W; the first contact is at argmin_z gap;
  face_tilt = slope of the moving inner face over the pad height (0 = parallel to the fixed pad)."""
import numpy as np
from pile_pick import quat_rot

PAD_Z = (-0.0084, 0.0021)


def _verts(doc, li):
    out = []
    for g in doc["description"]["links"][li]:
        if g["kind"] != "mesh":
            continue
        v = np.asarray(g["vertices"], float).reshape(-1, 3)
        out.append(np.asarray(g["pose"]["xyz"], float) + v @ quat_rot(np.asarray(g["pose"]["quat"], float)).T)
    return np.vstack(out)


def jaw_table(doc, w, robot, q_arm, qs=None, dz=0.0005, lateral=0.006):
    qs = np.arange(0.40, -0.1745, -0.005) if qs is None else qs
    V4, V5 = _verts(doc, 4), _verts(doc, 5)
    zs = np.arange(PAD_Z[0], PAD_Z[1] + 1e-9, dz)
    rows = []
    for qg in qs:
        q = np.r_[np.asarray(q_arm, float)[:5], qg]
        links = w.arm_fk(list(map(float, q)))
        sp = robot.site_pose(w, "grasp", list(map(float, q))); ps, Rs = np.asarray(sp[:3]), quat_rot(np.asarray(sp[3:]))
        def tosite(V, li):
            Lp, LR = np.asarray(links[li][:3]), quat_rot(np.asarray(links[li][3:]))
            return ((Lp + V @ LR.T) - ps) @ Rs
        A, B = tosite(V4, 4), tosite(V5, 5)
        fx, mx = [], []
        for z in zs:
            a = A[(np.abs(A[:, 2] - z) < dz) & (np.abs(A[:, 1]) < lateral)]
            b = B[(np.abs(B[:, 2] - z) < dz) & (np.abs(B[:, 1]) < lateral)]
            fx.append(a[:, 0].max() if len(a) else np.nan); mx.append(b[:, 0].min() if len(b) else np.nan)
        fx, mx = np.asarray(fx), np.asarray(mx)
        ok = ~np.isnan(mx) & ~np.isnan(fx)
        if ok.sum() < 3:
            continue
        gap = mx[ok] - np.nanmax(fx)
        k = int(np.argmin(gap)); zz = zs[ok]
        slope = np.polyfit(zz, mx[ok], 1)[0]
        rows.append((float(qg), float(gap[k]), float(zz[k]), float(np.degrees(np.arctan(slope)))))
    return rows


def close_on(table, width):
    """First-contact row for a part of `width` (interpolated over q): (q, z_contact, tilt_deg) or None."""
    for (q0, g0, z0, t0), (q1, g1, z1, t1) in zip(table, table[1:]):
        if g0 >= width >= g1:
            s = (g0 - width) / max(g0 - g1, 1e-9)
            return q0 + s * (q1 - q0), z0 if s < 0.5 else z1, t0 + s * (t1 - t0)
    return None
