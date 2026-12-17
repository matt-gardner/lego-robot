"""Tiny scene-building layer over the public legophys World API (typed catalog bodies).

All units SI. The benchmark table top is at TABLE_Z (native table cuboid 400x400x10 mm
half-extents, centred at z=-13 mm) and has friction 1.0; pair friction is max(a, b).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

TABLE_Z = -0.003
G = 9.81
DT = 0.002
ABS_DENSITY = 1050.0


def quat_axis(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    s = math.sin(angle / 2)
    return [math.cos(angle / 2), a[0] * s, a[1] * s, a[2] * s]


def quat_mul(p, q):
    w1, x1, y1, z1 = p
    w2, x2, y2, z2 = q
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def hull_mass_properties(verts, density):
    """Exact uniform-density mass, COM and inertia tensor of a convex hull."""
    from scipy.spatial import ConvexHull
    v = np.asarray(verts, float)
    hull = ConvexHull(v)
    inside = v[hull.vertices].mean(0)
    mass = 0.0
    first = np.zeros(3)
    cov = np.zeros((3, 3))
    canon = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 120.0
    for simplex in hull.simplices:
        a, b, c = v[simplex] - inside
        if np.linalg.det(np.stack([a, b, c], 1)) < 0:
            b, c = c, b
        A = np.stack([a, b, c], 1)
        det = np.linalg.det(A)
        m = density * det / 6.0
        mass += m
        first += m * (a + b + c) / 4.0
        cov += density * det * A @ canon @ A.T
    com = first / mass
    cov_c = cov - mass * np.outer(com, com)
    inertia = np.trace(cov_c) * np.eye(3) - cov_c
    return mass, com + inside, inertia


def _mat_to_wxyz(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def _inertial(mass, com, inertia):
    evals, evecs = np.linalg.eigh(inertia)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    q = _mat_to_wxyz(evecs)
    return {"mass_kg": float(mass), "center_of_mass_m": [float(x) for x in com],
            "principal_axes_wxyz": [float(x) for x in q],
            "diagonal_kg_m2": [float(x) for x in evals], "model": "fasttests_analytic_uniform"}


def manifest(part_id, shapes, *, friction=0.5, density=ABS_DENSITY):
    """shapes: list of ("box", centre, half_extents) or ("hull", vertices) in body frame."""
    hulls = []
    out_shapes = []
    for s in shapes:
        if s[0] == "box":
            c, h = np.asarray(s[1], float), np.asarray(s[2], float)
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
            hulls.append(corners)
            out_shapes.append({"kind": "box", "pose": {"xyz": [float(x) for x in c], "quat": [1.0, 0, 0, 0]},
                               "half_extents_m": [float(x) for x in h]})
        elif s[0] == "hull":
            vv = np.asarray(s[1], float)
            hulls.append(vv)
            out_shapes.append({"kind": "convex_hull", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                               "vertices_m": vv.tolist()})
        else:
            raise ValueError(s[0])
    mass = 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for vv in hulls:  # shapes assumed non-overlapping
        m, c, I = hull_mass_properties(vv, density)
        mass += m
        first += m * c
        second += I + m * (np.dot(c, c) * np.eye(3) - np.outer(c, c))
    com = first / mass
    inertia = second - mass * (np.dot(com, com) * np.eye(3) - np.outer(com, com))
    return {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": part_id,
            "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
            "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                      "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
            "inertial": _inertial(mass, com, inertia),
            "material": {"density_kg_m3": float(density), "friction": float(friction), "measured": False},
            "shapes": out_shapes, "provenance": {"fasttests": part_id}}


def box(part_id, half, **kw):
    return manifest(part_id, [("box", [0, 0, 0], half)], **kw)


_PARK_TEXT = None   # set below (needs manifest())


def com_of(man):
    return np.asarray(man["inertial"]["center_of_mass_m"]) if isinstance(man, dict) else \
        np.asarray(json.loads(man)["inertial"]["center_of_mass_m"])


class Scene:
    """Collects (manifest, pose) then builds a native World."""

    def __init__(self):
        self.items = []

    def add(self, man, xyz, wxyz=(1.0, 0, 0, 0)):
        q = np.asarray(wxyz, float)
        q = q / np.linalg.norm(q)
        em = os.environ.get("FASTTESTS_ENV_MASS")
        if em:
            m_ = json.loads(man) if isinstance(man, str) else man
            if m_.get("part_id") == "fasttests_frozen_env":
                # Probe for the frozen-env question: rescale the fused env body's mass and inertia.
                m_ = json.loads(json.dumps(m_))
                s = float(em) / float(m_["inertial"]["mass_kg"])
                m_["inertial"]["mass_kg"] = float(em)
                m_["inertial"]["diagonal_kg_m2"] = [d * s for d in m_["inertial"]["diagonal_kg_m2"]]
                man = m_
        text = man if isinstance(man, str) else json.dumps(man)
        eps = float(os.environ.get("FASTTESTS_PERTURB_M", "0") or 0)
        if eps:
            xyz = [float(x) + eps * (1 + (len(self.items) % 3)) for x in xyz]
        self.items.append((text, [float(x) for x in xyz], [float(x) for x in q]))
        return len(self.items) - 1

    def build(self):
        import legophys
        _se = os.environ.get("FASTTESTS_STATIC_ENV", "")
        if _se not in ("", "0", "1"):
            raise RuntimeError(f"FASTTESTS_STATIC_ENV={_se!r}: use 1 (static env) or 0/unset (dynamic env)")
        static_env = _se == "1"
        items = list(self.items)
        statics = []
        if static_env:
            # Truly static frozen env (World.add_static_catalog_part, robustness helper 9332da9): the env slot keeps
            # its body index (so every scene's body ids stay valid) but holds a parked 1 mm cube resting on the
            # table corner; the env compound itself becomes a static part.
            for i, (m, x, q) in enumerate(items):
                if '"part_id": "fasttests_frozen_env"' in m or '"part_id":"fasttests_frozen_env"' in m:
                    statics.append((m, x, q))
                    items[i] = (_PARK_TEXT, [0.38, 0.38, -0.003 + 0.0005], [1.0, 0, 0, 0])
        (m0, x0, q0), rest = items[0], items[1:]
        w = legophys.World.from_catalog_part(m0, xyz=x0, wxyz=q0)
        for m, x, q in rest:
            w.add_catalog_part(m, x, q)
        if statics:
            if not hasattr(w, "add_static_catalog_part"):
                raise RuntimeError("FASTTESTS_STATIC_ENV=1 needs World.add_static_catalog_part")
            for m, x, q in statics:
                w.add_static_catalog_part(m, x, q)
        return w


_PARK_TEXT = json.dumps(box("fasttests_parked_env_slot", [0.0005, 0.0005, 0.0005]))


def poses(w):
    return np.array(w.poses())


def vels(w):
    return np.array(w.velocities())


def max_overlap(w):
    """Deepest current penetration in metres (>=0), from the native cold geometry query."""
    c = w.current_contacts()
    return max([-g for _, _, g in c] + [0.0])


def rot_angle(q1, q2):
    d = abs(float(np.dot(q1, q2)))
    return 2 * math.acos(min(1.0, d))


def com_world(pose, com_body):
    return np.asarray(pose[:3]) + quat_rot(pose[3:]) @ np.asarray(com_body)
