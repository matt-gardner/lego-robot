"""Frozen-environment fusion and pile-state extraction.

A "frozen environment" is ONE heavy rigid body made of arbitrary fixed shapes (incline
slabs, V cradles, slot walls, or the neighbours of a pile body at their recorded poses)
plus a thin base plate lying on the native table. legophys has no static bodies; a 20 kg
compound resting flat on the μ=1 table is static to well below the test tolerances (its
own drift is measured and reported as an adequacy check in every scene that uses it).
This reproduces the "partners fixed" setup of Physics A's static_lp.py.
"""
from __future__ import annotations

import json

import numpy as np

from lp_scene import TABLE_Z, _mat_to_wxyz, quat_rot

ENV_MASS = 20.0
PLATE_HALF_Z = 0.0015


def _compose(body_xyz, body_q, shape_pose):
    R = quat_rot(body_q)
    t = np.asarray(body_xyz) + R @ np.asarray(shape_pose["xyz"], float)
    Rs = R @ quat_rot(shape_pose["quat"])
    return t, Rs


def transformed_shapes(man, xyz, wxyz, shift=(0, 0, 0)):
    """Shapes of a catalog manifest re-expressed in the world frame (+shift)."""
    out = []
    shift = np.asarray(shift, float)
    R = quat_rot(wxyz)
    for s in man["shapes"]:
        s = json.loads(json.dumps(s))
        t, Rs = _compose(xyz, wxyz, s["pose"])
        t = t + shift
        if s["kind"] == "convex_hull":
            v = (np.asarray(s["vertices_m"]) @ Rs.T) + t
            s["vertices_m"] = v.tolist()
            s["pose"] = {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]}
        else:
            s["pose"] = {"xyz": t.tolist(), "quat": _mat_to_wxyz(Rs).tolist()}
        for c in s.get("end_clip_planes", []):  # body-frame planes: n.x <= offset
            n_old = np.asarray(c["normal"], float)
            n = R @ n_old
            c["normal"] = n.tolist()
            c["offset_m"] = float(c["offset_m"] + n @ (np.asarray(xyz) + shift))
        out.append(s)
    return out


def hull_shape(vertices):
    return {"kind": "convex_hull", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
            "vertices_m": np.asarray(vertices, float).tolist()}


def box_shape(centre, half, wxyz=(1.0, 0, 0, 0)):
    return {"kind": "box", "pose": {"xyz": [float(x) for x in centre], "quat": [float(x) for x in wxyz]},
            "half_extents_m": [float(x) for x in half]}


def env_manifest(shapes, *, friction=0.5, plate_centre_xy=(0.0, 0.0), plate_half_xy=(0.06, 0.06)):
    """Heavy frozen compound in world coordinates; body origin at the world origin.

    A base plate [TABLE_Z, TABLE_Z+2*PLATE_HALF_Z] is added; everything else must lie above it
    (callers shift pile content up by 2*PLATE_HALF_Z, see extract())."""
    cx, cy = plate_centre_xy
    pz = TABLE_Z + PLATE_HALF_Z
    shapes = list(shapes) + [box_shape([cx, cy, pz], [plate_half_xy[0], plate_half_xy[1], PLATE_HALF_Z])]
    hx, hy, hz = plate_half_xy[0], plate_half_xy[1], 0.02
    m = ENV_MASS
    diag = [m * (hy * hy + hz * hz) / 3, m * (hx * hx + hz * hz) / 3, m * (hx * hx + hy * hy) / 3]
    return {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": "fasttests_frozen_env",
            "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
            "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                      "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
            "inertial": {"mass_kg": m, "center_of_mass_m": [cx, cy, pz], "principal_axes_wxyz": [1.0, 0, 0, 0],
                         "diagonal_kg_m2": diag, "model": "fasttests_frozen_environment"},
            "material": {"density_kg_m3": 1050.0, "friction": float(friction), "measured": False},
            "shapes": shapes, "provenance": {"fasttests": "frozen environment"}}


def load_state(path):
    d = json.load(open(path))
    for b in d["bodies"]:
        b["name"] = b["name"].split("#")[0]
    return d


def state_static_boxes(w):
    """Portable record of a world's static boxes (A's static-box API, 2c0c7d4): [] on builds without it."""
    f = getattr(w, "static_boxes", None)
    if f is None:
        return []
    return [{"id": int(i), "center_m": list(map(float, c)), "half_m": list(map(float, h)),
             "wxyz": list(map(float, q)), "friction": float(fr)} for i, c, h, q, fr in f()]


def apply_static_boxes(w, state):
    """Replay a state's static boxes into a freshly built world. Returns None if fine, else a SKIP reason
    (state has statics but this build lacks add_static_box)."""
    sb = state.get("static_boxes") or []
    if not sb:
        return None
    if not hasattr(w, "add_static_box"):
        return "state has %d static boxes; build lacks World.add_static_box" % len(sb)
    for b in sb:
        w.add_static_box(b["center_m"], b["half_m"], b["wxyz"], b["friction"])
    return None


def add_static_boxes_to_oracle_scene(sc, state):
    """Append a state's static boxes to an lp_scene.Scene as box items for the Rapier oracle; returns their
    indices (pass them in rapier_run(fixed=...))."""
    from lp_scene import box
    idx = []
    for k, b in enumerate(state.get("static_boxes") or []):
        idx.append(sc.add(box(f"static{k}", b["half_m"], friction=b["friction"]), b["center_m"], b["wxyz"]))
    return tuple(idx)


def body_radius(man):
    """Bounding-sphere radius of a manifest about the body origin."""
    r = 0.0
    for s in man["shapes"]:
        c = np.linalg.norm(s["pose"]["xyz"])
        if s["kind"] == "box":
            r = max(r, c + np.linalg.norm(s["half_extents_m"]))
        elif s["kind"] == "convex_hull":
            r = max(r, float(np.linalg.norm(s["vertices_m"], axis=1).max()) + c)
        else:
            rad = s.get("outer_radius_m", s.get("radius_m", 0.0))
            r = max(r, c + float(np.hypot(rad, s["half_length_m"])))
    return r


def neighbours(state, targets, radius):
    """Bodies whose bounding sphere comes within `radius` of a target's bounding sphere."""
    pos = {b["id"]: np.asarray(b["pose_xyz_wxyz"][:3]) for b in state["bodies"]}
    rad = {}
    for b in state["bodies"]:
        rad[b["id"]] = body_radius(json.load(open(b["manifest_path"])))
    out = []
    for b in state["bodies"]:
        if b["id"] in targets:
            continue
        if min(np.linalg.norm(pos[b["id"]] - pos[t]) - rad[b["id"]] - rad[t] for t in targets) <= radius:
            out.append(b["id"])
    return out


def extract(state, targets, *, frozen=None, radius=0.03, dynamic=(), keep_velocity=False):
    """Build a Scene: `targets` (+`dynamic`) free, the frozen set fused into one env body."""
    from lp_scene import Scene
    byid = {b["id"]: b for b in state["bodies"]}
    frozen = list(frozen) if frozen is not None else neighbours(state, list(targets) + list(dynamic), radius)
    frozen = [f for f in frozen if f not in targets and f not in dynamic]
    shift = np.zeros(3)
    shapes = []
    for f in frozen:
        b = byid[f]
        man = json.load(open(b["manifest_path"]))
        p = b["pose_xyz_wxyz"]
        shapes += transformed_shapes(man, p[:3], p[3:], shift)
    free = list(targets) + list(dynamic)
    # The env's base plate sits on the table far from the pile (COM over it), so pile bodies keep
    # their real table contacts (table friction 1.0) and nothing is shifted.
    env = env_manifest(shapes, plate_centre_xy=(0.3, 0.3), plate_half_xy=(0.05, 0.05))
    sc = Scene()
    sc.add(env, [0, 0, 0])
    ids = {}
    vel = [[0.0] * 6]  # env body
    for t in free:
        b = byid[t]
        man = json.load(open(b["manifest_path"]))
        p = b["pose_xyz_wxyz"]
        ids[t] = sc.add(man, np.asarray(p[:3]) + shift, p[3:])
        vel.append(list(b.get("vel", [0.0] * 6)) if keep_velocity else [0.0] * 6)
    sc.velocities = vel
    return sc, ids, frozen


def apply_velocities(w, sc):
    """Set recorded velocities on a built World (needs the World.set_velocities API)."""
    if not hasattr(w, "set_velocities"):
        raise RuntimeError("this wheel has no World.set_velocities")
    w.set_velocities(sc.velocities)
