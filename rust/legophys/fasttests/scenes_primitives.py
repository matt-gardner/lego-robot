"""#279 / #282 primitive scenes: sphere, cone, rounded_cylinder and 4-plane clipped
tubes. Additive: they only register new scene names (existing scenes untouched).
Imported at the end of scenes.py."""
from __future__ import annotations

import math

import numpy as np

from lp_scene import DT, G, TABLE_Z, Scene, quat_axis
from scenes import (ABS_DENSITY_, FLOOR, SCENES, Trace, env_manifest, rest_check, result, scene, slab)


def _manifest(part, shapes, mass, diag, com=(0, 0, 0), friction=0.5):
    return {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": part,
            "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
            "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                      "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
            "inertial": {"mass_kg": mass, "center_of_mass_m": list(com), "principal_axes_wxyz": [1.0, 0, 0, 0],
                         "diagonal_kg_m2": list(diag), "model": "analytic"},
            "material": {"density_kg_m3": ABS_DENSITY_, "friction": friction, "measured": False},
            "shapes": shapes, "provenance": {"fasttests": part}}


POSE0 = {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]}


def sphere_manifest(R=0.004):
    m = ABS_DENSITY_ * 4 / 3 * math.pi * R ** 3
    i = 0.4 * m * R * R
    return _manifest("sphere", [{"kind": "sphere", "pose": POSE0, "radius_m": R}], m, (i, i, i))


def cone_manifest(R=0.004, hl=0.004):
    """Solid cone, base disc at z=-hl, apex at z=+hl; COM at h/4 above the base."""
    h = 2 * hl
    m = ABS_DENSITY_ * math.pi * R * R * h / 3
    ia = 0.3 * m * R * R
    it = m * (3 / 20 * R * R + 3 / 80 * h * h)       # about the COM
    return _manifest("cone", [{"kind": "cone", "pose": POSE0, "radius_m": R, "half_length_m": hl}],
                     m, (it, it, ia), com=(0, 0, -hl + h / 4))


def rounded_cylinder_manifest(R=0.004, hl=0.003, b=0.0008):
    # mass properties by sampling the exact implicit shape (rest test only needs ~0.5%)
    r, hc = R - b, hl - b
    rng = np.random.default_rng(0)
    P = rng.uniform([-R, -R, -hl], [R, R, hl], (400000, 3))
    rho = np.hypot(P[:, 0], P[:, 1])
    dr = np.maximum(rho-r, 0); dz = np.maximum(np.abs(P[:, 2])-hc, 0)
    inside = dr*dr+dz*dz <= b*b
    vol = inside.mean()*(2*R)*(2*R)*(2*hl)
    m = ABS_DENSITY_*vol
    Q = P[inside]
    ia = m*np.mean(Q[:, 0]**2+Q[:, 1]**2); it = m*np.mean(Q[:, 1]**2+Q[:, 2]**2)
    return _manifest("rounded_cylinder", [{"kind": "rounded_cylinder", "pose": POSE0, "radius_m": R,
                                           "half_length_m": hl, "border_radius_m": b}], m, (it, it, ia))


@scene("sphere_rolls_down_10deg", ["round", "analytic", "primitive279"])
def _():
    """Solid ball (R 4 mm) rolling down a 10° slope, μ 0.5 (pure rolling). Analytic
    a = (5/7) g (sinθ - (r_r/R) cosθ), r_r = 1e-5 m nominal. Tolerance 5%."""
    R = 0.004
    th = math.radians(10)
    o = np.array([-0.1, 0, FLOOR + 0.008])
    sl, d, n = slab(th, o, length=0.24)
    sc = Scene()
    sc.add(env_manifest([sl]), [0, 0, 0])
    sc.add(sphere_manifest(R), o + 0.2 * d + R * n)
    w = sc.build()
    tr = Trace(w, int(0.5 / DT), every=5, overlap=False)
    along = (tr.P[:, 1, :3] - tr.P[0, 1, :3]) @ d
    mm = (tr.t >= 0.05) & (tr.t <= 0.45)
    a = -2 * np.polyfit(tr.t[mm], along[mm], 2)[0]
    ref = 5 / 7 * G * (math.sin(th) - 1e-5 / R * math.cos(th))
    err = abs(a - ref) / ref
    return result(err < 0.05, err * 100, 5.0, "% accel error vs rolling analytic", a_engine=a, a_analytic=ref,
                  a_no_rolling_resistance=5 / 7 * G * math.sin(th))


@scene("sphere_rests_on_table", ["round", "rest", "primitive279"])
def _():
    """Ball (R 4 mm) placed on the table: no drift, no sink."""
    sc = Scene()
    sc.add(sphere_manifest(), [0, 0, TABLE_Z + 0.004])
    return rest_check(sc, [0], seconds=3.0)


@scene("cone_rests_on_base", ["round", "rest", "primitive279"])
def _():
    """Cone (R 4 mm, h 8 mm) standing on its base disc: rests."""
    sc = Scene()
    sc.add(cone_manifest(), [0, 0, TABLE_Z + 0.004])
    return rest_check(sc, [0], seconds=3.0)


@scene("cone_drop_settles", ["round", "rest", "primitive279"])
def _():
    """Cone dropped base-down from 4 mm: settles (speed < 1 mm/s after 2 s), no sink, upright."""
    sc = Scene()
    sc.add(cone_manifest(), [0, 0, TABLE_Z + 0.004 + 0.004])
    w = sc.build()
    tr = Trace(w, int(3.0 / DT))
    v = tr.speed(0, 2.0)
    pen = float(tr.O[tr.window(1.0)].max()) * 1e3
    tilt = tr.tilt(0, 0.0)
    ok = v < 1e-3 and pen < 0.1 and tilt < 1.0
    return result(ok, v * 1e3, 1.0, "mm/s speed after 2 s", max_overlap_mm=pen, tilt_deg=tilt)


@scene("rounded_cylinder_rests_upright", ["round", "rest", "primitive279"])
def _():
    """Rounded cylinder (R 4, half 3, border 0.8 mm) standing on its flat face: rests."""
    sc = Scene()
    sc.add(rounded_cylinder_manifest(), [0, 0, TABLE_Z + 0.003])
    return rest_check(sc, [0], seconds=3.0)


@scene("rounded_cylinder_drop_settles", ["round", "rest", "primitive279"])
def _():
    """Rounded cylinder dropped flat from 4 mm: settles without sinking."""
    sc = Scene()
    sc.add(rounded_cylinder_manifest(), [0, 0, TABLE_Z + 0.003 + 0.004])
    w = sc.build()
    tr = Trace(w, int(3.0 / DT))
    v = tr.speed(0, 2.0)
    pen = float(tr.O[tr.window(1.0)].max()) * 1e3
    ok = v < 1e-3 and pen < 0.1
    return result(ok, v * 1e3, 1.0, "mm/s speed after 2 s", max_overlap_mm=pen)


@scene("clip4_wall_cell_rests", ["round", "rest", "primitive282"])
def _():
    """#282: one holed-wall cell (annulus r 1.6 mm hole, clipped by 4 planes to an
    8 x 9.6 mm rectangle, 1.6 mm thick) lying flat on the table: rests, no sink."""
    ro, ri, hl = 0.0065, 0.0016, 0.0008
    clips = [{"normal": [1.0, 0, 0], "offset_m": 0.004}, {"normal": [-1.0, 0, 0], "offset_m": 0.004},
             {"normal": [0, 1.0, 0], "offset_m": 0.0048}, {"normal": [0, -1.0, 0], "offset_m": 0.0048}]
    vol = 0.008 * 0.0096 * 0.0016 - math.pi * ri * ri * 0.0016
    m = ABS_DENSITY_ * vol
    ix = m * (0.0096 ** 2 + 0.0016 ** 2) / 12; iy = m * (0.008 ** 2 + 0.0016 ** 2) / 12; iz = m * (0.008 ** 2 + 0.0096 ** 2) / 12
    man = _manifest("wallcell", [{"kind": "annular_tube", "axis": "+Z", "pose": POSE0, "outer_radius_m": ro,
                                  "inner_radius_m": ri, "half_length_m": hl, "end_clip_planes": clips}], m, (ix, iy, iz))
    sc = Scene()
    sc.add(man, [0, 0, TABLE_Z + hl])
    return rest_check(sc, [0], seconds=3.0)
