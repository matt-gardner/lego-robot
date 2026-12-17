"""Fast legophys scenes. Each scene(ctx) returns a result dict:
  {"passed": bool, "metric": float, "limit": float, "unit": str, "details": {...}}
Registry order is the report order. Tolerances are justified in SCENES.md.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from frozen import (apply_static_boxes, box_shape, env_manifest, extract, hull_shape, load_state,
                    transformed_shapes)
from lp_scene import (DT, G, TABLE_Z, Scene, box, com_of, max_overlap, poses, quat_axis, quat_mul,
                      quat_rot, rot_angle, vels)
import oracles

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/mnt/dockyard/lego-robot-data/outputs"
ABS_DENSITY_ = 1050.0
CATALOG = f"{OUT}/rust-catalog-v2/pile-eligible-277/manifests-by-hash"
FLOOR = TABLE_Z + 0.003  # top of the frozen-env base plate
SCENES = {}


def scene(name, tags=()):
    def deco(fn):
        SCENES[name] = (fn, tuple(tags))
        return fn
    return deco


def catalog(part):
    d = f"{CATALOG}/{part}"
    return json.load(open(f"{d}/{sorted(os.listdir(d))[0]}"))


def result(passed, metric, limit, unit, **details):
    return {"passed": bool(passed), "metric": float(metric), "limit": float(limit), "unit": unit, "details": details}


class Trace:
    """Step a world and sample poses / velocities / overlap every `every` ticks."""

    def __init__(self, w, ticks, every=10, overlap=True):
        self.t, self.P, self.V, self.O = [], [], [], []
        self.sample(w, overlap)
        for _ in range(ticks // every):
            w.step(every)
            self.sample(w, overlap)
        self.t, self.P, self.V, self.O = map(np.asarray, (self.t, self.P, self.V, self.O))

    def sample(self, w, overlap):
        self.t.append(w.time)
        self.P.append(poses(w))
        self.V.append(vels(w))
        self.O.append(max_overlap(w) if overlap else 0.0)

    def window(self, t0):
        return self.t >= t0 - 1e-9

    def drift(self, i, t0):
        m = self.window(t0)
        p = self.P[m, i, :3]
        return float(np.linalg.norm(p - p[0], axis=1).max())

    def tilt(self, i, t0):
        m = self.window(t0)
        q = self.P[m, i, 3:]
        return float(max(math.degrees(rot_angle(q[0], qq)) for qq in q))

    def speed(self, i, t0=0.0):
        m = self.window(t0)
        return float(np.linalg.norm(self.V[m, i, :3], axis=1).max())

    def spin(self, i, t0=0.0):
        m = self.window(t0)
        return float(np.linalg.norm(self.V[m, i, 3:], axis=1).max())


# ---------------------------------------------------------------- geometry builders

def slab(theta, origin, length=0.06, thick=0.006, width=0.04):
    """Convex slab whose upper surface starts at `origin` and rises at angle theta along +x."""
    d = np.array([math.cos(theta), 0, math.sin(theta)])
    n = np.array([-math.sin(theta), 0, math.cos(theta)])
    o = np.asarray(origin, float)
    v = []
    for a in (o, o + length * d, o - thick * n, o + length * d - thick * n):
        for y in (-width / 2, width / 2):
            v.append(a + [0, y, 0])
    return hull_shape(v), d, n


def on_surface(o, d, n, s, half, theta):
    """Pose of a box (half extents along d, y, n) lying flat at arc length s on a slab surface."""
    c = np.asarray(o) + s * d + half[2] * n
    return c, quat_axis([0, 1, 0], -theta)


def incline_scene(theta, mu=0.5, half=(0.004, 0.004, 0.004), s=0.03, length=0.06):
    o = np.array([-0.1, 0, FLOOR + 0.008])
    sl, d, n = slab(theta, o, length=length)
    sc = Scene()
    sc.add(env_manifest([sl], friction=mu), [0, 0, 0])
    c, q = on_surface(o, d, n, s, half, theta)
    sc.add(box("cube", list(half), friction=mu), c, q)
    return sc, d


def incline_stick(theta, limit_mm=0.05):
    sc, d = incline_scene(theta)
    w = sc.build()
    tr = Trace(w, int(3.2 / DT))
    m = tr.window(0.2)
    along = (tr.P[m, 1, :3] - tr.P[m, 1, :3][0]) @ d
    creep = float(np.abs(along).max()) * 1e3
    return result(creep < limit_mm, creep, limit_mm, "mm creep 0.2-3.2 s",
                  cone_fraction=math.tan(theta) / 0.5, env_drift_mm=tr.drift(0, 0.2) * 1e3,
                  max_overlap_mm=float(tr.O.max() * 1e3))


@scene("incline_stick_20deg", ["friction", "analytic"])
def _():
    """Cube μ=0.5 on 20° slope (cone fraction 0.73): Coulomb says it sticks."""
    return incline_stick(math.radians(20))


@scene("incline_stick_088cone", ["friction", "analytic", "M1"])
def _():
    """Cube on slope needing 0.88 of the cone (the M1 utilisation level): must stick."""
    return incline_stick(math.atan(0.88 * 0.5))


@scene("incline_stick_095cone", ["friction", "analytic", "M1"])
def _():
    """Cube on slope needing 0.95 of the cone: must stick."""
    return incline_stick(math.atan(0.95 * 0.5))


def incline_slide(theta, tol):
    sc, d = incline_scene(theta, s=0.2, length=0.24)
    w = sc.build()
    tr = Trace(w, int(0.5 / DT), every=5, overlap=False)
    m = (tr.t >= 0.05) & (tr.t <= 0.45)
    along = (tr.P[:, 1, :3] - tr.P[0, 1, :3]) @ d
    a_fit = 2 * np.polyfit(tr.t[m], along[m], 2)[0]
    a_ref = -G * (math.sin(theta) - 0.5 * math.cos(theta))
    err = abs(a_fit - a_ref) / abs(a_ref)
    det = {"a_engine": a_fit, "a_analytic": a_ref}
    try:
        fr = oracles.rapier_run(sc, int(0.5 / DT), record_every=5)
        t = np.array([f["tick"] for f in fr]) * DT
        p = np.array([f["bodies"][1][:3] for f in fr])
        mm = (t >= 0.05) & (t <= 0.45)
        det["a_rapier"] = float(2 * np.polyfit(t[mm], (p[mm] - p[0]) @ d, 2)[0])
        det["rapier_rel_err"] = abs(det["a_rapier"] - a_ref) / abs(a_ref)
    except Exception as e:  # oracle missing is reported, never a pass
        det["rapier_error"] = repr(e)
    return result(err < tol, err * 100, tol * 100, "% accel error vs g(sinθ-μcosθ)", **det)


@scene("incline_slide_gap_sweep", ["friction", "analytic", "contact"])
def _():
    """Cube on a 35° slope (μ 0.5 -> must slide, a = g(sinθ-μcosθ)) started at normal gaps
    0, 1 nm, 4.9-6.9 nm, 1 µm, 10 µm and -1 µm (penetration). Analytically every case slides.
    0.6.5-0.6.7 and simpf freeze the cube COMPLETELY (zero velocity, it does not even fall) for gaps
    ~4.9-6.9 nm; rapier mode does not. Pass: every start slides (speed > 0.1 m/s after 0.2 s)."""
    import legophys
    th = math.radians(35)
    n = np.array([-math.sin(th), 0, math.cos(th)])
    sc, d = incline_scene(th, s=0.2, length=0.24)
    (me, xe, qe), (mb, xb, qb) = sc.items
    gaps = [0.0, 1e-9, 4.9e-9, 5.4e-9, 5.9e-9, 6.4e-9, 6.85e-9, 1e-6, 1e-5, -1e-6]
    stuck = []
    for g in gaps:
        w = legophys.World.from_catalog_part(me, xyz=[0, 0, 0], wxyz=qe)
        w.add_catalog_part(mb, list(np.asarray(xb) + g * n), qb)
        w.step(100)
        if float(np.linalg.norm(np.array(w.velocities())[1, :3])) < 0.1:
            stuck.append(g)
    return result(not stuck, len(stuck), 0.5, "starts that fail to slide (of %d)" % len(gaps),
                  stuck_gaps_m=stuck, gaps_m=gaps)


@scene("crossed_walls_s10_report", ["overlap", "report_only", "catalog"])
def _():
    """REPORT-ONLY (B): 65552p01 wall spawned 12.5 mm through 2408p02's thin slab hull (s10_0005 t=5 on
    0.6.8). Both bodies free on the real table, 2 s. Reports the pair's overlap; Lego-scale Rapier does not
    resolve it either (B: 0.6.8 12.6 mm, Rapier 14.8 mm), so it cannot gate."""
    import harvest_overlap as ho
    spec = json.load(open(os.path.join(HERE, "states", "crossed_walls_s10_0005_t5.json")))
    sc = Scene()
    for p in spec["parts"]:
        x = p["pose_xyzwxyz"]
        sc.add(json.load(open(os.path.join(HERE, "parts", p["part_id"] + ".json"))), x[:3], x[3:])
    w = sc.build()
    o0 = ho.pair_overlap(w, 1, 2)
    w.step(int(2.0 / DT))
    o1 = ho.pair_overlap(w, 1, 2)
    det = {"start_mm": o0}
    try:
        fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=(), record_every=int(2.0 / DT))
        sc2 = Scene()
        for k, (m, x, q) in enumerate(sc.items):
            bb = fr[-1]["bodies"][k]
            sc2.add(m, bb[:3], bb[3:7])
        det["rapier_2s_mm"] = ho.pair_overlap(sc2.build(), 1, 2)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(True, o1, float("inf"), "mm pair overlap after 2 s (report-only)", **det)


@scene("incline_slide_35deg", ["friction", "analytic", "rapier"])
def _():
    return incline_slide(math.radians(35), 0.03)


@scene("incline_slide_30deg", ["friction", "analytic", "rapier"])
def _():
    return incline_slide(math.radians(30), 0.05)


# ---------------------------------------------------------------- drop / restitution

@scene("drop_cube_50mm", ["contact", "analytic"])
def _():
    h = 0.004
    drop = 0.05
    sc = Scene()
    sc.add(box("cube", [h, h, h]), [0, 0, TABLE_Z + h + drop])
    w = sc.build()
    z = []
    for _ in range(400):
        w.step(1)
        z.append(poses(w)[0, 2] - TABLE_Z - h)
    z = np.array(z)
    hit = int(np.argmax(z <= 1e-5)) + 1
    ref = math.sqrt(2 * drop / G) / DT
    rebound = float(z[hit:].max()) * 1e3
    rest_pen = float(-z[-1]) * 1e3
    # reference-backed: max(0.02, 2 x Rapier-Coulomb resting depth 0.0015 mm) = 0.02 (unchanged)
    ok = abs(hit - ref) <= 1.5 and rebound < 0.05 and rest_pen < max(0.02, 2 * 0.0015)
    return result(ok, abs(hit - ref), 1.5, "ticks first-contact error", contact_tick=hit, analytic_tick=ref,
                  rebound_mm=rebound, rest_penetration_mm=rest_pen, rest_pen_limit_mm=max(0.02, 2 * 0.0015),
                  rapier_coulomb_rest_pen_mm=0.0015)


def plate_on_plate(tilt_deg, drop=0.1):
    hp = [0.016, 0.008, 0.0016]
    sc = Scene()
    sc.add(box("plate", hp), [0, 0, TABLE_Z + hp[2]])
    q = quat_axis([1, 0.3, 0], math.radians(tilt_deg))
    sc.add(box("plate", hp), [0.002, 0.001, TABLE_Z + 3 * hp[2] + drop + 0.016], q)
    w = sc.build()
    tr = Trace(w, int(0.6 / DT), every=1)
    above = tr.P[-1, 1, 2] - tr.P[-1, 0, 2]
    pen = float(tr.O.max()) * 1e3
    ok = pen < 0.3 and above > 0.002
    return result(ok, pen, 0.3, "mm max overlap during impact", final_height_above_mm=above * 1e3,
                  impact_speed=math.sqrt(2 * G * (drop + 0.016)))


@scene("thin_plate_drop_flat", ["penetration"])
def _():
    return plate_on_plate(0.0)


@scene("thin_plate_drop_edge45", ["penetration"])
def _():
    return plate_on_plate(45.0)


@scene("thin_plate_drop_corner", ["penetration"])
def _():
    return plate_on_plate(70.0, drop=0.15)


# ---------------------------------------------------------------- stacks

def rest_check(sc, free, seconds=5.0, settle=0.1, drift_mm=0.05, tilt_deg=0.05):
    w = sc.build()
    tr = Trace(w, int(seconds / DT))
    drift = max(tr.drift(i, settle) for i in free) * 1e3
    tilt = max(tr.tilt(i, settle) for i in free)
    pen = float(tr.O[tr.window(settle)].max()) * 1e3
    vend = max(tr.speed(i, seconds - 0.5) for i in free)
    ok = drift < drift_mm and tilt < tilt_deg and pen < 0.1 and vend < 1e-3
    return result(ok, drift, drift_mm, "mm max drift", tilt_deg=tilt, max_overlap_mm=pen, end_speed=vend)


@scene("stack_3", ["rest", "analytic"])
def _():
    h = [0.008, 0.008, 0.0048]
    sc = Scene()
    for i in range(3):
        sc.add(box("b", h), [0, 0, TABLE_Z + h[2] * (2 * i + 1)])
    return rest_check(sc, range(3))


@scene("stack_10", ["rest", "analytic"])
def _():
    h = [0.008, 0.008, 0.0048]
    sc = Scene()
    for i in range(10):
        sc.add(box("b", h), [0, 0, TABLE_Z + h[2] * (2 * i + 1)])
    return rest_check(sc, range(10))


@scene("pyramid_3_2_1", ["rest", "analytic"])
def _():
    h = [0.008, 0.008, 0.0048]
    sc = Scene()
    gap = 0.0002
    for row, n in enumerate((3, 2, 1)):
        for k in range(n):
            x = (k - (n - 1) / 2) * (2 * h[0] + gap)
            sc.add(box("b", h), [x, 0, TABLE_Z + h[2] * (2 * row + 1)])
    return rest_check(sc, range(6))


def offset_pair(frac):
    h = [0.008, 0.008, 0.0048]
    sc = Scene()
    sc.add(box("b", h), [0, 0, TABLE_Z + h[2]])
    sc.add(box("b", h), [frac * 2 * h[0], 0, TABLE_Z + 3 * h[2]])
    return sc


@scene("offset_stack_hold_45pct", ["rest", "analytic"])
def _():
    """COM 5% of length inside the support edge: statics says it holds."""
    return rest_check(offset_pair(0.45), [0, 1])


@scene("offset_stack_topple_55pct", ["analytic"])
def _():
    """COM 5% of length beyond the support edge: statics says it topples."""
    w = offset_pair(0.55).build()
    w.step(int(1.5 / DT))
    dz = (TABLE_Z + 3 * 0.0048 - poses(w)[1, 2]) * 1e3
    return result(dz > 4.0, dz, 4.0, "mm top-brick drop (must exceed)")


# ---------------------------------------------------------------- M1 wedge

def wedge_geometry(a_deg=48.0, b_deg=76.0, L=0.0078, T=0.0096, W=0.0078):
    a, b = math.radians(a_deg), math.radians(b_deg)
    v0 = np.array([0.0, 0, FLOOR + 0.02])
    dL = np.array([-math.cos(a), 0, math.sin(a)])
    nL = np.array([math.sin(a), 0, math.cos(a)])
    dR = np.array([math.cos(b), 0, math.sin(b)])
    nR = np.array([-math.sin(b), 0, math.cos(b)])
    s0 = -T * math.cos(a + b) / math.sin(a + b)
    centre = v0 + (s0 + L / 2) * dL + (T / 2) * nL
    # box axes: x along -dL (towards the right wall), z along nL
    q = quat_axis([0, 1, 0], -(math.pi - a))
    q = quat_mul(q, [1, 0, 0, 0])
    R = quat_rot(q)
    assert np.allclose(R[:, 2], nL, atol=1e-9) or np.allclose(R[:, 2], -nL, atol=1e-9)
    contacts = [((v0 + s0 * dL)[[0, 2]], nL[[0, 2]]), ((v0 + (s0 + L) * dL)[[0, 2]], nL[[0, 2]]),
                ((v0 + s0 * dL + T * nL)[[0, 2]], nR[[0, 2]])]
    return v0, dL, nL, dR, nR, centre, q, contacts, (L, W, T)


def wedge_walls(v0, dL, nL, dR, nR, length=0.04, thick=0.006, width=0.03):
    def wall(d, n):
        v = []
        for p in (v0, v0 + length * d, v0 - thick * n, v0 + length * d - thick * n):
            for y in (-width / 2, width / 2):
                v.append(p + [0, y, 0])
        return hull_shape(v)
    return [wall(dL, nL), wall(dR, nR)]


def ladder_pose(phi, a_deg=48.0, b_deg=76.0, L=0.0078, T=0.0096):
    """2D: box (L x T) rotated by phi touching the left (a) and right (b) V walls by one corner each."""
    a, b = math.radians(a_deg), math.radians(b_deg)
    nL = np.array([math.sin(a), math.cos(a)])
    nR = np.array([-math.sin(b), math.cos(b)])
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    cs = [R @ np.array([sx * L / 2, sz * T / 2]) for sx in (-1, 1) for sz in (-1, 1)]
    iL = int(np.argmin([nL @ c for c in cs]))
    iR = int(np.argmin([nR @ c for c in cs]))
    C = np.linalg.solve(np.stack([nL, nR]), np.array([-nL @ cs[iL], -nR @ cs[iR]]))
    return C, [(C + cs[iL], nL), (C + cs[iR], nR)]


def ladder_fraction(phi, mu, **kw):
    C, con = ladder_pose(phi, **kw)
    return oracles.wedge_lp_2d([(p, n, mu) for p, n in con], np.array([0, -G]), C)


def ladder_phi(target, mu=0.5, lo=15.0, hi=30.0):
    for _ in range(40):
        mid = (lo + hi) / 2
        if ladder_fraction(math.radians(mid), mu) < target:
            lo = mid
        else:
            hi = mid
    return math.radians((lo + hi) / 2)


def m1_ladder(target_fraction, phi=None, mu=0.5, seconds=5.0):
    """Brick wedged by two corners between a 48° face and a 76° wall (s203 angles; each partner
    touches it at one edge, like 88393/30145p01). Exact 2D Coulomb LP gives the cone fraction
    a static solution needs."""
    phi = ladder_phi(target_fraction, mu) if phi is None else phi
    frac = ladder_fraction(phi, mu)
    C, _ = ladder_pose(phi)
    a, b = math.radians(48), math.radians(76)
    v0 = np.array([0.0, 0, FLOOR + 0.02])
    dL = np.array([-math.cos(a), 0, math.sin(a)])
    nL = np.array([math.sin(a), 0, math.cos(a)])
    dR = np.array([math.cos(b), 0, math.sin(b)])
    nR = np.array([-math.sin(b), 0, math.cos(b)])
    sc = Scene()
    sc.add(env_manifest(wedge_walls(v0, dL, nL, dR, nR), friction=mu), [0, 0, 0])
    centre = v0 + np.array([C[0], 0, C[1]])
    sc.add(box("brick", [0.0039, 0.0039, 0.0048], friction=mu), centre, quat_axis([0, 1, 0], -phi))
    w = sc.build()
    tr = Trace(w, int(seconds / DT))
    creep = tr.drift(1, 0.0 if seconds < 2 else 0.2) * 1e3
    det = dict(mu=mu, phi_deg=math.degrees(phi), lp_cone_fraction=frac,
               tilt_deg=tr.tilt(1, 0.0 if seconds < 2 else 0.2),
               max_overlap_mm=float(tr.O.max() * 1e3), env_drift_mm=tr.drift(0, 0.2) * 1e3)
    try:
        fr = oracles.rapier_run(sc, int(seconds / DT), record_every=50)
        R = np.array([f["bodies"][1][:3] for f in fr])
        k0 = 0 if seconds < 2 else 5
        det["rapier_moved_mm"] = float(np.linalg.norm(R[k0:] - R[k0], axis=1).max() * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return creep, det


@scene("m1_ladder_088cone", ["M1", "static_lp"])
def _():
    """Static LP needs 0.88 of the cone (the s203 level) -> must hold, creep ~0."""
    creep, det = m1_ladder(0.88)
    return result(creep < 0.05, creep, 0.05, "mm creep 0.2-5 s", **det)


@scene("m1_ladder_060cone", ["M1", "static_lp"])
def _():
    creep, det = m1_ladder(0.60)
    return result(creep < 0.05, creep, 0.05, "mm creep 0.2-5 s", **det)


@scene("m1_ladder_infeasible_slides", ["M1", "static_lp"])
def _():
    """Same wedge at phi=40° where the LP needs 2.75x the cone: that pose has no static solution, so
    the brick must leave it (it slips/rotates ~2° into a nearby face-supported pose; Rapier
    reference does the same: ~1.5°, 0.5 mm). Pass: moved >0.05 mm and rotated >0.5°."""
    creep, det = m1_ladder(None, phi=math.radians(40), seconds=1.0)
    rot = det["tilt_deg"]
    return result(creep > 0.05 and rot > 0.5, creep, 0.05, "mm moved (must exceed)", **det)


@scene("m1_face_wedge_48_76", ["M1", "static_lp"])
def _():
    """Brick lying flat on the 48° face with its edge against the 76° wall: statically trivial
    (frictionless equilibrium exists); must rest with zero drift."""
    v0, dL, nL, dR, nR, centre, q, contacts, (L, W, T) = wedge_geometry()
    m = 1.0
    frac1 = oracles.wedge_lp_2d([(p, n, 1.0) for p, n in contacts], np.array([0, -m * G]), centre[[0, 2]])
    mu = 0.5  # face contact: frictionless-stable, LP fraction ~0
    frac = oracles.wedge_lp_2d([(p, n, mu) for p, n in contacts], np.array([0, -m * G]), centre[[0, 2]])
    sc = Scene()
    sc.add(env_manifest(wedge_walls(v0, dL, nL, dR, nR), friction=mu), [0, 0, 0])
    sc.add(box("brick", [L / 2, W / 2, T / 2], friction=mu), centre, q)
    w = sc.build()
    tr = Trace(w, int(5.0 / DT))
    creep = tr.drift(1, 0.2) * 1e3
    return result(creep < 0.05, creep, 0.05, "mm creep 0.2-5 s", mu=mu, lp_cone_fraction=frac,
                  tilt_deg=tr.tilt(1, 0.2), max_overlap_mm=float(tr.O.max() * 1e3), env_drift_mm=tr.drift(0, 0.2) * 1e3)


@scene("m1_lone_slope_slides", ["M1", "analytic"])
def _():
    """Control for the wedge: the same brick on the 48° face alone must slide (tan48 > μ)."""
    sc, d = incline_scene(math.radians(48), mu=0.5, half=(0.0039, 0.0039, 0.0048), s=0.01)
    w = sc.build()
    w.step(int(0.3 / DT))
    moved = float(np.linalg.norm(poses(w)[1, :3] - np.asarray(sc.items[1][1]))) * 1e3
    return result(moved > 5.0, moved, 5.0, "mm slid in 0.3 s (must exceed)")


# ---------------------------------------------------------------- catalog parts: press fit, edge plate, round

def bounds_z(man):
    import legophys
    w = legophys.World.from_catalog_part(json.dumps(man), xyz=[0, 0, 0.05])
    return np.asarray(w.body_mass_properties()[0]["collision_bounds_m"])


def seated_pair(top_dz=0.0096):
    m = catalog("3003")
    b = bounds_z(m)
    z0 = TABLE_Z - b[0, 2]
    sc = Scene()
    sc.add(m, [0, 0, z0])
    sc.add(m, [0, 0, z0 + top_dz])
    return sc, m


@scene("pressfit_3003_on_3003_rest", ["pressfit", "rest", "catalog"])
def _():
    """Catalog 2x2 brick seated on another (studs in tube/walls): rests with no drift or sink."""
    sc, _ = seated_pair()
    return rest_check(sc, [0, 1], seconds=3.0)


def _pressfit_incline(ticks):
    m = catalog("3003")
    b = bounds_z(m)
    th = math.radians(35)
    o = np.array([-0.1, 0, FLOOR + 0.008])
    sl, d, n = slab(th, o, length=0.24)
    sc = Scene()
    sc.add(env_manifest([sl]), [0, 0, 0])
    q = quat_axis([0, 1, 0], -th)
    c0 = o + 0.18 * d + (-b[0, 2]) * n
    sc.add(m, c0, q)
    sc.add(m, c0 + 0.0096 * n, q)
    w = sc.build()
    tr = Trace(w, ticks, every=5)
    rel = quat_rot(tr.P[0, 1, 3:]).T @ (tr.P[:, 2, :3] - tr.P[:, 1, :3]).T
    rel = rel.T
    rel_change = float(np.linalg.norm(rel[-1] - rel[0])) * 1e3
    rel_max = float(np.linalg.norm(rel - rel[0], axis=1).max()) * 1e3
    slid = float(np.linalg.norm(tr.P[-1, 1, :3] - tr.P[0, 1, :3])) * 1e3
    return sc, rel_change, rel_max, slid, float(tr.O.max() * 1e3)


@scene("pressfit_pair_on_35deg_incline_slide", ["pressfit", "friction", "catalog"])
def _():
    """Seated 3003 pair on a 35° slope (beyond the 26.6° friction angle): the pair slides, but the
    studs lock the top brick to the bottom one, so their relative pose must not change (<0.1 mm).
    225 ticks: ends before the slab-end impact (B: the pair hits the slab bottom / floor at ~0.73 m/s near
    tick 240; the post-impact unseating is pressfit_pair_on_35deg_incline_impact, REPORT)."""
    _sc, rel_change, rel_max, slid, ov = _pressfit_incline(225)
    ok = rel_change < 0.1 and slid > 20
    det = dict(slid_mm=slid, transient_max_mm=rel_max, max_overlap_mm=ov)
    try:
        fr = oracles.rapier_run(_sc, 225, fixed=(0,), record_every=5, extra={"friction_model": "coulomb"})
        P = np.array([[b[:7] for b in f["bodies"]] for f in fr])
        r = np.array([quat_rot(P[0, 1, 3:]).T @ (p[2, :3] - p[1, :3]) for p in P])
        det["rapier_coulomb_transient_max_mm"] = float(np.linalg.norm(r - r[0], axis=1).max() * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(ok, rel_change, 0.1, "mm final relative top/bottom offset", **det)


@scene("pressfit_pair_on_35deg_incline_impact", ["pressfit", "friction", "catalog", "report_only"])
def _():
    """REPORT: the same pair over 750 ticks, i.e. through the ~0.73 m/s slab-end / floor impact (tick ~240).
    Post-impact unseating is NOT gated: clutch (stud interference hold) is deliberately not modelled. Both
    engines unseat the top brick: legophys 0.6.11 18.3 mm final (19.0 transient), 0.6.9 19.0 (19.4); Rapier-
    Coulomb 15.4 final (18.5 transient); B's Rapier run 19.6 / 19.9 mm."""
    sc, rel_change, rel_max, slid, ov = _pressfit_incline(750)
    det = dict(slid_mm=slid, transient_max_mm=rel_max, max_overlap_mm=ov)
    try:
        fr = oracles.rapier_run(sc, 750, fixed=(0,), record_every=5, extra={"friction_model": "coulomb"})
        P = np.array([[b[:7] for b in f["bodies"]] for f in fr])
        r = np.array([quat_rot(P[0, 1, 3:]).T @ (p[2, :3] - p[1, :3]) for p in P])
        det["rapier_coulomb_transient_max_mm"] = float(np.linalg.norm(r - r[0], axis=1).max() * 1e3)
        det["rapier_coulomb_final_mm"] = float(np.linalg.norm(r[-1] - r[0]) * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(True, rel_change, float("inf"), "mm final relative top/bottom offset (report-only)", **det)


def edge_plate(plate_part, support_part, overhang_frac, yaw_deg=0.0, seconds=4.0):
    """Plate lying on top of a support, pushed out over its +x edge so that the plate COM is
    still `overhang_frac` of the support half-width inside the edge: statically it rests."""
    mp, ms = catalog(plate_part), catalog(support_part)
    bp, bs = bounds_z(mp), bounds_z(ms)
    zs = TABLE_Z - bs[0, 2]
    edge_x = bs[1, 0]
    q = quat_axis([0, 0, 1], math.radians(yaw_deg))
    cp = com_of(mp)
    # plate COM x target:
    x_com = edge_x - overhang_frac * (bs[1, 0] - bs[0, 0]) / 2
    offs = quat_rot(q) @ cp
    top = zs + bs[1, 2]
    # rest the plate on the support's highest point (studs included)
    sc = Scene()
    sc.add(ms, [0, 0, zs])
    sc.add(mp, [x_com - offs[0], -offs[1], top - bp[0, 2] + 1e-5], q)
    return rest_check(sc, [0, 1], seconds=seconds, settle=0.3, drift_mm=0.05, tilt_deg=0.05)


@scene("edge_plate_1126pt0_on_65559", ["edge_rocking", "catalog"])
def _():
    """s123 parts: thin 1126pt0 on 65559, overhanging one edge with its COM 30% inside. Must rest."""
    return edge_plate("1126pt0", "65559", 0.3)


@scene("edge_plate_3023_on_3003_yaw30", ["edge_rocking", "catalog"])
def _():
    return edge_plate("3023", "3003", 0.3, yaw_deg=30)


@scene("edge_plate_3020_on_3003", ["edge_rocking", "catalog"])
def _():
    return edge_plate("3020", "3003", 0.2)


def tube_manifest(ro=0.0032, ri=0.0024, hl=0.008, friction=0.5, density=ABS_DENSITY_):
    mass = density * math.pi * (ro * ro - ri * ri) * 2 * hl
    ia = 0.5 * mass * (ro * ro + ri * ri)
    it = mass * (3 * (ro * ro + ri * ri) + (2 * hl) ** 2) / 12
    return {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": "tube",
            "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
            "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                      "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
            "inertial": {"mass_kg": mass, "center_of_mass_m": [0, 0, 0], "principal_axes_wxyz": [1.0, 0, 0, 0],
                         "diagonal_kg_m2": [it, it, ia], "model": "analytic"},
            "material": {"density_kg_m3": density, "friction": friction, "measured": False},
            "shapes": [{"kind": "annular_tube", "axis": "+Z", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                        "outer_radius_m": ro, "inner_radius_m": ri, "half_length_m": hl, "end_clip_planes": []}],
            "provenance": {"fasttests": "tube"}}




@scene("tube_lying_on_table", ["round", "rest", "analytic"])
def _():
    """Annular tube (r 3.2/2.4 mm, 16 mm) lying on the table: rests, no rolling, no sinking."""
    m = tube_manifest()
    sc = Scene()
    sc.add(m, [0, 0, TABLE_Z + 0.0032], quat_axis([1, 0, 0], math.pi / 2))
    return rest_check(sc, [0], seconds=3.0)


@scene("bar_30374_drop_comes_to_rest", ["round", "rest", "catalog"])
def _():
    """Catalog bar 30374 (3.2 mm round, 32 mm) dropped lying from 10 mm: must come to rest
    (speed < 1 mm/s after 2 s) without rolling away (< 5 mm) or sinking (< 0.1 mm)."""
    m = catalog("30374")
    b = bounds_z(m)
    sc = Scene()
    q = quat_axis([1, 0, 0], math.pi / 2) if (b[1, 2] - b[0, 2]) > 0.01 else [1.0, 0, 0, 0]
    sc.add(m, [0, 0, TABLE_Z + 0.0016 + 0.01], q)
    w = sc.build()
    tr = Trace(w, int(3.0 / DT))
    v = tr.speed(0, 2.0)
    roll = float(np.linalg.norm(tr.P[-1, 0, :2] - tr.P[0, 0, :2])) * 1e3
    pen = float(tr.O[tr.window(1.0)].max()) * 1e3
    ok = v < 1e-3 and roll < 5 and pen < 0.1
    return result(ok, v * 1e3, 1.0, "mm/s speed after 2 s", roll_mm=roll, max_overlap_mm=pen)


@scene("cylinder_rolls_down_10deg", ["round", "analytic"])
def _():
    """Solid round bar rolling down a 10° slope (μ 0.5 allows pure rolling). Analytic
    a = (2/3) g (sinθ - (r_r/R) cosθ), rolling resistance r_r = 1e-5 m nominal. Tolerance 5%."""
    R, hl = 0.0016, 0.012
    mass = ABS_DENSITY_ * math.pi * R * R * 2 * hl
    ia, it = 0.5 * mass * R * R, mass * (3 * R * R + (2 * hl) ** 2) / 12
    m = {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": "bar",
         "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
         "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                   "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
         "inertial": {"mass_kg": mass, "center_of_mass_m": [0, 0, 0], "principal_axes_wxyz": [1.0, 0, 0, 0],
                      "diagonal_kg_m2": [it, it, ia], "model": "analytic"},
         "material": {"density_kg_m3": ABS_DENSITY_, "friction": 0.5, "measured": False},
         "shapes": [{"kind": "cylinder", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                     "radius_m": R, "half_length_m": hl}], "provenance": {"fasttests": "bar"}}
    th = math.radians(10)
    o = np.array([-0.1, 0, FLOOR + 0.008])
    sl, d, n = slab(th, o, length=0.24)
    sc = Scene()
    sc.add(env_manifest([sl]), [0, 0, 0])
    sc.add(m, o + 0.2 * d + R * n, quat_axis([1, 0, 0], math.pi / 2))
    w = sc.build()
    tr = Trace(w, int(0.5 / DT), every=5, overlap=False)
    along = (tr.P[:, 1, :3] - tr.P[0, 1, :3]) @ d
    mm = (tr.t >= 0.05) & (tr.t <= 0.45)
    a = -2 * np.polyfit(tr.t[mm], along[mm], 2)[0]
    ref = 2 / 3 * G * (math.sin(th) - 1e-5 / R * math.cos(th))
    err = abs(a - ref) / ref
    return result(err < 0.05, err * 100, 5.0, "% accel error vs rolling analytic", a_engine=a, a_analytic=ref,
                  a_no_rolling_resistance=2 / 3 * G * math.sin(th), a_sliding_would_be=G * (math.sin(th) - 0.5 * math.cos(th)))


@scene("phantom_65559_on_table", ["interpenetration", "contact", "catalog"])
def _():
    """B: single 65559 (s123 pieces) on the real table at a logged pose with a 5e-7 rad tilt. On 0.6.7 the
    tube side-wall fallback reports a phantom table overlap of 175 mm (native-annular-finite-search).
    Pass: worst current_contacts overlap at t=0 and after 1 s both < 0.1 mm."""
    m = json.load(open("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v8-065/seed_00123/pieces/65559.json"))
    sc = Scene()
    sc.add(m, [2.500144712991599e-06, 5.004221934667638e-07, 0.006600008577864693],
           [0.9999999997217683, 4.907036792612557e-07, 2.7384102403119436e-08, 2.358432589968869e-05])
    w = sc.build()
    o0 = max_overlap(w)
    w.step(int(1.0 / DT))
    o1 = max_overlap(w)
    worst = max(o0, o1) * 1e3
    return result(worst < 0.1, worst, 0.1, "mm worst overlap (t=0, t=1 s)", t0_mm=o0 * 1e3, t1_mm=o1 * 1e3,
                  methods=[list(c) for c in w.current_contacts_with_methods()][:4])


@scene("arm_pick_primitive_after100", ["arm", "grasp", "report_only"])
def _():
    """REPORT-ONLY: legacy primitive pick; does NOT exercise catalog-pile contact and is NOT grasp coverage.
    Primitive 3001 bricks dropped per
    outputs/solid_brick_v1/after-100/drops.json (100 bodies), 1300 settle ticks, then the native paired,
    accessible pick of an upright target with the SO-101 (lego-canonical robot-model/so101.xml): 5000
    pick ticks. Reports lift (mm), slip (mm) and arm depth; check_python.py's own criterion is
    lift >= 60 mm, slip < 0.1 mm, arm depth < 0.05 mm. Shows whether pile changes make grasp worse."""
    import legophys
    root = os.path.abspath(os.path.join(HERE, "..", "..", "..", "outputs", "solid_brick_v1", "after-100"))
    robot = "/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml"
    w = legophys.World.primitive_3001()
    step = 0
    for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
        target = round(500 * ev["simulation_time_s"])
        w.step(target - step)
        step = target
        w.add_event(json.dumps(ev["placements"]))
    w.step(1300)
    w.start_pick(robot, accessible=True, paired=True)
    tgt, _ = w.pick_state()
    z0 = w.poses()[tgt - 1][2]
    w.step(5000)
    lift = (w.poses()[tgt - 1][2] - z0) * 1e3
    slip = w.pick_state()[1] * 1e3
    depth = w.arm_depth() * 1e3
    ok = lift >= 60 and slip < 0.1 and depth < 0.05
    return result(True, slip, float("inf"), "mm slip (report-only; legacy primitive pick)", lift_mm=lift,
                  arm_depth_mm=depth, target=tgt, own_criterion_passed=ok)


@scene("lost_brick_primitive_after100_drops", ["stress", "primitive", "ejection"])
def _():
    """LOST BRICK (A, probe simplified-friction lostbrick.py): World.primitive_3001() with the after-100 drop events
    (as arm_pick_primitive_after100, no arm), stepped to tick 1400. Gate: max body speed over the run <= 1 m/s and no
    engine error. rc3b 8786d78: brick 63 launches to 32 m/s at tick 1342; fixed in rc3 89ada16."""
    import legophys
    root = os.path.abspath(os.path.join(HERE, "..", "..", "..", "outputs", "solid_brick_v1", "after-100"))
    w = legophys.World.primitive_3001()
    step, vmax, at, who, smax = 0, 0.0, 0, 0, 0.0
    def track():
        nonlocal vmax, at, who, smax
        V = np.asarray(w.velocities())
        if len(V):
            s = np.linalg.norm(V[:, :2], axis=1)        # horizontal: free fall of the drops reaches ~1.1 m/s vertical
            smax = max(smax, float(np.linalg.norm(V[:, :3], axis=1).max()))
            if s.max() > vmax:
                vmax, at, who = float(s.max()), step, int(s.argmax()) + 1
    try:
        for ev in json.load(open(os.path.join(root, "drops.json")))["events"]:
            target = min(round(500 * ev["simulation_time_s"]), 1400)
            while step < target:
                w.step(1); step += 1; track()
            if step >= 1400:
                break
            w.add_event(json.dumps(ev["placements"]))
        while step < 1400:
            w.step(1); step += 1; track()
    except Exception as e:
        return result(False, float("inf"), 1.0, "m/s max horizontal body speed to tick 1400 (and no engine error)",
                      error=repr(e)[:200], tick=step)
    return result(vmax <= 1.0 and smax <= 3.0, vmax, 1.0,
                  "m/s max horizontal body speed to tick 1400 (and |v| <= 3 m/s, no engine error)",
                  at_tick=at, body=who, max_speed_m_s=smax)


# ---------------------------------------------------------------- arm identity

ARM_FIXTURE = f"{OUT}/physics-reference-suite-v1/arm-catalog-append-001/fixture"
GOLDEN = os.path.join(HERE, "golden")


def _hex(values):
    return [format(np.float64(x).view(np.uint64), "016x") for x in np.asarray(values, float).ravel()]


def arm_trace(with_brick):
    import legophys
    w = legophys.World.from_compiled(open(f"{ARM_FIXTURE}/arm-no-free.xml").read(),
                                     open(f"{ARM_FIXTURE}/compiled-robot-only.json").read())
    if with_brick:
        m = catalog("3003")
        b = bounds_z(m)
        w.add_catalog_part(json.dumps(m), [0.24, -0.1, TABLE_Z - b[0, 2]], [1.0, 0, 0, 0])
    w.control(list(w.joints()))
    rec = []
    for _ in range(8):  # the 8-tick hold of the Rust robot-only guard
        w.step(1)
        rec.append(_hex(list(w.joints()) + list(w.joint_velocities())))
    w.control([0.3, -0.3, 0.3, 0.2, 0.2, 0.3])
    for _ in range(8):
        w.step(100)
        rec.append(_hex(list(w.joints()) + list(w.joint_velocities()) + list(np.ravel(w.arm_poses())) +
                        list(np.ravel(w.poses()))))
    return hashlib.sha256(json.dumps(rec).encode()).hexdigest(), w


def _servo_mode():
    """'explicit' (0.6.11 servo, or LEGOPHYS_SERVO_EXPLICIT=1 on >= 0.6.12) or 'implicit' (0.6.12 default, or
    LEGOPHYS_SERVO_IMPLICIT=1 on servo-main builds). A: SERVO_EXPLICIT reproduces 0.6.11 byte-for-byte."""
    import legophys
    if os.environ.get("LEGOPHYS_SERVO_EXPLICIT") == "1":
        return "explicit"
    if os.environ.get("LEGOPHYS_SERVO_IMPLICIT") == "1":
        return "implicit"
    v = tuple(int(x) for x in legophys.__version__.split(".")[:3])
    return "implicit" if v >= (0, 6, 12) else "explicit"


def arm_identity(name, with_brick):
    """Bit-identity of an arm trajectory against the golden for this servo mode:
    fasttests/golden/<name>.txt (explicit servo, 0.6.6-0.6.11) or golden/<name>__implicit.txt (0.6.12 implicit
    servo default). Any change is a FAIL until a deliberate golden update is reviewed."""
    import hashlib as _h  # noqa: F401
    h, w = arm_trace(with_brick)
    mode = _servo_mode()
    # Coordinator: LEGOPHYS_PROFILE=exact has its own golden (the stick/exact path legitimately changes non-arm
    # islands); the stock golden is unchanged. Selected from the engine's resolved config, not the environment.
    import legophys as _lp
    exact = "profile=exact" in getattr(_lp, "CONFIG", "")
    path = os.path.join(GOLDEN, name + ("" if mode == "explicit" else "__implicit") + ("__exact" if exact else "") + ".txt")
    want = open(path).read().split()[0] if os.path.exists(path) else None
    if os.environ.get("FASTTESTS_WRITE_GOLDEN") == "1":
        os.makedirs(GOLDEN, exist_ok=True)
        open(path, "w").write(h + "\n")
        want = h
    det = {"hash": h, "golden": want, "joints": list(w.joints())}
    if with_brick:
        det["brick_drift_mm"] = float(np.linalg.norm(np.asarray(w.poses()[0][:3]) - [0.24, -0.1, w.poses()[0][2]]) * 1e3)
    return result(h == want, 0.0 if h == want else 1.0, 0.5, "0 = bit-identical to golden", **det)


import hashlib  # noqa: E402

# ---------------------------------------------------------------- grasp (catalog brick, compiled SO-101)
# Fixtures captured (grasp_capture.py) from the perf/arm helper's harness helper/physics-stress-perf/grasp
# grasp_stress.py @d5b54ec: from_compiled (xml, description), the brick, and the control() goal schedule
# [q0 settle, approach, descend, close (gripper -0.1745 = max squeeze), settle 0.5 s, lift 6 cm / 2 s, hold 1 s].
GRASP_MU = 1.0   # jaw geom friction 1 (MJCF collision_gripper); pair = max(jaw, brick 0.5) = 1


def _rel_t(f, b):
    """Translation of pose b in the frame of pose f (x,y,z,qw,qx,qy,qz)."""
    return quat_rot(f[3:]).T @ (np.asarray(b[:3]) - np.asarray(f[:3]))


_GRASP_CACHE = {}


def _grasp_replay(fx_name, extra=(), ramp_lift_s=None):
    key = (fx_name, json.dumps(list(extra)), ramp_lift_s)
    if key in _GRASP_CACHE:
        return _GRASP_CACHE[key]
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", fx_name)))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    p = fx["parts"][0]
    tgt = w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
    names = ["q0", "approach", "descend", "close", "settle", "lift", "hold"]
    sched = [(g, t, names[i] if i < len(names) else "extra%d" % i) for i, (g, t) in enumerate(fx["schedule"])]
    if ramp_lift_s:
        # Slow-lift control: the lift goal is a smoothstep ramp from the settle goal over ramp_lift_s
        # (goal updated every 10 ticks), instead of a step that the servos chase at ~3 g.
        i = names.index("lift")
        g0, g1 = np.asarray(sched[i - 1][0], float), np.asarray(sched[i][0], float)
        n = int(round(ramp_lift_s / w.dt)) // 10
        ramp = [(list(g0 + (g1 - g0) * (3 * s * s - 2 * s ** 3)), 10, "lift") for s in (np.arange(1, n + 1) / n)]
        sched = sched[:i] + ramp + [(list(g1), 2000, "lift")] + sched[i + 1:]
    sched += [(list(g), int(t), nm) for g, t, nm in extra]
    rec = {"t": [], "phase": [], "link4": [], "brick": [], "depth": 0.0, "loads": {}}
    for g, ticks, nm in sched:
        w.control(list(map(float, g)))
        every = 10 if nm in ("settle", "lift", "hold") or nm.startswith("open") else ticks
        k = 0
        while k < ticks:
            n = min(every, ticks - k)
            w.step(n); k += n
            rec["depth"] = max(rec["depth"], float(w.arm_depth()))
            if nm in ("settle", "lift", "hold") or nm.startswith("open"):
                rec["t"].append(w.time); rec["phase"].append(nm)
                rec["link4"].append(list(w.arm_poses()[4])); rec["brick"].append(list(w.poses()[tgt - 1]))
        rec["loads"][nm] = list(w.jaw_loads(tgt))
    rec["mass"] = float(w.body_mass_properties()[tgt - 1]["mass_kg"])
    rec["z_table_rest"] = p["xyz"][2]
    _GRASP_CACHE[key] = rec
    return rec


def _grasp_slip(rec, phases):
    anchor, worst, when = None, 0.0, None
    for t, ph, f, b in zip(rec["t"], rec["phase"], rec["link4"], rec["brick"]):
        r = _rel_t(f, b)
        anchor = r if anchor is None else anchor
        if ph in phases:
            d = float(np.linalg.norm(r - anchor))
            if d > worst:
                worst, when = d, (round(t, 4), ph)
    return worst, when


def _lift_accel(rec):
    z = np.array([b[2] for b, ph in zip(rec["brick"], rec["phase"]) if ph == "lift"])
    t = np.array([t for t, ph in zip(rec["t"], rec["phase"]) if ph == "lift"])
    a = np.gradient(np.gradient(z, t), t)
    return float(np.abs(a).max())


def _grasp_hold_scene(fx_name, ramp_lift_s=None, mujoco_ref_mm=None):
    def fn():
        rec = _grasp_replay(fx_name, ramp_lift_s=ramp_lift_s)
        n = min(rec["loads"]["lift"])
        a = _lift_accel(rec)
        need = rec["mass"] * (G + a)
        margin = 2 * GRASP_MU * n / need
        slip, when = _grasp_slip(rec, ("settle", "lift"))       # to the end of the lift; hold creep separate
        lim = max(0.1, 2 * mujoco_ref_mm) if mujoco_ref_mm else 0.1
        lift = (rec["brick"][-1][2] - rec["z_table_rest"]) * 1e3
        ok = margin >= 1.5 and slip * 1e3 <= lim
        return result(ok, slip * 1e3, lim, "mm brick slip in the jaw (link-4) frame to the end of the lift "
                      + ("(limit max(0.1, 2 x MuJoCo-held lift slip))" if mujoco_ref_mm else "(analytic friction-cone limit 0.1 mm)"),
                      margin=margin, jaw_N_min=n, cone_ok=bool(margin >= 1.5),
                      jaw_loads_lift=rec["loads"]["lift"], lift_accel_max_m_s2=a, need_N=need, worst_at=when,
                      lift_mm=lift, hold_slip_mm=_grasp_slip_hold(rec) * 1e3, mujoco_lift_slip_mm=mujoco_ref_mm)
    fn.__doc__ = (f"ANALYTIC friction hold. Compiled SO-101 pinches a catalog 3003 ({fx_name}; perf/arm helper's "
                  "harness), lifts 6 cm in 2 s and holds 1 s. With jaw normal force N per jaw (jaw_loads), mu = 1 "
                  "and peak lift acceleration a, a rigid grip holds iff 2 mu N >= m (g + a); margin ~5000x here, so "
                  "the brick must not move in the jaw frame. Gate: margin >= 1.5 and slip <= 0.1 mm (coupled.rs "
                  "strict slip limit). Perf helper: af166cc slips 0.26-1.36 mm during the lift.")
    return fn


def _grasp_slip_hold(rec):
    anchor, worst = None, 0.0
    for ph, f, b in zip(rec["phase"], rec["link4"], rec["brick"]):
        if ph != "hold":
            continue
        r = _rel_t(f, b)
        anchor = r if anchor is None else anchor
        worst = max(worst, float(np.linalg.norm(r - anchor)))
    return worst


for _fx in ("grasp_3003_0p2_0p05.json", "grasp_3003_0p18_0p05.json"):
    _n = _fx[len("grasp_"):-5]
    _f = _grasp_hold_scene(_fx)
    _f.__doc__ += (
        " Limit = 0.1 mm, the ANALYTIC friction-cone bound (coordinator, jaw-land): two opposing jaw faces with "
        "normal loads N1, N2 and friction mu hold the brick without sliding iff the required tangential force "
        "m (g + a) <= mu (N1 + N2) (the inertial moment of a centred 1.4 g brick is negligible); inside the cone a "
        "rigid Coulomb grip slides by exactly 0, so the gate allows only the 0.1 mm strict slip floor and gates the "
        "cone condition itself (margin >= 1.5, reported with jaw loads, lift acceleration and required force). "
        "The former limit max(0.1, 2 x MuJoCo lift slip 0.1016 / 0.1043 mm) came from MuJoCo with the MJCF jaw "
        "primitives; with the real jaw hulls (robot file default) MuJoCo is not a usable reference: "
        "mj_grasp_hull_ref.py (hulls as convex mesh geoms, multiccd on, same contact parameters) holds the brick "
        "1.12 mm inside the jaws and lets it creep ~2.6 mm/s along the jaw face even in the static hold at ~400x "
        "cone margin (3.90 mm lift / 6.11 mm hold slip): soft-constraint compliance, not Coulomb physics, and "
        "tuning solref/solimp to hide it would be a tuned reference. Hold creep reported separately.")
    SCENES[f"grasp_{_n}_friction_hold"] = (_f, ("arm", "grasp", "analytic"))
_fn = _grasp_hold_scene("grasp_3003_0p2_0p05.json", ramp_lift_s=4.0)
_fn.__doc__ = ("CONTROL (slow lift). As grasp_3003_0p2_0p05_friction_hold, but the lift goal is a 4 s smoothstep "
               "ramp (low acceleration) instead of a step. Same analytic gate (slip <= 0.1 mm). Passing here while "
               "the step-lift scene fails = acceleration-dependent grip slip; a fix must pass both. Perf helper "
               "(linear ramps, 38 N/jaw): step 264 um, 0.5 s 85 um, 2 s 3.4 um, 8 s 0.87 um.")
SCENES["grasp_3003_0p2_0p05_friction_hold_slow_lift"] = (_fn, ("arm", "grasp", "analytic"))


@scene("grasp_3003_0p2_0p05_no_jaw_penetration", ["arm", "grasp", "invariant"])
def _():
    """INVARIANT. Same grasp as grasp_3003_0p2_0p05_friction_hold: max arm_depth over the whole sequence
    (approach, close at max squeeze, lift, hold) <= 0.05 mm (coupled.rs strict arm-depth limit)."""
    rec = _grasp_replay("grasp_3003_0p2_0p05.json")
    return result(rec["depth"] * 1e3 <= 0.05, rec["depth"] * 1e3, 0.05, "mm max arm penetration")


@scene("grasp_3003_0p2_0p05_release_drops", ["arm", "grasp", "analytic"])
def _():
    """ANALYTIC release. Same grasp, then the gripper opens (goal = the approach opening) for 1 s at the lifted
    pose: N -> 0, so friction cannot hold and the brick must fall back to the table (final z within 2 mm of its
    table rest height; it was 60 mm up)."""
    import copy
    fx = json.load(open(os.path.join(HERE, "fixtures", "grasp_3003_0p2_0p05.json")))
    g = copy.copy(fx["schedule"][-1][0]); g[5] = fx["schedule"][1][0][5]
    rec = _grasp_replay("grasp_3003_0p2_0p05.json", extra=[(g, 2000, "open")])
    dz = (rec["brick"][-1][2] - rec["z_table_rest"]) * 1e3
    return result(abs(dz) <= 2.0, abs(dz), 2.0, "mm |final brick z - table rest z| after opening",
                  jaw_loads_open=rec["loads"].get("open"))


def _servo_step_scene(start_name):
    def fn():
        import legophys
        ref = json.load(open(os.path.join(HERE, "fixtures", "servo_step_mujoco_ref.json")))
        # Pinned to the MJCF-jaw compile (coordinator): the MuJoCo reference was computed with the MJCF's jaw
        # primitives, and in the descend run the jaws meet the table, so legophys must collide with the SAME jaw
        # geometry for q(t) to be comparable. This scene tests servo dynamics, not jaw contact; the default robot
        # file's real jaw hulls (jaw_hulls_so101.json) are exercised by the grasp/stack/pick scenes.
        # grasp_3003_0p2_0p05_mjcf_jaws.json = the grasp fixture as captured before the hull landing.
        fx = json.load(open(os.path.join(HERE, "fixtures", "grasp_3003_0p2_0p05_mjcf_jaws.json")))
        assert ref["fixture"] == "grasp_3003_0p2_0p05_mjcf_jaws.json", ref["fixture"]
        rows, worst, worst_final = [], 0.0, 0.0
        for r in ref["runs"]:
            if r["start"] != start_name:
                continue
            w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
            w.control(r["start_q"])
            w.step(int(round(2.0 / w.dt)))          # settle at the start goal (MuJoCo starts exactly there)
            settle_err = float(np.abs(np.asarray(w.joints()) - r["start_q"]).max())
            w.control(r["goal"])
            e = 0.0
            for k, qm in enumerate(r["q"][1:]):
                w.step(r["every_ticks"])
                e = max(e, float(np.abs(np.asarray(w.joints()) - qm).max()))
            ef = float(np.abs(np.asarray(w.joints()) - r["q"][-1]).max())
            worst, worst_final = max(worst, e), max(worst_final, ef)
            rows.append(dict(joint=r["joint"], max_err_rad=round(e, 4), final_err_rad=round(ef, 4),
                             settle_err_rad=round(settle_err, 5), lp_final=np.round(w.joints(), 4).tolist(),
                             mj_final=np.round(r["q"][-1], 4).tolist()))
        # Static-friction band (coordinator): a P-servo with dry friction f stops anywhere with |goal - q| <= f/kp
        # (the dead zone, 2.3 mrad, lies inside it), and legophys and MuJoCo resolve dry friction differently, so at
        # rest two correct solvers may differ by up to 2 f/kp (18.6 mrad for the measured STS3215). Gate the final
        # (rest) error against that; the transient max is reported.
        sv = ref.get("servo") or {}
        band = sv["frictionloss"] / sv["kp"] if sv.get("kp") else 0.0
        limit = 2 * band if band > 0 else 0.02
        return result(worst_final <= limit, worst_final, limit,
                      "rad final |q_legophys - q_MuJoCo| after 0.5 s, 6 joint steps (gate 2 x frictionloss/kp)",
                      worst_transient_rad=worst, friction_band_rad=band, runs=rows)
    fn.__doc__ = (f"MuJoCo-referenced SERVO STEP RESPONSE from the '{start_name}' pose of the grasp fixture (same "
                  "SO-101 MJCF, measured STS3215 servo). Each joint's goal steps +0.2 rad after a 2 s settle; "
                  "legophys q(t) vs MuJoCo q(t) (fixtures/servo_step_mujoco_ref.json, servo_step_ref.py: MuJoCo's "
                  "position actuator with the firmware slew + dead zone fed through ctrl). Gate: final error <= "
                  "2 x frictionloss/kp (each solver rests anywhere inside its +-f/kp static-friction band). History: "
                  "first run (af166cc) 0.14-0.49 rad with the Menagerie servo (kp 998).")
    return fn


for _s in ("q0", "approach", "descend"):
    SCENES[f"servo_step_response_{_s}"] = (_servo_step_scene(_s), ("arm", "servo", "mujoco"))
AUTHORITY_SERVO = "mujoco-held (MJCF actuator semantics; MuJoCo is a trusted servo/arm-dynamics oracle)"


def _pinch_scene(interference_m, use_static):
    def fn():
        """(doc set below)"""
        plate_h = (0.002, 0.008, 0.008)          # 4 x 16 x 16 mm ABS plate, 1.08 g
        wall_h = (0.005, 0.02, 0.02)
        cz = TABLE_Z + 0.02
        xw = plate_h[0] + wall_h[0] - interference_m
        sc = Scene()
        sc.add(box("pinch_plate", list(plate_h)), [0.0, 0.0, cz])
        w = sc.build()
        mode = "static"
        if use_static:
            if not hasattr(w, "add_static_box"):
                return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.05, "unit": "SKIP",
                        "details": {"note": "needs World.add_static_box"}}
            for s in (1, -1):
                w.add_static_box([s * xw, 0.0, cz], list(wall_h), [1.0, 0, 0, 0])
        else:
            mode = "frozen (1000x-dense walls on the table)"
            sc = Scene()
            sc.add(box("pinch_plate", list(plate_h)), [0.0, 0.0, cz])
            for s in (1, -1):
                sc.add(box("pinch_wall", list(wall_h), density=ABS_DENSITY_ * 1000), [s * xw, 0.0, cz])
            w = sc.build()
        z0 = float(w.poses()[0][2])
        worst, ov = 0.0, 0.0
        for _k in range(20):
            w.step(50)
            worst = max(worst, abs(float(w.poses()[0][2]) - z0))
            ov = max(ov, max_overlap(w))
        drop = worst * 1e3
        return result(drop <= 0.05 and ov * 1e3 <= 0.1, drop, 0.05, "mm max plate drop in 2 s (pinch must hold)",
                      max_overlap_mm=ov * 1e3, walls=mode, interference_mm=interference_m * 1e3,
                      plate_mass_g=float(w.body_mass_properties()[0]["mass_kg"]) * 1e3)
    return fn


for _i, _tag in ((1e-5, "10um"), (5e-5, "50um")):
    for _st in (True, False):
        _nm = f"pinch_hold_plate_{_tag}_{'static' if _st else 'frozen'}"
        _f = _pinch_scene(_i, _st)
        _f.__doc__ = (f"ANALYTIC pinch hold (robustness helper's s1_pinch_hold_probe, squeeze-ratchet 9be0ed6, as a "
                      f"world scene). A 1.08 g plate (4 x 16 x 16 mm) is pinched between two "
                      f"{'static boxes (add_static_box)' if _st else 'frozen walls (1000x-dense boxes on the table)'} "
                      f"with {_i * 1e3:.2f} mm interference per side, 20 mm above the table, no other support. Any "
                      f"squeeze N >= m g / (2 mu) holds it; the interference must keep one (bounded warm carry), so "
                      f"the plate must not slide. Gate: drop <= 0.05 mm in 2 s and overlap <= 0.1 mm. Rapier "
                      f"(fixed walls, Simplified and Coulomb) holds: drop 0.0001 / 0.0006 mm at 10 / 50 um, falls 12 mm "
                      f"at 0 um. Legophys 0.6.9 / af166cc / static-box: falls 12 mm onto the table (FAIL).")
        SCENES[_nm] = (_f, ("pinch", "analytic", "rapier", "static_box" if _st else "frozen"))


@scene("pinch_zero_interference_plate_falls", ["pinch", "analytic", "control"])
def _():
    """CONTROL for pinch_hold_*: same plate and frozen walls with ZERO interference (touching, no squeeze): no
    normal force, so friction cannot hold it and it must fall to the table (drop >= 11 mm in 2 s; 12 mm = table).
    Rapier: 12.0 mm. Guards against a 'fix' that holds by sticking rather than by squeeze + friction."""
    plate_h, wall_h = (0.002, 0.008, 0.008), (0.005, 0.02, 0.02)
    cz = TABLE_Z + 0.02
    sc = Scene()
    sc.add(box("pinch_plate", list(plate_h)), [0.0, 0.0, cz])
    for s in (1, -1):
        sc.add(box("pinch_wall", list(wall_h), density=ABS_DENSITY_ * 1000), [s * (plate_h[0] + wall_h[0] + 5e-6), 0.0, cz])
    w = sc.build()
    z0 = float(w.poses()[0][2])
    w.step(1000)
    drop = (z0 - float(w.poses()[0][2])) * 1e3
    return result(drop >= 11.0, drop, 11.0, "mm plate drop in 2 s (must fall: no squeeze)")


def _link_manifest(name, geoms, friction=1.0):
    """Kinematic jaw link for the Rapier oracle: description geoms (link frame) -> manifest shapes.
    box: size = half extents; mesh: convex hull of its vertices; sphere/capsule: convex hull of samples."""
    shapes = []
    for g in geoms:
        k, s, pose = g["kind"], g["size"], g["pose"]
        if k == "box":
            shapes.append({"kind": "box", "pose": pose, "half_extents_m": list(s)})
            continue
        if k == "mesh":
            v = np.asarray(g["vertices"], float).reshape(-1, 3)
        elif k == "sphere":
            shapes.append({"kind": "sphere", "pose": pose, "radius_m": s[0]})
            continue
        elif k == "capsule":
            shapes.append({"kind": "capsule", "pose": pose, "radius_m": s[0], "half_length_m": s[1]})
            continue
        else:
            continue
        R = quat_rot(pose["quat"])
        shapes.append({"kind": "convex_hull", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                       "vertices_m": (v @ R.T + np.asarray(pose["xyz"])).tolist()})
    return {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": name,
            "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
            "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                      "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
            "inertial": {"mass_kg": 1.0, "center_of_mass_m": [0, 0, 0], "principal_axes_wxyz": [1.0, 0, 0, 0],
                         "diagonal_kg_m2": [1e-3, 1e-3, 1e-3], "model": "analytic"},
            "material": {"density_kg_m3": 1000.0, "friction": friction, "measured": False},
            "shapes": shapes, "provenance": {"fasttests": name}}


@scene("grasp_3003_0p2_0p05_rapier_jaw_on_brick", ["arm", "grasp", "rapier"])
def _():
    """RAPIER jaw-on-brick (no arm articulation). Replays the grasp_3003_0p2_0p05 step-lift on legophys, records
    the gripper (link 4) and moving-jaw (link 5) poses every tick from the close on, and drives those links as
    position-based kinematic bodies (compiled collision geoms: boxes, mesh hulls, exact tip spheres/capsule) in
    Lego-scale Rapier (Coulomb, dt 0.5 ms) with the 3003 dynamic. A kinematic jaw cannot apply the servo's 38 N,
    so the squeeze is modelled as a stiff interference: the moving jaw is shifted SQUEEZE toward the brick.
    Rapier slip vs squeeze (af166cc jaw path): 20 um no grasp, 50 um 0.61 mm, 100 um 0.25 mm, 300 um 0.062 mm
    (friction-limited until stiff), so 300 um is the reference. Gate: legophys slip <= max(0.1 mm, 2 x Rapier).
    af166cc: legophys 0.264 mm vs Rapier 0.062 mm -> FAIL; jaws do not move relative to each other (0 mm) and
    the brick rotates only 0.135 deg in the jaw frame."""
    return _jaw_on_brick(3e-4)


def _jaw_on_brick(SQUEEZE_M):
    """Shared body of grasp_3003_0p2_0p05_rapier_jaw_on_brick (SQUEEZE_M = moving-jaw interference, m)."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", "grasp_3003_0p2_0p05.json")))
    desc = json.loads(fx["compiled"]["description"])
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    p = fx["parts"][0]
    tgt = w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
    names = ["q0", "approach", "descend", "close", "settle", "lift", "hold"]
    path4, path5, link4, brick, phase = [], [], [], [], []
    b0 = None
    for i, (g, ticks) in enumerate(fx["schedule"]):
        nm = names[i]
        w.control(list(map(float, g)))
        if i < 3:
            w.step(ticks)
            continue
        if b0 is None:
            b0 = list(w.poses()[tgt - 1])
        for k in range(ticks):
            w.step(1)
            a = w.arm_poses()
            path4.append(list(a[4])); path5.append(list(a[5]))
            if nm == "close" and k == ticks - 1:
                b_close = list(w.poses()[tgt - 1])
            if k % 10 == 9 and nm != "close":
                link4.append(list(a[4])); brick.append(list(w.poses()[tgt - 1])); phase.append(nm)
    lp = _grasp_slip({"t": list(range(len(phase))), "phase": phase, "link4": link4, "brick": brick},
                     ("settle", "lift", "hold"))[0]
    # A kinematic jaw at legophys's exact pose leaves ~1 um interference: below Rapier's allowed linear error, so
    # no squeeze. Model the servo squeeze as a stiff interference: shift the moving jaw 20 um toward the brick
    # (constant, in its own frame, along pad -> brick centre at the end of the close).
    n_close = fx["schedule"][3][1]
    f5, bc = path5[n_close - 1], b_close
    pads = [np.asarray(g["pose"]["xyz"]) for g in desc["links"][5] if g["kind"] == "sphere"]
    if not pads:
        # Real jaw hulls (robot/apply_jaw_hulls.py; no MJCF tip spheres): the moving jaw's collision is the CoACD
        # decomposition of its cropped TIP region (jaw_hulls_so101.json), so the centroid of those hull vertices is
        # the gripping tip. Only the squeeze DIRECTION (pad -> brick centre, horizontal) is taken from it.
        pads = [np.mean(np.asarray(g["vertices"], float), axis=0) for g in desc["links"][5] if g["kind"] == "mesh" and g.get("vertices")]
    pad = np.mean(pads, axis=0)
    R5 = quat_rot(f5[3:])
    d_world = np.asarray(bc[:3]) - (R5 @ pad + np.asarray(f5[:3]))
    d_world[2] = 0.0
    d_world /= np.linalg.norm(d_world)
    d_local = R5.T @ d_world * SQUEEZE_M
    path5 = [list(np.asarray(q[:3]) + quat_rot(q[3:]) @ d_local) + list(q[3:]) for q in path5]
    sc = Scene()
    sc.add(p["manifest"], b0[:3], b0[3:])
    sc.add(_link_manifest("gripper", desc["links"][4]), path4[0][:3], path4[0][3:])
    sc.add(_link_manifest("moving_jaw", desc["links"][5]), path5[0][:3], path5[0][3:])
    det = {"legophys_slip_mm": lp * 1e3}
    try:
        fr = oracles.rapier_run(sc, len(path4), fixed=(), dt=w.dt, record_every=10, kinematic={1: path4, 2: path5},
                                extra={"friction_model": "coulomb"})
        n_close = fx["schedule"][3][1]
        R = [(f["bodies"][1], f["bodies"][0]) for f in fr if f["tick"] > n_close]
        anchor, rs = None, 0.0
        for f4, bb in R:
            r = _rel_t(f4[:7], bb[:7])
            anchor = r if anchor is None else anchor
            rs = max(rs, float(np.linalg.norm(r - anchor)))
        lift_r = (fr[-1]["bodies"][0][2] - b0[2]) * 1e3
        det.update(rapier_slip_mm=rs * 1e3, rapier_lift_mm=lift_r, legophys_lift_mm=(brick[-1][2] - b0[2]) * 1e3)
        limit = max(0.1, 2 * rs * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:300]
        limit = 0.1
    return result(lp * 1e3 <= limit, lp * 1e3, limit, "mm legophys brick slip in jaw frame (limit max(0.1, 2x Rapier))",
                  **det)


def _s14_launch_scene(fname, ref):
    def fn():
        st = json.load(open(os.path.join(HERE, "states", fname)))
        sc = Scene()
        for b in st["bodies"]:
            p = b["pose_xyz_wxyz"]
            sc.add(b["manifest"], p[:3], p[3:])
        w = sc.build()
        w.set_velocities([b["vel"] for b in st["bodies"]])
        vm, who = 0.0, None
        for _k in range(100):
            w.step(5)
            v = np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1)
            if v.max() > vm:
                vm, who = float(v.max()), st["bodies"][int(v.argmax())]["name"]
        return result(vm < 1.0, vm, 1.0, "m/s max body speed in 1 s (no squeeze launch)", fastest=who,
                      max_overlap_mm=max_overlap(w) * 1e3)
    fn.__doc__ = ("STRESS (s14 squeeze launch, robustness helper's outputs/physics-stress-robust/s14-squeeze-launch/"
                  f"{fname.replace('_launch.json', '.bin')}): s14 3070bp0s wedge (frozen env + 3070bp0s + 0904 + 3001p03), "
                  "rebuilt COLD from the snapshot's poses + velocities (portable; warm impulses dropped), 1 s. Gate: no "
                  f"body faster than 1 m/s (gravity alone gives < 0.01 m/s here). {ref}")
    return fn


SCENES["s14_squeeze_launch_early"] = (_s14_launch_scene(
    "s14_early_launch.json", "Rapier-Coulomb 0.21 m/s. 0.6.9 0.004 m/s PASS; 0.6.11 release 4.04 m/s FAIL "
    "(3070bp0s launched; REGRESSION vs 0.6.9; warm restore 5.9 m/s)."), ("stress", "squeeze", "ejection", "rapier"))
SCENES["s14_squeeze_launch_t566"] = (_s14_launch_scene(
    "s14_t566_launch.json", "REPORT: the t566 snapshot is already mid-launch (Rapier-Coulomb also 17.9 m/s); "
    "0.6.9 and 0.6.11 17.8 m/s."), ("stress", "squeeze", "ejection", "report_only"))


@scene("push_pile_v4_0001_horizontal_speed_bound", ["arm", "push", "analytic", "slow", "report_only"])
def _():
    """ANALYTIC push bound (perf/arm helper's push_pile.py, servo-main a868e35; fixture captured with
    grasp_capture.py). 30 parts of piles-rust-v4-064f3f2/pile_0001 at final poses + (0.23, 0.01), settle 1 s;
    the closed gripper then sweeps 8 mm above the table through the pile centre at 20 mm/s (joint goals between
    IK waypoints every 5 mm), and retracts. With restitution 0 and an effectively infinite-mass pusher, a struck
    body's HORIZONTAL speed is bounded by the pusher's contact speed (no amplification through e=0 chains).
    Gate: max horizontal part speed after the settle <= 0.1 m/s (5x the 20 mm/s sweep; vertical excluded: parts
    pushed off the stack fall freely). Perf helper (servo-implicit build, every tick): body 16 at 0.53 m/s
    horizontal on the table. Here (every 5 ticks): 0.6.9 0.46 m/s, 0.6.11 0.43 m/s, servo-implicit 0.38 m/s -> FAIL
    on all. B owns the fix. ~22 s."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s.json")))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
    vmax, who, when = 0.0, None, None
    for i, (g, ticks) in enumerate(fx["schedule"]):
        w.control(list(map(float, g)))
        if i == 0:
            w.step(ticks)
            continue
        for _k in range(0, ticks, 5):
            w.step(min(5, ticks - _k))
            v = np.asarray(w.velocities())[ids, :2]
            s = np.linalg.norm(v, axis=1)
            if s.max() > vmax:
                vmax, who, when = float(s.max()), fx["parts"][int(s.argmax())]["manifest"]["part_id"], round(w.time, 3)
    return result(vmax <= 0.1, vmax, 0.1, "m/s max horizontal part speed during the push (bound 5x sweep speed)",
                  fastest=who, at_s=when, arm_depth_mm=float(w.arm_depth()) * 1e3,
                  deepest_overlap_mm=max_overlap(w) * 1e3)


@scene("push_pile_v4_0001_ramp_energy_bound", ["arm", "push", "analytic", "slow", "report_only"])
def _():
    """ANALYTIC push bound at a REAL 20 mm/s sweep (A, helper/physics-a/push-interp 202eac1: joint goals ramped
    linearly between the 5 mm IK waypoints; fixture push_pile_v4_0001_20mm_s_ramp.json). Replaces the retired
    step-goal scene push_pile_v4_0001_horizontal_speed_bound, whose servo jumped each waypoint at ~0.3 m/s.
    ENERGY BOUND (coordinator: the flat 0.1 m/s bound is invalid for bodies that fall freely after being pushed off
    their seat): with restitution 0 and an effectively infinite-mass pusher at v_p = 20 mm/s, contact can give a
    part at most ~5 v_p = 0.1 m/s; any speed beyond that must come from gravitational potential energy released
    since it was last that high. So for every part and sample (true COM, velocities() = COM velocity + world spin):
        KE_trans + KE_rot <= 1/2 m (0.1 m/s)^2 + m g (z_COM,max - z_COM),   z_COM,max = highest COM z since the settle.
    (Coordinator fix after A's energy balance energy-b26.md: the first version used the body ORIGIN z and |v|.)
    A part that speeds up without dropping (pumped by contacts) violates it; a free tumble off the stack does not.
    Metric = max over parts/samples of |v| / bound (PASS iff <= 1). The old flat horizontal metric is reported.
    A: ramp scene 0.179 m/s flat on 0.6.13 and gjk-dup-0615, the peak being a 6213 sliding off its seat and
    tumbling under gravity with no arm contact."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
    ramp = fx["ramp"]
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
    names = [p["manifest"]["part_id"] for p in fx["parts"]]
    hmax, hwho, hwhen = 0.0, None, None
    ratio, rwho, rwhen, rdet = 0.0, None, None, {}
    zmax = None; prev = None
    from lp_scene import quat_rot
    mps = w.body_mass_properties()
    M = np.array([mps[j]["mass_kg"] for j in ids]); CL = np.array([mps[j]["center_of_mass_m"] for j in ids])
    IB = [np.array(mps[j]["tensor_kg_m2"]) for j in ids]

    def com_z(P):
        return np.array([P[n, 2] + (np.asarray(quat_rot(P[n, 3:7])) @ CL[k])[2] for k, n in enumerate(ids)])

    def ke(P, V):   # velocities() = COM velocity + world-frame spin (A's energy-b26 finite-difference check)
        out = np.empty(len(ids))
        for k, n in enumerate(ids):
            R = np.asarray(quat_rot(P[n, 3:7])); v = V[n, :3]; om = V[n, 3:]
            out[k] = 0.5 * M[k] * v @ v + 0.5 * om @ (R @ IB[k] @ R.T) @ om
        return out
    for i, (g, ticks) in enumerate(fx["schedule"]):
        g = np.asarray(g, float)
        if i == 0:
            w.control(list(map(float, g))); w.step(ticks); prev = g
            zmax = com_z(np.asarray(w.poses()))
            continue
        ramped = i >= ramp["from_segment"]
        for k in range(1, ticks + 1):
            if ramped and k <= ramp["ticks"]:
                w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
            elif k == 1 or (ramped and k == ramp["ticks"] + 1):
                w.control(list(map(float, g)))
            w.step(1)
            if k % 5 == 0 or k == ticks:
                P = np.asarray(w.poses()); Va = np.asarray(w.velocities())
                z = com_z(P); zmax = np.maximum(zmax, z)
                h = np.linalg.norm(Va[ids, :2], axis=1)
                E = ke(P, Va)
                budget = 0.5 * M * 0.1 ** 2 + M * G * np.maximum(0.0, zmax - z)
                r = E / budget
                if h.max() > hmax:
                    hmax, hwho, hwhen = float(h.max()), names[int(h.argmax())], round(w.time, 3)
                if r.max() > ratio:
                    j = int(r.argmax()); ratio, rwho, rwhen = float(r[j]), names[j], round(w.time, 3)
                    rdet = {"KE_uJ": float(E[j] * 1e6), "budget_uJ": float(budget[j] * 1e6),
                            "com_drop_mm": float((zmax[j] - z[j]) * 1e3)}
        prev = g
    return result(ratio <= 1.0, ratio, 1.0, "max KE_total / (1/2 m 0.1^2 + m g COM-drop) over parts (energy bound; 20 mm/s ramped push)",
                  worst=rwho, at_s=rwhen, **rdet, flat_horizontal_max_m_s=hmax, flat_fastest=hwho, flat_at_s=hwhen,
                  arm_depth_mm=float(w.arm_depth()) * 1e3, deepest_overlap_mm=max_overlap(w) * 1e3)


@scene("push_pile_v4_0001_ramp_work_energy", ["arm", "push", "analytic", "slow"])
def _():
    """WORK-ENERGY push gate (coordinator; push_work_energy.py): on the ramped 20 mm/s push, in windows around the
    KE peaks, (1) Delta(KE + PE) of the whole pile <= arm work on the pile, and (2) static bodies (table / rim / fixed
    env) do net work <= 0 on every part, (3) no positive W_proj on a part with no moving partner; tolerances are fp
    summation bounds inside push_work_energy.py (metric = worst excess over its bound, limit 0). Exact impulse-ledger checks, no tuned speed constants.
    Supersedes push_pile_v4_0001_ramp_energy_bound (now REPORT). ~2 min (two replays)."""
    import push_work_energy as pwe
    ok, metric, det = pwe.gate(os.path.join(HERE, "fixtures", "push_pile_v4_0001_20mm_s_ramp.json"))
    return result(ok, metric * 1e6, getattr(pwe, "TOL", 0.0) * 1e6,
                  "uJ worst excess over fp bound (system vs arm work, static work, W_proj; limit 0) per window", **det)


@scene("stack_place_3003_on_3003", ["arm", "place", "stack"])
def _():
    """STACK-PLACE (perf/arm helper's grasp_stress.py --stack --place-correct, servo-main 26aa49d: waypointed
    descent that STOPS on held-support contact, like a real controller; captured fixture - the stop point is baked
    into the goal schedule from the servo-implicit build). Grasp a 3003 at (0.2, 0.05), lift 60 mm, transport
    -60 mm in y at 100 mm/s over a second 3003 at (0.2, -0.01), place-correct, descend, open, retract, wait.
    No clutch is modelled (Matt's decision), so nothing is gated on hold. Gate: support 3003 displacement <= 0.1 mm
    (= max(0.1, 2 x MuJoCo 0.0014-0.0071 mm), perf helper's mj_stack_ref.py on the exact held-brick path) AND the top
    3003 rests on it: rel z within 0.5 mm of 9.6 (seated) or 11.2 (resting on the studs, same in both engines),
    xy offset <= 0.3 mm (stud lead-in), tilt <= 1 deg. Perf helper: A 0.042, servo-main 0.044 mm.
    STOP DETECTOR (arm-pile-unify, coordinator-approved): "contact" = a held<->support solver row with gap <= 10 um
    (w.contacts()), not an overlapping pair (current_contacts()). Both mean the same physical event - the first
    load-bearing touch of the held brick on the support studs. The old robot path resolved that touch by letting
    the bodies interpenetrate ~3 um, so overlap appeared at the touch. The production pile path (now used for arm
    worlds) carries the same load at a non-negative gap inside its 5 um contact band (the held 3003 sits ~2 um above
    the studs), so an overlap never appears and the scene silently ran the press path. Measured: the old build stops at
    segment 58 with current_contacts(); the unified build stops at the same segment 58 with contacts().
    MEASURED SERVO (STS3215 kp 16, fillet-servo): the placement is now strategy (a) release-then-settle, captured
    with grasp_stress --gravity-ff --descent-correct --place-release on the stud-role (fillet) manifests: closed-loop
    descent to <= 0.15 mm, open 2.5 mm above the seat, settle. The release precedes any contact, so the stop port is
    off. Gate: support <= 0.1 mm AND the top rests aligned on the support (see _stack_place)."""
    return _stack_place("stack_place_3003_release.json")


@scene("stack_place_3003_on_3003_press", ["arm", "place", "stack", "stress", "report_only"])
def _():
    """STRESS, REPORT-ONLY (coordinator): pressing is not part of sorting, and a compliant measured-servo arm under axial
    load legitimately shoves the held brick sideways (~0.9 mm along the arm's compliance axis), so this does not gate.
    Placement for scripted data is release-then-settle (stack_place_3003_on_3003). Can a GRIPPED press seat? Strategy
    (b): grasp_stress --gravity-ff --descent-correct --press-force 10
    --press-time-s 3 (stud-role manifests): z-integral press, 0.1 mm per 20 ms, until the held brick pushes the
    support down with 10 N (normal impulses from the impulse ledger / dt), limit 3 s. 10 N is ~400x a free 3003's
    weight (0.023 N) and above the servo-limited press of a real SO-101 at the wrist. Same gate as stack_place.
    History: Menagerie servo (kp 998) ~50 N press: A 0.276, servo-main 0.153 mm FAIL; capture 0.085 mm."""
    return _stack_place("stack_place_3003_press.json")


@scene("stack_place_3003_on_3003_studtag", ["arm", "place", "stack", "stud_fillet"])
def _():
    """TWIN of stack_place_3003_on_3003 with both 3003s' stud cylinders tagged "role": "stud" (converter
    catalog-stud-role / manifests-studrole-r1 semantics): exercises the rounded stud top (LDraw stud-logo4, 0.16 mm).
    Same gate. Untagged builds/engines ignore nothing: an engine without role support rejects the field (FAIL, not
    skip), so run on stud-fillet builds only."""
    return _stack_place("stack_place_3003_press.json", stop_on_contact=True, stud_tag=True)


@scene("stack_place_3003_on_3003_press_studtag", ["arm", "place", "stack", "stress", "stud_fillet"])
def _():
    """TWIN of stack_place_3003_on_3003_press with stud-tagged manifests (see stack_place_3003_on_3003_studtag)."""
    return _stack_place("stack_place_3003_press.json", stud_tag=True)


def _stud_tagged(manifest):
    """Copy of a catalog manifest with its stud cylinders tagged (3003: every cylinder is a p/stud.dat stud)."""
    m = json.loads(json.dumps(manifest))
    for s in m["shapes"]:
        if s["kind"] == "cylinder":
            s["role"] = "stud"; s["primitive"] = "source/ldraw/p/stud.dat"
    return m


def _stack_place(fx_name, stop_on_contact=False, stud_tag=False):
    """Replay a captured stack-place schedule. stop_on_contact=True ports grasp_stress.py @26aa49d run() 215-232:
    after each place-descent waypoint segment, stop if held<->support current contact gap <= 1e-5 m, command the
    measured pose (joints[:5], gripper closed), hold 0.5 s, then release (open over 1 s) and retract. The descent
    waypoints come from the --place-press capture (which never stops): segments between the pre-place 1000-tick
    pause and the 1000-tick hold before release."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", fx_name)))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    if stud_tag:
        try:
            ids = [w.add_catalog_part(json.dumps(_stud_tagged(p["manifest"])), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
        except Exception as e:   # engine without stud-role support: not a physics result
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": float("nan"), "unit": "SKIP",
                    "details": {"note": "engine rejects stud-tagged manifests (no stud_fillet support)", "error": repr(e)[:300]}}
    else:
        ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
    top, sup = ids
    s0 = np.asarray(fx["parts"][1]["xyz"])
    drift = 0.0
    sch = fx["schedule"]
    rel_idx = next(i for i in range(len(sch) - 1, 0, -1) if sch[i][0][5] < -0.17)   # last closed-gripper segment
    hold_i = rel_idx                                                                 # 1000-tick hold
    pause_i = max(i for i in range(hold_i) if sch[i][1] >= 1000)                      # pre-place pause
    stop_at = None
    # Live --place-correct (grasp_stress 26aa49d lines 207-219): re-measure err = held_xy - support_xy at the end of
    # transport_settle on THIS build and re-IK every descent/retract waypoint at the captured position shifted by
    # -(err_live - err_captured), seeds chained from the live solutions. Needs World.arm_ik (servo-main builds);
    # otherwise the captured joint goals are replayed (correction baked in from the capture build).
    calls = {c["segment"]: c for c in fx.get("ik_calls", []) if c["segment"] > pause_i}
    live_ik = hasattr(w, "arm_ik") and bool(calls) and fx.get("place_correction_mm") is not None
    # Captured with --descent-correct: the corrections are closed-loop in the capture itself (re-measured during the
    # descent); re-shifting the recorded waypoints by a transport-settle delta double-corrects and diverged the replay
    # (support push 0.40 capture vs 0.86 replay). Replay the captured goals as-is.
    if "--descent-correct" in (fx.get("source") or {}).get("args", []):
        live_ik = False
    # Captured with --gravity-ff: the schedule's goals are q* + G(q*)/kp, so re-IK'd goals get the same law.
    gravity_ff = "--gravity-ff" in (fx.get("source") or {}).get("args", [])
    delta, seed = np.zeros(2), None
    corr_live = None

    def goal_for(i, g):
        nonlocal seed
        if not (live_ik and i in calls):
            return g
        c = calls[i]
        pos = list(c["args"][0]); pos[0] -= delta[0]; pos[1] -= delta[1]
        sd = seed if seed is not None else c["args"][2]
        q = w.arm_ik(pos, c["args"][1], list(map(float, sd)), *c["args"][3:], **c["kw"])[0]
        seed = list(q[:5]) + [g[5]]
        if gravity_ff:
            G, kp = w.arm_gravity_torque(list(map(float, seed)))
            return [seed[j] + G[j] / kp for j in range(5)] + [g[5]]
        return seed

    def run(g, ticks):
        nonlocal drift
        w.control(list(map(float, g)))
        for _k in range(0, ticks, 20):
            w.step(min(20, ticks - _k))
            drift = max(drift, float(np.linalg.norm(np.asarray(w.poses()[sup][:3]) - s0)))
    for i, (g, ticks) in enumerate(sch):
        if stop_on_contact and stop_at is not None and i <= hold_i:
            continue
        if i == pause_i + 1 and live_ik:
            P_ = np.asarray(w.poses())
            corr_live = (P_[top][:2] - P_[sup][:2])
            delta = corr_live - np.asarray(fx["place_correction_mm"]) * 1e-3
        if stop_on_contact and stop_at is not None and i == hold_i + 1:
            g = list(stop_pose[:5]) + [g[5]]                                           # release at the stop pose
        elif i > pause_i:
            g = goal_for(i, g)
            if live_ik and i not in calls and seed is not None and i in (hold_i, hold_i + 1):
                g = list(seed[:5]) + [sch[i][0][5]]
        run(g, ticks)
        if stop_on_contact and stop_at is None and pause_i < i < hold_i:
            # Contact = a held<->support SOLVER row within 10 um (w.contacts(): the cached rows, positive gaps in the
            # 5 um contact band included). current_contacts() lists overlapping pairs only; with arm worlds on the
            # production pile path (arm-pile-unify) the held 3003 rests on the studs ~2 um ABOVE contact instead of
            # 3 um inside, so the overlap-only query never saw the touch and the scene silently ran the press path.
            if any({a, b} == {top + 1, sup + 1} and gap <= 1e-5 for a, b, gap in w.contacts()):
                stop_at = i
                stop_pose = list(w.joints()[:5]) + [g[5]]
                run(stop_pose, sch[hold_i][1])
    P = np.asarray(w.poses())
    final_xy = float(np.linalg.norm(P[sup][:2] - s0[:2]))     # harness metric: final support xy displacement
    Rs = quat_rot(P[sup][3:])
    rel = Rs.T @ (P[top][:3] - P[sup][:3])
    zt, zs = quat_rot(P[top][3:])[:, 2], Rs[:, 2]
    tilt = math.degrees(math.acos(min(1.0, abs(float(zt @ zs)))))     # z-axis tilt; yaw is free
    # Rests ON the support (coordinator, final): aligned over the studs (xy <= 0.3 mm, the stud lead-in; tilt <= 1 deg)
    # and either engaged (rel z 9.6) or on the stud tops (11.2), +-0.5 mm. Why both heights: a real 3003's tubes are
    # nominally tangent to / interfering with the 4 surrounding studs (OD 6.51 vs 2 x (5.657 - 2.4) = 6.514 mm) and
    # real bricks seat through ABS elastic deformation (clutch), which is deliberately not modelled. In a rigid model
    # seating needs near-perfect alignment and zero tilt, which a measured servo + gripper does not deliver (release
    # 0.77 deg, 10 N press 3.4 deg), so resting aligned on the stud tops is the rigid-model equivalent of a placement.
    # (An interim "engaged only" ruling was reversed for this reason.)
    rz = float(rel[2])
    xy = float(np.hypot(rel[0], rel[1]))
    seated = bool(min(abs(rz - 0.0096), abs(rz - 0.0112)) <= 5e-4 and xy <= 3e-4 and tilt <= 1.0)
    return result(final_xy * 1e3 <= 0.1 and seated, final_xy * 1e3, 0.1,
                  "mm final support xy displacement (grasp_stress support_drift_mm; and top seated on support)",
                  max_3d_transient_mm=drift * 1e3,
                  rel_xyz_mm=(rel * 1e3).round(3).tolist(), tilt_deg=tilt, top_seated=seated,
                  stopped_at_segment=stop_at, stop_time_s=None if stop_at is None else round(w.time, 3),
                  live_place_correct=live_ik,
                  place_correction_live_mm=None if corr_live is None else (corr_live * 1e3).round(3).tolist(),
                  place_correction_captured_mm=fx.get("place_correction_mm"))


@scene("stress_d1_repair_owner_arm_3003_19729", ["arm", "pile", "invariant", "stress"])
def _():
    """D1 vs robot repair loop (stress-robust d1-repair-owner). pile_pick_top_ramped's spawn puts 19729p06 5.6 mm
    into a 3003 (fixture parts 0 and 5, arm world, open-gripper control). The post-integration repair loop pushed
    the interlocked pair along its single deepest normal, against D1's pair-level exit, every pass: overlap held
    at 1.4-1.8 mm for 300 ticks (LEGOPHYS_D1_REPAIR_SHARED=1). Fixed: repair defers D1-interlocked pairs to D1
    -> 0 by tick 100. Gate: max cold overlap over ticks 200..300 <= 0.1 mm."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", "pile_pick_top_ramped.json")))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    for i in (0, 5):
        p = fx["parts"][i]
        w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
    w.control(list(map(float, fx["schedule"][0][0])))
    worst = 0.0
    for t in range(30):
        w.step(10)
        if t >= 19:
            worst = max([worst] + [-g for _a, _b, g in w.current_contacts()])
    return result(worst * 1e3 <= 0.1, worst * 1e3, 0.1, "mm max cold overlap, ticks 200-300")


@scene("stress_face_normal_rolling_bar_30374", ["rolling", "invariant", "stress"])
def _():
    """FN1 (stress-robust face-normal): bar 30374 (cylinder r 1.6, half-length 16 mm) in pure rolling at 50 rad/s
    on the table, LEGOPHYS_SUBSTEP_SWEEPS=136 conditions of the law scene. parry's near-zero-distance GJK normal
    for cylinder-side vs table cuboid came back 12/23/64 deg off at ticks 152/170/211 (single-point manifold),
    kicking omega_x to -0.76 rad/s and v_z to -15 mm/s. A flat table cannot produce either. Gate: max |omega_x|
    and |omega_z| over 500 ticks <= 0.01 rad/s (FN1: 1e-5; LEGOPHYS_NO_FACE_NORMAL=1: 0.92)."""
    m = json.load(open("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/"
                       "seed_00745/pieces/30374.json"))
    r = 0.0016
    sc = Scene()
    sc.add(m, [0.0, 0.016, TABLE_Z + r - 5e-6], quat_axis([1, 0, 0], -math.pi / 2))
    w = sc.build()
    w.set_velocities([[50.0 * r, 0, 0, 0, 50.0, 0]])
    worst, vz = 0.0, 0.0
    for _k in range(500):
        w.step(1)
        v = np.asarray(w.velocities())[0]
        worst = max(worst, abs(float(v[3])), abs(float(v[5])))
        vz = max(vz, abs(float(v[2])))
    return result(worst <= 0.01, worst, 0.01, "rad/s max off-axis spin of a bar rolling on a flat table",
                  max_abs_vz_mm_s=vz * 1e3)


@scene("stress_face_normal_lying_cylinder_settles", ["rolling", "invariant", "stress"])
def _():
    """FN1 must-not-regress (accept_068 cylinder_case1 in fast form): 127 as a solid cylinder (r 7.6, half 16.4 mm)
    dropped tilted from 50 mm, lies at an oblique yaw. FN1 v3 used a world tangent basis, kept ONE end and the
    cylinder rocked in a 1 s limit cycle (deep 39 um) forever. Gate: settled (path, 1e-4 m/s) over the last 2 s
    of 12 s and cold overlap <= 0.01 mm."""
    import legophys
    m = json.load(open("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v3/pieces/127.json"))
    s0 = m["shapes"][0]
    m["shapes"] = [{"kind": "cylinder", "pose": s0["pose"], "radius_m": s0["outer_radius_m"],
                    "half_length_m": s0["half_length_m"]}]
    q = [0.69, 0.69, 0.2, 0.1]; nq = math.sqrt(sum(x * x for x in q)); q = [x / nq for x in q]
    w = legophys.World.from_catalog_part(json.dumps(m), xyz=[0, 0, 0.05], wxyz=q)
    w.step(5000)
    w.configure_settlement(1.0, 1e-4)
    w.step(1000)
    s = w.settlement("path")
    deep = max([-g for *_, g in w.current_contacts()], default=0.)
    return result(bool(s["settled"]) and deep <= 1e-5, deep * 1e3, 0.01, "mm cold overlap (and settled)",
                  worst_path_m=s["worst_path_m"], settled=bool(s["settled"]))


@scene("stress_t1v_baseplate_3867_lands_flat", ["penetration", "invariant", "stress", "T1"])
def _():
    """T1v (stress-robust t1-vertices): v13 s1133 body 52 = 3867p02 baseplate (hull 40 vertices, 174 mm) alone on
    the table from its t = 6.94 s generation frame (velocity from frame differences): lands on one edge and rotates
    flat at 13 rad/s. parry's feature manifold only carries the touching edge; the far edge (3 mm up, closing
    3.7 mm/tick) had no row: 0.73 mm deep in one tick (1.64 mm in the pile). Gate: max cold overlap over 150 ticks
    <= 0.05 mm (T1v 0.014; LEGOPHYS_NO_T1_VERTICES=1: 0.73)."""
    st = json.load(open("/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/s1133/states/v13__seed_01133.json"))
    man = json.load(open(st["bodies"][51]["manifest_path"]))
    d = np.load("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26/batch_1110-1149/seed_01133/"
                "failed_attempt_s1133_0001/generation-poses.npz")
    t, P = d["time_s"], d["poses_xyzwxyz"].astype(float)
    j = int(np.argmin(abs(t - 6.94)))
    p0, pm, pp = P[j, 51], P[j - 1, 51], P[j + 1, 51]
    h = t[j + 1] - t[j - 1]
    def qmul(a, b):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
        return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
    dq = qmul(pp[3:], pm[3:] * np.array([1, -1, -1, -1])); dq = dq if dq[0] >= 0 else -dq
    ang = 2 * np.arccos(min(1.0, dq[0])); ax = dq[1:] / (np.linalg.norm(dq[1:]) + 1e-12)
    sc = Scene(); sc.add(man, p0[:3].tolist(), p0[3:].tolist())
    w = sc.build(); w.set_velocities([list((pp[:3] - pm[:3]) / h) + list(ax * ang / h)])
    worst = 0.0
    for _k in range(150):
        w.step(1)
        worst = max([worst] + [-g for *_, g in w.current_contacts()])
    return result(worst * 1e3 <= 0.05, worst * 1e3, 0.05, "mm max cold overlap of a landing baseplate")


@scene("stress_fn2_s758_hull_creep_2nd_second", ["pile", "creep", "rapier", "stress", "slow"])
def _():
    """FN2 (stress-robust fn2): s758 b740 end state, whole pile cold, 2 s. parry's near-zero GJK normal on
    hull/box face contacts is up to 9 deg off (300/901 hull, 261/6330 box manifolds > 1 deg); with t1v the
    hull body 16 creeps 3.25 mm in the 2nd second (body 31 1.79). FN2: 0.0. Gate: worst body displacement over
    ticks 500-1000 <= max(0.1 mm, 2x Rapier-Coulomb on the same state)."""
    from frozen import load_state
    st = load_state(os.path.join(HERE, "states", "b740_end_seed_00758.json"))
    sc = Scene()
    for b in st["bodies"]:
        p = list(b["pose_xyz_wxyz"]); sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    w.step(500)
    P1 = np.asarray(w.poses())[:, :3].copy()
    w.step(500)
    d = np.linalg.norm(np.asarray(w.poses())[:, :3] - P1, axis=1)
    worst, who = float(d.max()) * 1e3, int(d.argmax()) + 1
    lim, det = 0.1, {}
    try:
        fr = oracles.rapier_run(sc, 1000, fixed=(), record_every=500, extra={"friction_model": "coulomb"})
        R = np.array([f["bodies"] for f in fr], float)[:, :, :3]
        rw = float(np.linalg.norm(R[-1] - R[-2], axis=1).max()) * 1e3
        det["rapier_coulomb_worst_mm"] = rw
        lim = max(lim, 2 * rw)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(worst <= lim, worst, lim, "mm worst body displacement in the 2nd second", body=who, **det)


@scene("stress_s1264_wedge_blowup_snapshot", ["pile", "explosion", "invariant", "stress"])
def _():
    """PRODUCTION BLOW-UP (v13 seed 1264 on 0.6.12: 29/148 bodies end below z = -1 m, min -2663 m). Replay of the
    spawn plan on 0.6.12, saved at tick 6980 (stress-robust s1264save.py). Onset tick 6996/6997: 3003px0 (body 69)
    wedged in 48288p03 (body 29) with opposing rows (normals (0.14,-0.98,-0.1) / (0.6,0.8,0) / (-0.75,0.61,0.27)
    on leaf 8); the pair's normal impulse escalates x2 per tick (0.28 -> 18 N s over 7 ticks) at only 0.05-0.35 mm
    depth, body 69 spins to 1700 rad/s and launches 3001p05 at 22.7 m/s. 0.6.12 max speed 22.7 m/s; rc2 9.18;
    rc-0613 (FN2 or T1v, each alone) 0.865 = the speed carried in from the snapshot. Gate: max body speed over
    120 ticks <= 2 m/s and no body below the table."""
    import legophys
    p = "/mnt/dockyard/lego-robot-data/outputs/physics-stress-robust/s1264/tick6980_v612.snapshot"
    data = open(p, "rb").read()
    try:
        w = legophys.World.restore(data)
    except TypeError:
        w = legophys.World.restore(p)
    mx = 0.0
    for _k in range(120):
        w.step(1)
        mx = max(mx, float(np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()))
    zmin = float(np.asarray(w.poses())[:, 2].min())
    return result(mx <= 2.0 and zmin > -0.01, mx, 2.0, "m/s max body speed (and none below the table)", min_z_m=zmin)


@scene("stress_s1269_one_sided_interlock_3069_3068", ["pile", "penetration", "invariant", "stress", "D1"])
def _():
    """PRODUCTION (v13 s1269): 3069bpc0 <-> 3068bpg6 cold rebuild at 2.50 mm, held at 2.52 mm for 2 s on 0.6.12 and
    rc-0613 (Rapier worst mover 0.07 mm). The pair alone reproduces it. D1 does not fire: every row deeper than
    0.5 mm points one way (n = (0.959, 0.048, 0.279), up to 2.50 mm) and the opposing rows are shallow (0.014-0.052
    mm), so depen::interlocked() is false; per-witness projection +n / -n targets cancel. Exact exit along +n is
    ~4 mm (depth plateaus at 1.5 mm between 1 and 2 mm). Gate: pair cold depth after 500 ticks <= 0.1 mm."""
    from scenes import load_state as _ls
    st = _ls("/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/triage/"
             "headline-piles-rust-v13-0612-list26-batch_1230-1269/states/v13__seed_01269.json")
    names = [b["name"] for b in st["bodies"]]
    sc = Scene()
    for nm in ("3069bpc0", "3068bpg6"):
        b = st["bodies"][names.index(nm)]; p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    w.step(500)
    d = max([-g for a, b_, g in w.current_contacts() if {a, b_} == {1, 2}], default=0.0) * 1e3
    return result(d <= 0.1, d, 0.1, "mm pair cold depth after 1 s (one-sided deep interlock)")


@scene("stress_cc1_s1269_spin_impact_recollision", ["pile", "penetration", "tunnelling", "invariant", "stress", "CC1"])
def _():
    """PRODUCTION (v13 s1269 upstream cause): 0.6.12 state at tick 2425, 48 bodies. Plate 48288p02 (16.8 g, 0.6 m/s)
    lands off-centre on tile 3068bpg6 (0.6 g), which leaves the solve at ~205 rad/s and sweeps 2.0 mm (0.6.12: 2.55
    mm, then held as a one-sided interlock) into 3069bpc0, where the start-of-tick band built no row. Rapier from the
    same state: 137 rad/s, 0.78 mm. CC1 (redo the tick with post-solve bands when the swept box reaches a new
    neighbour): 116 rad/s, 0.078 mm. Gate: pair (3069bpc0, 3068bpg6) max depth over 40 ticks <= 0.3 mm."""
    import legophys
    s = json.load(open("/mnt/dockyard/lego-robot-data/outputs/physics-stress-robust/s1269/cc1/st2425.json"))
    w = None
    for p, q in zip(s["paths"], s["poses"]):
        t = open(p).read()
        if w is None:
            w = legophys.World.from_catalog_part(t, xyz=q[:3], wxyz=q[3:])
            for g in s["static"]:
                w.add_static_box(g["pos"], g["half_size"], g["quat"])
        else:
            w.add_catalog_part(t, q[:3], q[3:])
    w.set_velocities(s["vel"])
    md = 0.0
    for _k in range(40):
        w.step(1)
        md = max(md, max([-g for a, b_, g in w.current_contacts() if {a, b_} == {26, 39}], default=0.0) * 1e3)
    return result(md <= 0.3, md, 0.3, "mm max pair depth over 40 ticks after the off-centre plate impact")


@scene("pile_pick_top_ramped", ["arm", "grasp", "pile", "analytic", "slow", "report_only", "release"])
def _():
    """RAMPED PILE PICK (perf/arm helper's arm_regression pile_pick_top with --lift-s 2, servo-main 131b676;
    captured fixture). 30 parts of piles-rust-v4-064f3f2/pile_0001 + offset (0.23, 0.01), settle 0.5 s; the
    gripper closes on the highest part (body 7, part 15, 1.06 g) and lifts 60 mm on a 2 s ramp, hold 1 s.
    Friction-hold margin is large, so slip in the jaw frame must be ~0. Gate: slip (link-4 frame, from the end of
    the close-settle) <= 0.1 mm and lift >= 55 mm. Servo-implicit build: slip 0.003 mm, lift 60.0 mm, but only ONE
    jaw loaded after the lift (32.8 / 0 N) - reported, not gated."""
    import legophys
    fx = json.load(open(os.path.join(HERE, "fixtures", "pile_pick_top_ramped.json")))
    w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
    for p in fx["parts"]:
        w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
    tgt = fx.get("target", 7)   # captures before grasp_capture's per-world reset carried a phantom 3003 first
    sch = fx["schedule"]
    i_close = next(i for i, (g, _t) in enumerate(sch) if g[5] < -0.17)
    anchor, slip, z_start = None, 0.0, None
    for i, (g, ticks) in enumerate(sch):
        w.control(list(map(float, g)))
        w.step(ticks)
        if i == i_close + 1:
            z_start = float(w.poses()[tgt][2])
        if i > i_close:
            r = _rel_t(w.arm_poses()[4], w.poses()[tgt])
            anchor = r if anchor is None else anchor
            slip = max(slip, float(np.linalg.norm(r - anchor)))
    lift = (float(w.poses()[tgt][2]) - z_start) * 1e3
    loads = list(w.jaw_loads(tgt + 1))
    # Physical lift gate (coordinator): the held part's lowest point clears the highest other part whose xy
    # footprint overlaps it by >= 10 mm (world AABBs from collision bounds + pose). A fixed 55 mm lift was arbitrary,
    # and the measured servo's static-friction band legitimately takes ~1 mm off any commanded lift.
    P = np.asarray(w.poses())
    props = w.body_mass_properties()

    def aabb(i):
        lo, hi = (np.asarray(v) for v in props[i]["collision_bounds_m"])
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        c = c @ quat_rot(P[i][3:]).T + P[i][:3]
        return c.min(0), c.max(0)
    tlo, thi = aabb(tgt)
    below = [aabb(i)[1][2] for i in range(len(P)) if i != tgt
             and np.all(aabb(i)[0][:2] <= thi[:2]) and np.all(aabb(i)[1][:2] >= tlo[:2])]
    surface = max(below) if below else TABLE_Z
    clearance = (float(tlo[2]) - float(surface)) * 1e3
    return result(slip * 1e3 <= 0.1 and clearance >= 10.0, slip * 1e3, 0.1,
                  "mm target slip in jaw frame (and held part's bottom >= 10 mm above the pile surface under it)",
                  lift_mm=lift, clearance_mm=clearance, jaw_loads=loads, arm_depth_mm=float(w.arm_depth()) * 1e3)


def _press_box(newtons, drop_m, ticks=200, off_m=0.002):
    """B's press_liftoff.py (PRESS_BOX_N geometry): 3003 support on the table; dense 16x16x8 mm box of weight
    `newtons` on its stud tops, offset off_m in x (cannot seat), box centre z = z0 + bounds_max_z + half_z + drop."""
    from lp_scene import ABS_DENSITY
    m = catalog("3003"); b = bounds_z(m); z0 = TABLE_Z - b[0, 2]
    half = [0.008, 0.008, 0.004]
    dens = newtons / G / (8 * half[0] * half[1] * half[2])
    sc = Scene(); sc.add(m, [0, 0, z0])
    sc.add(box("presser", half, density=dens), [off_m, 0, z0 + b[1, 2] + half[2] + drop_m])
    w = sc.build()
    P0 = np.array(w.poses())
    zeros, sink, lat, up, impact_t = 0, 0.0, 0.0, -1e9, None
    for t in range(1, ticks + 1):
        w.step(1)
        rows = w.cached_pile_contact_geometry()
        jt = sum(np.array(r["solver_impulse_world_ns"])[2] for r in rows if 0 in r["pair"] and 1 in r["pair"])
        jp = sum(np.linalg.norm(r["solver_impulse_world_ns"]) for r in rows if set(r["pair"]) == {1, 2})
        p = np.array(w.poses())
        dz = p[0, 2] - P0[0, 2]
        sink = min(sink, dz); lat = max(lat, float(np.linalg.norm(p[0, :2] - P0[0, :2])))
        if jp > 0 and impact_t is None:
            impact_t = t
        if impact_t is not None:
            up = max(up, dz)
        if jt == 0 and jp > 0:
            zeros += 1
    det = dict(support_final_dz_mm=float(dz) * 1e3, support_sink_min_mm=sink * 1e3, support_lateral_mm=lat * 1e3,
               support_max_dz_after_impact_mm=up * 1e3,
               zero_table_impulse_ticks=zeros, impact_tick=impact_t)
    try:
        fr = oracles.rapier_run(sc, ticks, fixed=(), record_every=5, extra={"friction_model": "coulomb"})
        R = np.array([f["bodies"][0][:3] for f in fr])
        det.update(rapier_coulomb_lateral_mm=float(np.linalg.norm(R[:, :2] - R[0, :2], axis=1).max() * 1e3),
                   rapier_coulomb_max_dz_mm=float((R[:, 2] - R[0, 2]).max() * 1e3))
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return det


def _press_scene(newtons):
    def fn():
        d = _press_box(newtons, 1e-5)
        ok = d["support_final_dz_mm"] >= -0.01 and d["support_lateral_mm"] < 0.05 and d["zero_table_impulse_ticks"] == 0
        return result(ok, d["support_lateral_mm"], 0.05, "mm support lateral drift in 200 ticks (and FINAL dz >= "
                      "-0.01 mm = 2x the 5 um contact skin, table always loaded while pressed)", **d)
    fn.__doc__ = (f"PHYSICAL-TARGET press (B's press_liftoff.py / rapier_press.py): a {newtons:g} N dense box resting "
                  "(10 um gap) on a 3003's stud tops, 2 mm off in x so it cannot seat; 200 ticks. Gates: support sink >= "
                  "-0.01 mm, lateral < 0.05 mm, no tick with zero table->support impulse while the box presses. A rigid "
                  "support pressed into the table cannot move. Rapier-Coulomb fails it too (5 N 270 um lateral, 50 N "
                  "ejects) so the target is physical, not the oracle. B: 0.6.11 5 N PASS, 50 N FAIL (10.4 mm ejection).")
    return fn


def _impact_scene(newtons):
    def fn():
        d = _press_box(newtons, 0.0096)
        ok = d["support_lateral_mm"] < 1.0 and d["support_max_dz_after_impact_mm"] < 0.1
        return result(ok, d["support_lateral_mm"], 1.0, "mm support lateral (and support dz after impact < 0.1 mm) "
                      "(report-only)", **d)
    fn.__doc__ = (f"REPORT (physical target): the same {newtons:g} N box dropped ~9.6 mm (0.43 m/s at contact) onto "
                  "the 3003's studs, 2 mm off-centre. Target: no ejection - support lateral < 1 mm, never airborne "
                  "(dz < +0.1 mm after impact). B: 0.6.11 kicks the support up 190-735 um and 0.6-12 mm sideways.")
    return fn


for _N in (5, 50):
    SCENES[f"press_{_N}N_on_brick"] = (_press_scene(float(_N)), ("press", "stress", "physical_target"))
    SCENES[f"impact_heavy_on_light_{_N}N"] = (_impact_scene(float(_N)), ("press", "impact", "stress", "report_only"))


def _s14_ensemble(n=20, scale=4e-8):
    """ENSEMBLE GATE (coordinator; B + perf helper: algebraically equivalent solver changes - CG vs Woodbury,
    agreeing to 1e-9 per solve - swing the single run from 1.39 to 34.8 m/s). s14_early_launch.json (inline
    manifests), 3070bp0s (body 2) nudged x += k*0.04 um, k=0..n-1; cold, 1 s; per run the max body speed. Fails if
    the median > 1 m/s or more than 50% of runs exceed 1 m/s. The Rapier-Coulomb ensemble over the same nudges is
    computed alongside."""
    st = json.load(open(os.path.join(HERE, "states", "s14_early_launch.json")))
    vals, rvals = [], []
    for k in range(n):
        sc = Scene()
        for i, b in enumerate(st["bodies"]):
            p = list(b["pose_xyz_wxyz"])
            if i == 1:
                p[0] += k * scale
            sc.add(b["manifest"], p[:3], p[3:])
        w = sc.build()
        w.set_velocities([b["vel"] for b in st["bodies"]])
        vm = 0.0
        for _k in range(100):
            w.step(5)
            vm = max(vm, float(np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()))
        vals.append(vm)
        try:
            fr = oracles.rapier_run(sc, 500, fixed=(0,), record_every=5, velocities=[b["vel"] for b in st["bodies"]],
                                    extra={"friction_model": "coulomb"})
            rvals.append(max(float(np.linalg.norm(np.array(x["bodies"])[1:, 7:10], axis=1).max()) for x in fr))
        except Exception:
            pass
    med = float(np.median(vals)); over = sum(v > 1.0 for v in vals)
    return result(med <= 1.0 and over <= n // 2, med, 1.0, f"m/s median max body speed over {n} nudges (and <= 50% over 1 m/s)",
                  over_limit=over, n=n, values=vals, rapier_coulomb_median=float(np.median(rvals)) if rvals else None,
                  rapier_coulomb_over=sum(v > 1.0 for v in rvals), rapier_values=rvals)


SCENES["s14_squeeze_launch_early"] = (_s14_ensemble, ("stress", "squeeze", "ejection", "rapier", "ensemble", "slow"))


# ---------------------------------------------------------------- oracle authority
# What each verdict rests on:
#   analytic       closed-form physics / statics / exact LP
#   rapier-held    Lego-scale Rapier reference (fidelity <= 5 um) holds/separates the same scene
#   invariant      engine-independent geometric/numeric invariant (overlap, bit identity, reference-free sanity)
#   legophys-only  no external reference; gated on legophys's own acceptance (generator gate, rest criterion)
#   report-only    never gates
AUTHORITY_OVERRIDES = {
    "s123_edge_plate_1126pt0": "legophys-only (Rapier also jitters: NOT reference-confirmed)",
    "s110_squeeze_warm_snapshot": "legophys-only (cross-build snapshot; SKIP if unrestorable)",
    "s110_squeeze_warm_snapshot_kick_ensemble": "legophys-only (cross-build snapshot, n=20 1e-5 m/s kicks; SKIP if unrestorable)",
    "triage_solver_s401_3846_kick_ensemble": "rapier-held (Lego-scale Rapier 0.064 mm; n=20 1e-5 m/s kick ensemble)",
    "triage_solver_s401_3846": "report-only: bistable basin (single run is basin luck; gate is triage_solver_s401_3846_kick_ensemble)",
    "s110_squeeze_3070bph1": "invariant (no ejection: speed bound)",
    "phantom_65559_on_table": "invariant (overlap <= 0.1 mm)",
    "oracle_geometry_fidelity": "invariant (oracle geometry check)",
    "s203_wedge_3005p07": "analytic (A's 3D static LP: 0.86 of cone)",
    "pile_s7_b71_3001p03": "report-only: bimodal basin (B: ~0.2 vs ~1.4 mm under 1e-6 jitter; gate is pile_s7_b71_3001p03_jitter_ensemble)",
    "pile_s7_b71_3001p03_jitter_ensemble": "rapier-held (CONFIG-SENSITIVE: lu 0.016/300 Hz cross-check moves it 1.38 mm; n=20 1e-6 m pose-jitter ensemble)",
    "arm_pick_primitive_after100": "report-only: legacy primitive pick; does not exercise catalog-pile contact",
    "solo_drop_60602_v24_mass": "report-only: bistable ~6.9 deg lean; settle verdict flips with 1e-5 mass/inertia changes in BOTH legophys and Rapier",
    "solo_drop_60602_v22_mass": "report-only: bistable ~6.9 deg lean; settle verdict flips with 1e-5 mass/inertia changes in BOTH legophys and Rapier",
    "pile_s208_full_cold_creep": "rapier-held (Rapier Coulomb 0.066 mm, 1 s whole pile)",
    "v26_s524_5259_whole_pile_creep": "rapier-held (Rapier Coulomb 0.070 mm; Simplified 0.099; legophys ~7 mm)",
    "v26_s501_3245cpz8_projection_creep": "rapier-held (Rapier Coulomb 0.011 mm; Simplified 0.001)",
    "c80_s674_3069bph_creep": "rapier-held (Rapier Coulomb 0.021 mm; Simplified 0.028)",
    "c80_s678_18671_creep": "rapier-held (Rapier Coulomb 0.113 mm; Simplified 0.09)",
    "c80_s671_925_cylinder_dropout": "rapier-held (Rapier Coulomb 0.155 mm; Simplified 0.11)",
    "c80b4_s618_2422_creep": "Coulomb-PHYSICAL (oracle annulus faceting damps it: Rapier 0.009/0.006/0.29/0.60 mm at 52/100/196/392 segments; legophys 1.72)",
    "c80b4_s637_3497_u9386_overlap": "report-only: end-state wedge, Rapier also keeps it at 1.63 mm (formation variant gates)",
    "b700_s713_3187_tube_flip_creep": "rapier-held (hi-res tol 7.8e-8 Coulomb Rapier 23.6 mm -> limit 47.3 mm; default-res 0.169 was annulus faceting)",
    "c80b4_s606_3068bpz2_creep": "rapier-held (Rapier Coulomb 0.11 mm)",
    "b740_s758_u151_annular_dropout": "rapier-held (Rapier Coulomb 0.16 mm)",
    "c80b4_s614_6565_creep": "rapier-held ENSEMBLE (n=20 nudges; Rapier Coulomb single 0.598 mm, limit 1.196)",
    "c80b4_s614_6565_creep_single": "report-only: single run is bimodal under sub-um nudges (use the ensemble gate)",
    "rolling_resistance_bar_30374_law_single": "report-only: single run at the default sweep cap is sweep luck (use the sweep-ensemble gate)",
    "v26_s536_2431pt6_tube_dropout_creep": "rapier-held (Rapier Coulomb 0.142 mm; Simplified 0.03)",
    "v26_s536_2431pt6_tube_dropout_ensemble": "rapier-held (Rapier Coulomb 0.142 mm; Simplified 0.03; n=20 nudge ensemble)",
    "v13_s974_u8101_settle_creep": "rapier-held (Rapier 0.055 mm)",
    "v13_s974_u8101_settle_ensemble": "rapier-held (Rapier 0.055 mm; n=20 nudge ensemble)",
    "v13_s1047_3001p05_settle_creep": "rapier-held (Rapier 0.062 mm)",
    "v13_s1112_3068bp0h_settle_creep": "rapier-held (Rapier 0.038 mm)",
    "v13_s1112_3068bp0h_settle_ensemble": "rapier-held (Rapier 0.038 mm; n=20 nudge ensemble)",
    "v13_s1047_3001p05_settle_ensemble": "rapier-held (Rapier 0.062 mm; n=20 nudge ensemble)",
    "creep_v12b_s745_2445": "report-only: PHYSICAL (impacts helper: whole-pile Rapier-Coulomb moves 2445 0.26-0.30 mm, same as legophys; earlier 0.05 m subset lacked support 3865)",
    "tile_s1003_sw8_4162p0a_rest": "legophys-only (energy/spin at rest; A's body_rise gate)",
    "tile_s1003_sw8_4162p0a_ensemble": "legophys-only (energy/spin at rest; n=20 nudge ensemble)",
    "creep_v12h_s1238_u8040": "rapier-held (whole-pile Rapier-Coulomb 0.018-0.051 mm, re-verified)",
    "creep_v12b_s745_2445_ensemble": "report-only: PHYSICAL (see creep_v12b_s745_2445)",
    "creep_v12h_s1238_u8040_ensemble": "rapier-held (whole-pile Rapier-Coulomb 0.018-0.051 mm, re-verified; n=20 nudge ensemble)",
    "hard068_v22s225_1126pt0_formation": "GATE, invariant (overlap bound): wedge must not FORM (needs set_velocities)",
    "hard068_v22s225_1126pt0_wedged": "report-only TARGET: depenetrate an existing 1.5 mm thin-rib wedge",
    "hard068_v12s6_annular_phantom_41539": "GATE, invariant (overlap bound): no phantom annular overlap",
    "hard068_v22s259_19727_ejection_warm": "report-only, WARM-ONLY 0.6.8 regression record (SKIP off 41584d2)",
    "s203_wedge_partner_dynamic": "rapier-held (hi-res tol 7.8e-8 Coulomb Rapier holds 0.014 mm; default-res 10.25 mm was annulus faceting; limit 1.0)",
    "pile_s14_b27_3070bp0s": "Coulomb-PHYSICAL (Coulomb Rapier moves 1.73 mm > 1.0 limit; Simplified 0.15)",
    "generation_sample_v22_s1005": "report-only: open-table history (off-table roll; not an engine failure under the v13 table rim)",
    "grasp_3003_0p2_0p05_no_jaw_penetration": "invariant (arm depth <= 0.05 mm, coupled.rs strict limit)",
    "s14_squeeze_launch_early": "rapier-held (Rapier-Coulomb 0.21 m/s; gate 1 m/s)",
    "press_5N_on_brick": "physical-target (rigid support cannot move; Rapier-Coulomb also fails: 270 um lateral)",
    "press_50N_on_brick": "physical-target (rigid support cannot move; Rapier-Coulomb also fails: ejects)",
    "grasp_3003_0p2_0p05_rapier_jaw_on_brick": "report-only: kinematic-jaw Rapier reference is ill-conditioned (squeeze must be modelled as interference; on 0.6.9's jaw path the same 300 um squeeze slips 3.76 mm vs 0.062 mm on af166cc's)",
    **{f"pinch_hold_plate_{t}_{m}": f"report-only: clutch / interference hold deliberately NOT modelled (Matt's "
       f"decision); Rapier {r} mm drop kept for reference"
       for t, r in (("10um", "0.0001"), ("50um", "0.0006")) for m in ("static", "frozen")},
}


def authority(name, tags):
    if name in AUTHORITY_OVERRIDES:
        return AUTHORITY_OVERRIDES[name]
    t = set(tags)
    if "mujoco" in t:
        return AUTHORITY_SERVO
    if "report_only" in t:
        return "report-only"
    if "generation_sample" in t:
        return "report-only per seed (chaotic generator; generation_sample_v22_aggregate gates: <= 2 of 8 fail)"
    if "generation" in t and "gross" in t:
        return "legophys-only (GROSS gate: finite, overlap <= 1 mm, on table, no hard_motion; settled report-only)"
    if "generation" in t:
        return "legophys-only (generator acceptance + hard_motion)"
    if "identity" in t:
        return "invariant (bit-identical to 0.6.6 golden)"
    if "overlap" in t or "penetration" in t:
        return "rapier-held" if "rapier" in t else "invariant (overlap bound)"
    if "triage" in t and "rapier" in t:
        return "rapier-held"
    if "harvested" in t or ("extracted" in t and "rapier" in t):
        return "rapier-held"
    if "analytic" in t or "static_lp" in t:
        return "analytic"
    if "rapier" in t:
        return "analytic + rapier"
    return "legophys-only (rest criterion)"


@scene("restore_continuation_identity", ["identity", "restore", "invariant"])
def _():
    """RESTORE = CONTINUATION (coordinator, exact release): build the repro-005 t1002+3008d0l pair from poses (it
    starts ~137 um interpenetrated, so under LEGOPHYS_PROFILE=exact the one-time initial-state repair fires on the
    fresh world), step 120 ticks, save, step 200 more (run A); restore the snapshot in a new World and step the same
    200 (run B). Gate: poses and velocities bit-identical, under whatever profile the engine runs (the initial
    repair must never run on restore)."""
    import legophys
    from pathlib import Path
    rep = json.loads(Path("/mnt/dockyard/lego-robot-data/outputs/pile-f4-static-repro-005/repro.json").read_text())
    case = rep["cases"][0]
    bodies = sorted(case["bodies"], key=lambda b_: b_["order"])
    texts = [Path(b_["manifest"]).read_text() for b_ in bodies]
    w = legophys.World.from_catalog_part(texts[0], xyz=bodies[0]["xyz"], wxyz=bodies[0]["wxyz"])
    w.add_catalog_part(texts[1], bodies[1]["xyz"], bodies[1]["wxyz"])
    w.step(120)
    snap = bytes(w.save())
    w.step(200)
    a = (np.asarray(w.poses()).tobytes(), np.asarray(w.velocities()).tobytes())
    w2 = legophys.World.restore(snap)
    w2.step(200)
    b = (np.asarray(w2.poses()).tobytes(), np.asarray(w2.velocities()).tobytes())
    repairs = [list(map(float, r)) for r in w.initial_repairs()] if hasattr(w, "initial_repairs") else None
    # Case 2 (sensitive): s1747 warm production snapshot; mid-run its exact-path state carries a 38799 row at
    # ~-7.4 um (deeper than the 5 um skin), so a repair on restore would move it and break identity.
    S = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0616-list26/batch_1710-1749/seed_01747/tick12000.snapshot"
    w3 = legophys.World.restore(open(S, "rb").read())
    w3.step(50)
    snap3 = bytes(w3.save())
    w3.step(100)
    a3 = (np.asarray(w3.poses()).tobytes(), np.asarray(w3.velocities()).tobytes())
    w4 = legophys.World.restore(snap3)
    w4.step(100)
    b3 = (np.asarray(w4.poses()).tobytes(), np.asarray(w4.velocities()).tobytes())
    same = a == b and a3 == b3
    return result(same, 0.0 if same else 1.0, 0.5, "0 = restored run bit-identical to the uninterrupted run",
                  config=getattr(legophys, "CONFIG", ""), initial_repairs_fresh=repairs, repro_case_same=a == b, s1747_case_same=a3 == b3,
                  restored_repairs=(list(w2.initial_repairs()) if hasattr(w2, "initial_repairs") else None))


@scene("arm_robot_only_identity", ["arm", "identity"])
def _():
    """Robot-only compiled arm (arm-catalog-append fixture): 8-tick hold then an 800-tick driven move."""
    return arm_identity("arm_robot_only_identity", False)


@scene("arm_with_catalog_brick_identity", ["arm", "identity"])
def _():
    """Golden history in golden/ARM_CATALOG_GOLDEN_*.md. Latest: ARM_CATALOG_GOLDEN_UNIFY.md (the catalog brick now
    runs the production pile path in arm worlds)."""
    return arm_identity("arm_with_catalog_brick_identity", True)


# ---------------------------------------------------------------- harvested from unsettled 0.6.6 piles

def _harvested():
    path = os.path.join(HERE, "harvested.json")
    if not os.path.exists(path):
        return
    for spec in json.load(open(path)):
        st_name = spec["state"]
        seed = (st_name.split("failed_attempt_")[1].split("_")[0] if "failed_attempt_" in st_name
                else st_name.split("_")[1])
        name = f"pile_{seed}_b{spec['target']}_{spec['name']}"

        def fn(spec=spec):
            st = load_state(os.path.join(HERE, "states", spec["state"]))
            sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
            w = sc.build()
            tr = Trace(w, int(2.0 / DT), every=10)
            i = ids[spec["target"]]
            moved = tr.drift(i, 0.0) * 1e3
            vmax = max(tr.speed(ids[b]) for b in [spec["target"]] + spec["dynamic"])
            ok = moved < spec.get("limit_mm", 1.0) and vmax < 1.0
            det = dict(max_speed=vmax, max_overlap_mm=float(tr.O.max() * 1e3), harvest_rapier_mm=spec["rapier_mm"],
                       dynamic=spec["dynamic"], frozen=len(spec["frozen"]))
            try:
                fr = oracles.rapier_run(sc, int(2.0 / DT), record_every=50)
                R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
                det["rapier_target_mm"] = float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
                det["oracle_max_dev_um"] = oracles.rapier_run.last_max_deviation_m * 1e6
                det["reference_holds"] = det["rapier_target_mm"] < spec.get("limit_mm", 1.0)
            except Exception as e:
                det["rapier_error"] = repr(e)[:200]
            return result(ok, moved, spec.get("limit_mm", 1.0), "mm target displacement in 2 s (and all free < 1 m/s)", **det)
        fn.__doc__ = (f"Harvested: {spec['state']} body {spec['target']} ({spec['name']}) + contact partners "
                      f"{spec['dynamic']} free, contact ring frozen, real table, cold from final poses. "
                      f"Rapier reference holds it ({spec['rapier_mm']:.2f} mm in 2 s).")
        SCENES[name] = (fn, ("harvested", "extracted", "rapier"))


_harvested()


def _harvested_jitter_ensemble(scene_name, n=20, sigma=1e-6):
    """n=20 POSE-JITTER ensemble of a harvested scene (B: pile_s7_b71_3001p03 is bimodal, ~0.2 vs ~1.4 mm, so the
    single run is basin luck). Run k: the target + dynamic partners' positions += N(0, sigma) per axis (rng seed k;
    run 0 exact), same extraction / frozen ring / 2 s cold run / metric as the single scene. PASS iff median < limit
    and <= 50% of runs over."""
    spec = next(s for s in json.load(open(os.path.join(HERE, "harvested.json")))
                if scene_name.endswith(f"_b{s['target']}_{s['name']}") and
                (s["state"].split("failed_attempt_")[1].split("_")[0] if "failed_attempt_" in s["state"]
                 else s["state"].split("_")[1]) == scene_name.split("_")[1])
    lim = spec.get("limit_mm", 1.0)
    st = load_state(os.path.join(HERE, "states", spec["state"]))
    vals = []
    for k in range(n):
        sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
        if k:
            rng = np.random.default_rng(k)
            for b in [spec["target"]] + spec["dynamic"]:
                j = ids[b]; m_, x_, q_ = sc.items[j]
                sc.items[j] = (m_, list(np.asarray(x_, float) + rng.normal(0, sigma, 3)), q_)
        w = sc.build()
        tr = Trace(w, int(2.0 / DT), every=10)
        vals.append(float(tr.drift(ids[spec["target"]], 0.0) * 1e3))
    med = float(np.median(vals)); over = sum(v >= lim for v in vals)
    return result(med < lim and over <= n // 2, med, lim, f"mm median target displacement over {n} jitters (sigma {sigma:g} m)",
                  over_limit=over, n=n, values=vals)


SCENES["pile_s7_b71_3001p03_jitter_ensemble"] = (lambda: _harvested_jitter_ensemble("pile_s7_b71_3001p03"),
                                                 ("harvested", "extracted", "rapier", "ensemble", "slow"))


# ---------------------------------------------------------------- extracted pile states

def frozen_hold(state_path, target, radius, seconds=5.0, limit_mm=0.05, **det):
    st = load_state(state_path)
    sc, ids, frozen = extract(st, [target], radius=radius)
    w = sc.build()
    tr = Trace(w, int(seconds / DT))
    i = ids[target]
    creep = tr.drift(i, 0.2) * 1e3
    return result(creep < limit_mm, creep, limit_mm, "mm creep 0.2-%g s" % seconds, frozen=len(frozen),
                  tilt_deg=tr.tilt(i, 0.2), max_speed=tr.speed(i), max_overlap_mm=float(tr.O.max() * 1e3),
                  env_drift_mm=tr.drift(0, 0.2) * 1e3, **det)


@scene("s203_wedge_3005p07", ["M1", "extracted", "static_lp"])
def _():
    """s203 tick 14000 body 21 (3005p07) between 88393 and 30145p01, neighbours frozen.
    Physics A's static_lp.py: static solution needs 0.86 of the cone -> must hold."""
    return frozen_hold(f"{HERE}/states/s203_tick14000.json", 21, 0.003, lp_cone_fraction_A=0.86)


def contact_ring(state, bodies):
    from grow import contact_graph
    g = contact_graph(state)
    ring = set()
    for d in bodies:
        ring |= g[d]
    return sorted(ring - set(bodies))


def extracted_vs_rapier(state_path, target, dynamic, seconds, limit_mm, frozen, **det):
    """Target + `dynamic` partners free, the PINNED `frozen` ring fused, real table. Pass if the target
    moves < limit. The Rapier reference runs the identical scene; its result is reported and the
    scene is marked an engine defect only when Rapier holds (rapier_target_mm < limit).
    The frozen set is pinned (not recomputed with the wheel under test) so the scene is build-independent."""
    st = load_state(state_path)
    ring = list(frozen)
    sc, ids, frozen = extract(st, [target], frozen=ring, dynamic=dynamic)
    w = sc.build()
    tr = Trace(w, int(seconds / DT), every=25)
    i = ids[target]
    moved = tr.drift(i, 0.0) * 1e3
    det.update(frozen=ring, partner_moved_mm={d: tr.drift(ids[d], 0.0) * 1e3 for d in dynamic},
               max_overlap_mm=float(tr.O.max() * 1e3))
    try:
        fr = oracles.rapier_run(sc, int(seconds / DT), record_every=50)
        R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
        det["rapier_target_mm"] = float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
        det["rapier_partner_mm"] = {d: float(np.linalg.norm(R[:, ids[d]] - R[0, ids[d]], axis=1).max() * 1e3)
                                    for d in dynamic}
        det["reference_holds"] = det["rapier_target_mm"] < limit_mm
        # Physics A: Rapier with legophys's ingredients (per-point Coulomb, 1 substep) reproduces the
        # failure -> a FAIL here with ingredients_mm >= limit is an ingredient gap, not geometry.
        fr = oracles.rapier_run(sc, int(seconds / DT), record_every=50, iterations=1,
                                extra={"friction_model": "coulomb"})
        R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
        det["rapier_legophys_ingredients_mm"] = float(np.linalg.norm(R[:, i] - R[0, i], axis=1).max() * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)
    return result(moved < limit_mm, moved, limit_mm, "mm target displacement in %g s" % seconds, **det)


@scene("s203_wedge_partner_dynamic", ["M1", "extracted", "rapier"])
def _():
    """s203 tick14000: 3005p07 (#21) plus its 76° wall partner 30145p01 (#9) dynamic; #9's and #21's
    other contacts (#2 88393, #6, #32) frozen, real table. Physics A: #9 tips on sparse support and
    releases #21 (pile creep 0.6 mm/s). Rapier holds #21 (~0.3 mm)."""
    return extracted_vs_rapier(f"{HERE}/states/s203_tick14000.json", 21, [9], 2.0, 1.0, frozen=[2, 6, 32])


@scene("s110_squeeze_warm_snapshot", ["squeeze", "snapshot_warm"])
def _():
    """B's s110 tick-15000 WARM snapshot (warm-start squeeze ~65 on the 0904 slot rows, written by
    F4e native fecdd1c7). Mirrors rust/legophys/regress_s110_squeeze.py: 200 ticks, body 93 must stay
    below 0.1 m/s (unfixed engines eject at tick 15092, ~757-847 m/s).
    CAVEAT: cross-build World restore; valid only while the bincode layout is compatible. A restore
    failure is reported as an ERROR, never a pass."""
    import legophys
    try:
        w = legophys.World.restore(open(f"{OUT}/pile-ejection-f4e-001/pre-onset-tick15000.snapshot", "rb").read())
    except Exception as e:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": "SNAPSHOT RESTORE FAILED (serialisation layout changed): NOT a physics result",
                            "error": repr(e)[:300]}}
    worst = 0.0
    for _ in range(200):
        w.step(1)
        v = w.velocities()[92]
        worst = max(worst, math.sqrt(sum(x * x for x in v[:3])))
    return result(worst < 0.1, worst, 0.1, "m/s max speed of 3070bph1 in 200 ticks", tick=w.tick)


@scene("s123_edge_plate_1126pt0", ["edge_rocking", "extracted", "rapier"])
def _():
    """s123 end state (v8-065, dumped on 0.6.5): thin 1126pt0 (#44) plate hull overhanging the top edge
    of 65559 (#19) box leaf. #44 free, its contact ring (incl. #19) frozen, real table, cold.
    Must rest: drift < 0.05 mm, tilt < 0.05° over 0.2–3 s. Rapier result reported."""
    st = load_state(f"{HERE}/states/s123_end.json")
    ring = [10, 16, 19, 26]  # pinned contact ring of #44
    sc, ids, _ = extract(st, [44], frozen=ring)
    w = sc.build()
    tr = Trace(w, int(3.0 / DT))
    i = ids[44]
    drift = tr.drift(i, 0.2) * 1e3
    tilt = tr.tilt(i, 0.2)
    spin_end = tr.spin(i, 2.0)
    det = dict(frozen=ring, tilt_deg=tilt, drift_mm=drift, total_moved_mm=tr.drift(i, 0.0) * 1e3,
               max_overlap_mm=float(tr.O.max() * 1e3))
    try:
        fr = oracles.rapier_run(sc, int(3.0 / DT), record_every=25)
        W = np.array([f["bodies"][i][10:13] for f in fr])
        T = np.array([f["tick"] for f in fr]) * DT
        det["rapier_spin_end_rad_s"] = float(np.linalg.norm(W[T >= 2.0], axis=1).max())
        det["rapier_rotation_deg"] = math.degrees(rot_angle(np.array(fr[0]["bodies"][i][3:7]), np.array(fr[-1]["bodies"][i][3:7])))
    except Exception as e:
        det["rapier_error"] = repr(e)
    # Must COME TO REST (the cold state carries a 0.29 mm overlap; Rapier rotates ~14° then stops):
    # rocking = sustained spin. Pass if max |ω| over 2–3 s < 0.05 rad/s.
    return result(spin_end < 0.05, spin_end, 0.05, "rad/s max spin 2-3 s (rocking)", **det)


@scene("pile_s208_full_cold_creep", ["harvested", "creep", "rapier", "slow"])
def _():
    """0.6.7 v22 seed 208 at tick 12000 (data-helper snapshot rerun, exported on 3f3901f3), WHOLE pile
    (141 bodies) rebuilt cold from poses, 1 s. 6396 (#8) and 19729p02 (#6) creep 0.52/0.48 mm in
    legophys 0.6.7 — the same as the warm restore (0.53/0.48) and with set_velocities (0.54/0.49), so this
    creep needs neither velocities nor warm-start state, only the whole neighbourhood. Rapier (Lego scale,
    whole pile from the same state) moves them 0.09/0.02. Pass: both < 0.2 mm."""
    st = load_state(f"{HERE}/states/warm067_s208_t12000.json")
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    P0 = poses(w)[:, :3]
    mx = np.zeros(len(P0))
    for _ in range(20):
        w.step(25)
        mx = np.maximum(mx, np.linalg.norm(poses(w)[:, :3] - P0, axis=1))
    m6, m8 = mx[5] * 1e3, mx[7] * 1e3
    det = {"b6_mm": m6, "b8_mm": m8, "pile_median_mm": float(np.median(mx) * 1e3)}
    try:
        fr = oracles.rapier_run(sc, 500, fixed=(), record_every=50)
        R = np.array([[b[:3] for b in f["bodies"]] for f in fr])
        rm = np.linalg.norm(R - R[0], axis=2).max(0) * 1e3
        det.update(rapier_b6_mm=float(rm[5]), rapier_b8_mm=float(rm[7]), rapier_median_mm=float(np.median(rm)))
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    worst = max(m6, m8)
    return result(worst < 0.2, worst, 0.2, "mm max creep of #6/#8 in 1 s (whole pile)", **det)


@scene("perf_ms_per_tick_s203_pile", ["perf", "report_only"])
def _():
    """REPORT-ONLY (always passes): wall ms/tick for 300 ticks of the s203 tick-14000 pile (88 bodies)
    rebuilt cold from poses, after 50 warm-up ticks. Machine load average is recorded alongside;
    compare wheels only at similar load (run with -j 1 / --only perf for clean numbers)."""
    import time as _t
    st = load_state(f"{HERE}/states/s203_tick14000.json")
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    w.step(50)
    t0 = _t.perf_counter()
    w.step(300)
    ms = (_t.perf_counter() - t0) / 300 * 1e3
    return result(True, ms, float("inf"), "ms/tick (report-only)", loadavg_1m=os.getloadavg()[0],
                  cpus=os.cpu_count(), bodies=len(st["bodies"]))


def _generation_scene(seed, parts=30, settle=10.0, gross=False):
    def fn():
        import generation
        r = generation.generate(seed, parts, settle)
        import shutil
        shutil.rmtree(r.get("dir", ""), ignore_errors=True)
        failed = [k for k, v in (r.get("checks") or {}).items() if not v]
        if r.get("hard_motion"):
            failed.append("hard_motion")
        if r.get("error"):
            failed.append("error")
        gating = [k for k in failed if not (gross and k == "settled")]
        return result(not gating if gross else r["passed"], len(gating), 0.5,
                      "failed gating checks (0 = pass)" + ("; settled is report-only" if gross else ""),
                      failed=failed, settled=(r.get("checks") or {}).get("settled"),
                      settle_worst_path_mm=r.get("settle_worst_path_mm"),
                      deepest_overlap_mm=r.get("deepest_overlap_mm"), simulated_s=r.get("simulated_s"),
                      generator_wall_s=r.get("wall_s"), error=(r.get("error") or None),
                      sample_passed=bool(not gating if gross else r["passed"]))
    gate = ("GROSS gate = finite, deepest overlap <= 1 mm, on table, no part below table, no hard_motion; "
            "'settled' is report-only (settle_worst_path_mm in details)" if gross else
            "gate = the generator's own acceptance (finite, settled, on table, deepest overlap <= 1 mm) + hard_motion")
    fn.__doc__ = (f"GENERATION: the real generator (scripts/build_large_catalog_piles.py) builds one list-v22 pile "
                  f"of {parts} parts, seed {seed}, settle {settle} s, from scratch on this wheel; {gate}. "
                  f"0.6.7 accepts it; rapier-mode cd400bf does not.")
    return fn


for _s in (3, 4, 6):
    SCENES[f"generation_v22_s{_s}_30parts"] = (_generation_scene(_s, gross=True), ("generation", "gross", "pile"))
# Unbiased sample: fixed rule = seeds 1000..1007, NOT selected for discrimination.
for _s in range(1000, 1008):
    SCENES[f"generation_sample_v22_s{_s}"] = (_generation_scene(_s), ("generation", "generation_sample", "pile"))


def _overlap_scenes():
    path = os.path.join(HERE, "harvested_overlap.json")
    if not os.path.exists(path):
        return
    for spec in json.load(open(path)):
        seed = spec["state"].split("failed_attempt_")[1].split("_")[0]
        name = f"depenetrate_{seed}_{spec['names'][0]}_{spec['names'][1]}"

        def fn(spec=spec):
            import harvest_overlap as ho
            st = load_state(os.path.join(HERE, "states", spec["state"]))
            sc, ids, _ = extract(st, [spec["a"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
            w = sc.build()
            ia, ib = ids[spec["a"]] + 1, ids[spec["b"]] + 1
            o0 = ho.pair_overlap(w, ia, ib)
            w.step(int(2.0 / DT))
            o1 = ho.pair_overlap(w, ia, ib)
            det = {"start_mm": o0, "pair": spec["names"], "harvest_rapier_2s_mm": spec["rapier_overlap_2s_mm"]}
            try:
                fr = oracles.rapier_run(sc, int(2.0 / DT), record_every=int(2.0 / DT))
                sc2 = Scene()
                for k, (m, x, q) in enumerate(sc.items):
                    bb = fr[-1]["bodies"][k]
                    sc2.add(m, bb[:3], bb[3:7])
                det["rapier_2s_mm"] = ho.pair_overlap(sc2.build(), ia, ib)
                det["reference_separates"] = det["rapier_2s_mm"] < 0.5
                det["oracle_max_dev_um"] = oracles.rapier_run.last_max_deviation_m * 1e6
            except Exception as e:
                det["rapier_error"] = repr(e)[:200]
            return result(o1 < 0.5, o1, 0.5, "mm pair overlap after 2 s (depenetration)", **det)
        fn.__doc__ = (f"Deep end-state overlap pair from B's rapier-mode smoke {spec['state']}: {spec['names']} start "
                      f"{spec['pile_overlap_mm']:.2f} mm overlapped; must push apart below 0.5 mm in 2 s "
                      f"(Lego-scale Rapier reaches {spec['rapier_overlap_2s_mm']:.2f} mm).")
        SCENES[name] = (fn, ("overlap", "harvested", "rapier"))


_overlap_scenes()


@scene("oracle_geometry_fidelity", ["oracle", "geometry"])
def _():
    """Every curved catalog primitive used by the suite's states, converted for the Rapier oracle
    (oracle_geom.convert): (a) no oracle hull vertex lies outside the exact legophys solid (radius,
    hole, half-length, clip planes), (b) analytic one-sided deviation (polygon sag) <= 5 µm."""
    import glob
    import oracle_geom
    seen, worst_out, worst_dev, n = set(), 0.0, 0.0, 0
    paths = set()
    for f in glob.glob(os.path.join(HERE, "states", "*.json")):
        for b in json.load(open(f)).get("bodies", []):
            if "manifest_path" in b:          # inline-manifest states (s14_*_launch) carry no path
                paths.add(b["manifest_path"])
    for mp in sorted(paths):
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp))
        for s in m["shapes"]:
            if s["kind"] not in ("annular_tube", "cylinder") or (s["kind"] == "cylinder" and not s.get("end_clip_planes")):
                continue
            key = json.dumps(s, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            n += 1
            conv, dev = oracle_geom.convert([s])
            worst_dev = max(worst_dev, dev)
            R = oracle_geom._quat_rot(s["pose"]["quat"])
            t = np.asarray(s["pose"]["xyz"])
            ro = s.get("outer_radius_m", s.get("radius_m"))
            ri = s.get("inner_radius_m", 0.0)
            for c in conv:
                v = np.asarray(c["vertices_m"])
                loc = (v - t) @ R  # into primitive frame
                r = np.hypot(loc[:, 0], loc[:, 1])
                out = max(0.0, float((r - ro).max()), float((np.abs(loc[:, 2]) - s["half_length_m"]).max()))
                if ri > 0:
                    # inner face is a tangent chord: vertices at ri/cos >= ri, never inside the hole
                    out = max(out, float((ri - r).max()))
                for cl in s.get("end_clip_planes") or []:
                    out = max(out, float((v @ np.asarray(cl["normal"]) - cl["offset_m"]).max()))
                worst_out = max(worst_out, out)
    worst = max(worst_out, worst_dev) * 1e6
    return result(worst <= 5.0, worst, 5.0, "µm max oracle-vs-legophys deviation", primitives=n,
                  material_outside_um=worst_out * 1e6, sag_um=worst_dev * 1e6)


def _solo_drop_scene(fname, start_z):
    def fn():
        import legophys
        text = open(os.path.join(HERE, "parts", fname)).read()
        w = legophys.World.from_catalog_part(text, xyz=[0, 0, start_z], wxyz=[1, 0, 0, 0])
        w.configure_settlement(1.0, max_motion_m=1e-4)
        for _ in range(60):
            w.step(25)
        s = w.settlement(criterion="path")
        settled = bool(s["settled"])
        pose = w.poses()[0]
        tilt = math.degrees(rot_angle([1, 0, 0, 0], pose[3:]))
        det = {"settled": settled, "worst_path_mm": float(s.get("worst_motion_m", 0)) * 1e3, "final_tilt_deg": tilt,
               "final_pose": list(pose)}
        try:
            sc = Scene()
            sc.add(json.loads(text), [0, 0, start_z])
            fr = oracles.rapier_run(sc, 1500, fixed=(), record_every=5)
            X = np.array([f["bodies"][0] for f in fr], float)
            T = np.array([f["tick"] for f in fr]) * DT
            m = T >= 2.0 - 1e-9
            path = np.linalg.norm(np.diff(X[m, :3], axis=0), axis=1).sum()
            qd = np.abs(np.sum(X[m][1:, 3:7] * X[m][:-1, 3:7], axis=1)).clip(0, 1)
            rad = w.body_mass_properties()[0]["collision_radius_m"]
            det["rapier_path_last1s_mm"] = float((path + (2 * np.arccos(qd)).sum() * rad) * 1e3)
            det["rapier_settles"] = det["rapier_path_last1s_mm"] <= 0.1
            det["rapier_final_tilt_deg"] = math.degrees(rot_angle([1, 0, 0, 0], X[-1, 3:7]))
        except Exception as e:
            det["rapier_error"] = repr(e)[:200]
        return result(True, 0.0 if settled else 1.0, float("inf"), "1 = unsettled (report-only: bistable lean)", **det)
    fn.__doc__ = (f"Catalog helper's 4 mm upright solo drop of 60602 ({fname}): World.from_catalog_part at "
                  f"z={start_z} (lowest point 4 mm above the table), configure_settlement(1 s, 0.1 mm), 3 s, "
                  f"settlement(path) must be settled. Sensitivity case: 0.1-0.4 % mass change flips it on 0.6.6; "
                  f"so does a 4e-13 m change of start height (0.026993825 vs 0.026993825417262685 swaps the "
                  f"v24/old verdicts on 0.6.6).")
    return fn


SCENES["solo_drop_60602_v24_mass"] = (_solo_drop_scene("60602-v24-clip-exact-1.json", 0.026993825417262685),
                                      ("solo_drop", "report_only", "catalog"))
SCENES["solo_drop_60602_v22_mass"] = (_solo_drop_scene("60602-v22-old-mass.json", 0.026993825417262685),
                                      ("solo_drop", "report_only", "catalog"))


def _triage_scenes():
    path = os.path.join(HERE, "triage_cases.json")
    if not os.path.exists(path):
        return
    for c in json.load(open(path)):
        seed = c["pile"].split("/")[0].replace("seed_00", "s")
        name = f"triage_{c['class'].lower()}_{seed}_{c['name']}"

        def fn(c=c):
            st = load_state(os.path.join(HERE, "states", c["state"]))
            sc = Scene()
            for b in st["bodies"]:
                p = b["pose_xyz_wxyz"]
                sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
            w = sc.build()
            if hasattr(w, "set_velocities"):
                w.set_velocities([b.get("vel", [0] * 6) for b in st["bodies"]])
            i = c["body"] - 1
            n = 40  # 2 s in 25-tick chunks; measure the second second
            for k in range(n):
                w.step(25)
                if k == n // 2 - 1:
                    p0 = np.array(w.poses())[i, :3]
                    m = 0.0
                if k >= n // 2:
                    m = max(m, float(np.linalg.norm(np.array(w.poses())[i, :3] - p0)))
            m *= 1e3
            return result(m < 0.1, m, 0.1, "mm mover motion in 2nd second (whole pile, cold)",
                          triage_class=c["class"], rapier_mm=c["R"], legophys067_mm=c["L_eff"], pile=c["pile"])
        fn.__doc__ = (f"Root-cause triage case {c['pile']} worst mover {c['name']} (body {c['body']}), class {c['class']}: "
                      f"whole pile rebuilt cold from the end poses, motion in the 2nd second. 0.6.7 moves it "
                      f"{c['L_eff']:.2f} mm; Lego-scale Rapier (8 substeps) {c['R']:.3f} mm.")
        SCENES[name] = (fn, ("triage", "rapier", "slow"))


_triage_scenes()


def _kick_world_s401(k):
    st = load_state(os.path.join(HERE, "states", "triage_seed_00401__failed_attempt_s401_0001.json"))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    V = np.array([b.get("vel", [0] * 6) for b in st["bodies"]], float)
    V[:, :3] += np.random.default_rng(k).normal(0, 1e-5, (len(V), 3))
    w.set_velocities(V.tolist())
    return w


def _kick_ensemble_s401():
    """n=20 KICK ensemble of triage_solver_s401_3846 (A2: bistable on rc3; a 1e-5 m/s random kick makes even the
    early-stop build creep on some seeds). Run k: every body's linear velocity += N(0, 1e-5 m/s) (rng seed k), whole
    pile cold, 3846 (body 1) motion in the 2nd second; worst mover per run reported. PASS iff median <= 0.1 and
    <= 50% of runs creep."""
    vals, worst = [], []
    for k in range(20):
        w = _kick_world_s401(k)
        P = []
        for _ in range(40):
            w.step(25); P.append(np.asarray(w.poses())[:, :3])
        P = np.array(P); mv = np.linalg.norm(P[20:] - P[19], axis=2).max(0) * 1e3
        vals.append(float(mv[0])); worst.append((int(mv.argmax()) + 1, float(mv.max())))
    med = float(np.median(vals)); over = sum(v > 0.1 for v in vals)
    return result(med <= 0.1 and over <= 10, med, 0.1, "mm median 3846 motion over 20 kicks (and <= 50% creep)",
                  over_limit=over, creep_fraction=over / 20, n=20, values=vals, worst_mover_per_run=worst)


def _kick_ensemble_s110():
    """n=20 KICK ensemble of s110_squeeze_warm_snapshot: restore the tick-15000 warm snapshot, add N(0, 1e-5 m/s) to
    every body's linear velocity (rng seed k), 200 ticks, max speed of 3070bph1 (#93). PASS iff median < 0.1 m/s and
    <= 50% of runs over. Cross-build restore: a restore failure is SKIP, never a pass."""
    import legophys
    snap = open(f"{OUT}/pile-ejection-f4e-001/pre-onset-tick15000.snapshot", "rb").read()
    vals = []
    for k in range(20):
        try:
            w = legophys.World.restore(snap)
        except Exception as e:
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                    "details": {"note": "SNAPSHOT RESTORE FAILED: NOT a physics result", "error": repr(e)[:300]}}
        V = np.asarray(w.velocities(), float).copy()
        V[:, :3] += np.random.default_rng(k).normal(0, 1e-5, (len(V), 3))
        w.set_velocities(V.tolist())
        worst = 0.0
        for _ in range(200):
            w.step(1); worst = max(worst, float(np.linalg.norm(np.asarray(w.velocities())[92][:3])))
        vals.append(worst)
    med = float(np.median(vals)); over = sum(v >= 0.1 for v in vals)
    return result(med < 0.1 and over <= 10, med, 0.1, "m/s median max speed of 3070bph1 over 20 kicks",
                  over_limit=over, eject_fraction=over / 20, n=20, values=vals)


SCENES["triage_solver_s401_3846_kick_ensemble"] = (_kick_ensemble_s401, ("triage", "rapier", "ensemble", "slow"))
SCENES["s110_squeeze_warm_snapshot_kick_ensemble"] = (_kick_ensemble_s110, ("squeeze", "snapshot_warm", "ensemble", "slow", "release"))


def _gen_end_kick_ensemble(attempt, n=20):
    """v13 warm-only settle failures as a portable n=20 KICK ensemble (coordinator: s1074/s988 release question).
    Rebuild cold from pile.json final poses + velocities + the v13 rim static boxes (no snapshot restore, so it is
    like-for-like on every build), linear velocities += N(0, 1e-5 m/s) for runs k > 0 (run 0 exact), 2 s; metric =
    worst per-body path length in the 2nd second (the generator's 'path' settle rule, limit 0.1 mm).
    PASS iff median <= 0.1 and <= 50% of runs over."""
    pj = json.load(open(os.path.join(attempt, "pile.json")))
    pieces = os.path.join(os.path.dirname(attempt), "pieces")
    mans = [json.load(open(os.path.join(pieces, p["part_id"] + ".json"))) for p in pj["plan"]]
    boxes = [(g["pos"], g["half_size"], g.get("quat", [1.0, 0, 0, 0])) for g in pj.get("static_geometry", [])
             if g.get("type") == "box"]
    vals = []
    for k in range(n):
        sc = Scene()
        for m, ps in zip(mans, pj["final_poses_xyzwxyz"]):
            sc.add(m, ps[:3], ps[3:])
        w = sc.build()
        if boxes and not hasattr(w, "add_static_box"):
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                    "details": {"note": "needs World.add_static_box (v13 rim)"}}
        for c, h, q in boxes:
            w.add_static_box(list(c), list(h), list(q))
        V = np.asarray(pj["final_velocities"], float).copy()
        if k:
            V[:, :3] += np.random.default_rng(k).normal(0, 1e-5, (len(V), 3))
        w.set_velocities(V.tolist())
        P = [np.asarray(w.poses())[:, :3]]
        for _ in range(1000):
            w.step(1); P.append(np.asarray(w.poses())[:, :3])
        st = np.linalg.norm(np.diff(np.array(P), axis=0), axis=2)
        vals.append(float(st[500:].sum(0).max() * 1e3))
    med = float(np.median(vals)); over = sum(v > 0.1 for v in vals)
    return result(med <= 0.1 and over <= n // 2, med, 0.1, "mm median worst 2nd-second path over 20 kicks (cold)",
                  over_limit=over, n=n, values=vals)


_V13 = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0612-list26"
SCENES["v13_s1074_warmonly_kick_ensemble"] = (
    lambda: _gen_end_kick_ensemble(f"{_V13}/batch_1070-1109/seed_01074/failed_attempt_s1074_0001"),
    ("settle", "warm_only", "ensemble", "slow", "release"))
SCENES["v13_s988_warmonly_kick_ensemble"] = (
    lambda: _gen_end_kick_ensemble(f"{_V13}/batch_950-989/seed_00988/failed_attempt_s988_0001"),
    ("settle", "warm_only", "ensemble", "slow", "release"))


def _hard068_world(state):
    st = load_state(os.path.join(HERE, "states", state))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    hv = hasattr(w, "set_velocities")
    if hv:
        w.set_velocities([b["vel"] for b in st["bodies"]])
    return w, [b["name"] for b in st["bodies"]], hv


@scene("hard068_v12s6_annular_phantom_41539", ["hard068", "overlap", "slow"])
def _():
    """0.6.8 combined (41584d2) hard failure v12 seed 6: generator reported deepest overlap 10.8 mm. The pile is
    still; the overlap is a single-tick phantom from native-annular-finite-search on table vs 41539 (annular
    tubes), at 20-27 mm while the plate does not move. Whole pile (100 bodies), cold from the tick-5035 state
    (poses + velocities, exported from the bit-identical 41584d2 rerun), 300 ticks checked every tick.
    Gate: deepest reported overlap <= 1 mm (the generator's own gate). Reproduces cold on 41584d2 (42 mm), d4d7cdd and
    0.6.7 (25 mm); 6fd0d59 (F1 scope) passes at 0.016 mm. The solo plate on the table is clean."""
    w, names, hv = _hard068_world("hard068_s6_t5035.json")
    worst, who = 0.0, None
    for _k in range(300):
        w.step(1)
        for a, b, g in w.current_contacts():
            if -g > worst:
                worst, who = -g, (names[a - 1] if a else "table", names[b - 1], w.tick)
    return result(worst * 1e3 <= 1.0, worst * 1e3, 1.0, "mm deepest reported overlap in 300 ticks",
                  pair=who, velocities_applied=hv)


@scene("hard068_v22s225_1126pt0_formation", ["hard068", "overlap", "slow"])
def _():
    """GATE (formation). 0.6.8 combined (41584d2) hard failure v22 seed 225: 1126pt0 (spawned at 10.8 s) lands
    and wedges ~1.6 mm into 6881a (a thin rib). Whole pile (114 bodies), cold from the tick-5405 state (10.81 s;
    poses + velocities from the bit-identical 41584d2 rerun, identical to A's export e2a2b9b), 1.5 s, 1126pt0-6881a
    pair checked every tick. Gate: worst pair overlap <= 1 mm AND final <= 0.1 mm. A's reference
    (worst / final): d4d7cdd 1.83 / 1.61, ecb9252 1.76 / 1.60, 6fd0d59 0.135 / 0.005."""
    w, names, hv = _hard068_world("hard068_s225_t5405.json")
    if not hv:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 1.0, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities; from rest the wedge does not form (41584d2: 0.32 mm)"}}
    i, j = names.index("1126pt0") + 1, names.index("6881a") + 1

    def pair():
        return max([-g for a, b, g in w.current_contacts() if {a, b} == {i, j}] + [0.0]) * 1e3
    worst = 0.0
    for _k in range(750):
        w.step(1)
        worst = max(worst, pair())
    fin = pair()
    return result(worst <= 1.0 and fin <= 0.1, worst, 1.0, "mm worst 1126pt0-6881a overlap in 1.5 s (and final <= 0.1)",
                  final_mm=fin, velocities_applied=hv)


@scene("hard068_v22s225_1126pt0_wedged", ["hard068", "overlap", "depenetrate", "report_only", "slow"])
def _():
    """REPORT-ONLY target: depenetrate an existing 1.5 mm thin-rib wedge. 0.6.8 combined (41584d2) hard failure v22 seed 225 (1126pt0 overlap 1.61 mm, 28.7 rad/s at 13.87 s).
    1126pt0 (spawned 10.8 s) is already wedged 1.45-1.61 mm into 6881a by 11.87 s and stays there; the spin
    is the jitter of that stuck pair. Whole pile (138 bodies, all spawned), cold from tick 6835 (poses +
    velocities, bit-identical 41584d2 rerun), 1 s. Gate: deepest overlap at the end <= 1 mm (depenetrated) and
    1126pt0 spin < 100 rad/s throughout. Every build tested so far (41584d2, d4d7cdd, set_velocities ee774e9b,
    6fd0d59) keeps ~1.4-1.5 mm: the f32-parry-manifold pair does not depenetrate."""
    w, names, hv = _hard068_world("hard068_s225_t6835.json")
    i = names.index("1126pt0")
    spin = 0.0
    for _k in range(100):
        w.step(5)
        spin = max(spin, float(np.linalg.norm(np.asarray(w.velocities())[i, 3:])))
    ov = max_overlap(w) * 1e3
    return result(ov <= 1.0 and spin < 100.0, ov, 1.0, "mm deepest overlap after 1 s (and 1126pt0 spin < 100 rad/s)",
                  spin_rad_s=spin, velocities_applied=hv)


@scene("hard068_v22s259_19727_ejection_warm", ["hard068", "warm", "report_only", "slow"])
def _():
    """WARM-ONLY 0.6.8 regression record (41584d2, native 51a1223a): v22 seed 259 tick-3665 snapshot (all parts
    spawned) restored on its own build and run to tick 4100. 19727 (spawned 7.2 s) is thrown at 1.8 m/s to
    y = 0.31 (off the 0.3 m table region). Cold rebuilds from poses + velocities do not reproduce it on any
    build (19727 peaks at 0.4-1.1 m/s, like Lego-scale Rapier), so the throw needs warm-start impulses. Other
    builds report SKIP. Gate: 19727 stays within |x|,|y| <= 0.3 m."""
    import hashlib
    import legophys
    snap = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/regen068/keep/s259_tick3665.snapshot"
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    if not nat.startswith("51a1223a"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.3, "unit": "SKIP",
                "details": {"note": "warm snapshot restores only on 41584d2 (native 51a1223a)"}}
    w = legophys.World.restore(open(snap, "rb").read())
    w.step(4100 - w.tick)
    p = np.asarray(w.poses())[72, :2]
    return result(float(np.abs(p).max()) <= 0.3, float(np.abs(p).max()), 0.3, "m max |x|,|y| of 19727 at tick 4100")


@scene("v26_s524_5259_whole_pile_creep", ["solver", "rapier", "creep", "slow"])
def _():
    """F1-reference (ecb9252) list-v26 seed 524 at tick 12000, mid-settle triage class SOLVER. Whole pile (67
    bodies) rebuilt cold from poses + velocities. ecb9252 moves 5259 (#36) 7.2 mm in the 2nd second, and
    ef210c0 (final 0.6.9) 6.9 mm; the pile median is 0.25-0.3 mm. Lego-scale Rapier, from the same state:
    5259 0.099 mm. Static LP (depth 2): feasible at cone fraction 0.32. No contact dropouts or flips are
    flagged. Collective: cuts with up to 34 free bodies and a frozen ring hold (<= 0.011 mm). B's diagnosis: the F4
    position projection drives it (diag wheel with LEGOPHYS_DIAG_NO_PROJ: 1e-8 mm).
    Gate: 5259 < 1 mm in the 2nd second. Needs set_velocities; otherwise SKIP."""
    st = load_state(os.path.join(HERE, "states", "ecb9252_mid12000_seed_00524.json"))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    if not hasattr(w, "set_velocities"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 1.0, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities"}}
    w.set_velocities([b["vel"] for b in st["bodies"]])
    X = []
    for _k in range(40):
        w.step(25)
        X.append(np.asarray(w.poses())[:, :3])
    X = np.array(X)
    mv = np.linalg.norm(X[20:] - X[19], axis=2).max(0) * 1e3
    return result(mv[35] < 1.0, float(mv[35]), 1.0, "mm 5259 motion in 2nd second (whole pile, cold)",
                  pile_median_mm=float(np.median(mv)), rapier_simplified_mm=0.099)


def _v26_pile_scene(state, body, name, limit, doc):
    def fn():
        st = load_state(os.path.join(HERE, "states", state))
        sc = Scene()
        for b in st["bodies"]:
            p = b["pose_xyz_wxyz"]
            sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        w = sc.build()
        why = apply_static_boxes(w, st)
        if why:
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": limit, "unit": "SKIP",
                    "details": {"note": why}}
        if not hasattr(w, "set_velocities"):
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": limit, "unit": "SKIP",
                    "details": {"note": "needs World.set_velocities"}}
        w.set_velocities([b["vel"] for b in st["bodies"]])
        X = []
        for _k in range(40):
            w.step(25)
            X.append(np.asarray(w.poses())[:, :3])
        X = np.array(X)
        mv = np.linalg.norm(X[20:] - X[19], axis=2).max(0) * 1e3
        return result(mv[body - 1] < limit, float(mv[body - 1]), limit, f"mm {name} motion in 2nd second (whole pile, cold)",
                      pile_median_mm=float(np.median(mv)))
    fn.__doc__ = doc
    return fn


SCENES["v26_s501_3245cpz8_projection_creep"] = (_v26_pile_scene(
    "ef210c0_12000_seed_00501.json", 3, "3245cpz8", 0.1,
    "ef210c0 list-v26 seed 501, tick 12000, mid-settle class SOLVER. Whole pile (141 bodies) cold from poses + "
    "velocities: ef210c0 moves 3245cpz8 (#3) 0.164 mm and 790c9d2 0.16 mm in the 2nd second; Lego-scale Rapier "
    "0.001 mm. B's no-projection diag wheel (LEGOPHYS_DIAG_NO_PROJ): 0.000 mm, so the F4 position projection drives "
    "it, as in s524. LP (depth 2) feasible at 0.27; no contact dropouts or flips."), ("solver", "rapier", "creep", "slow"))
SCENES["v26_s536_2431pt6_tube_dropout_creep"] = (_v26_pile_scene(
    "ef210c0_12000_seed_00536.json", 73, "2431pt6", 0.1,
    "ef210c0 list-v26 seed 536, tick 12000, mid-settle class SOLVER. Whole pile (138 bodies) cold from poses + "
    "velocities: ef210c0 0.25 mm, 790c9d2 0.62 mm, no-projection diag 0.79 mm (so NOT the projection); "
    "Lego-scale Rapier 0.03 mm. contact_scan: load-bearing 2431pt6:box <-> 87079p0r:annular_tube pair "
    "drops out (5 ticks in 500). LP (depth 2) feasible at 0.72."), ("solver", "rapier", "creep", "slow"))


def _s536_ensemble():
    """Release-tier n=20 nudge ensemble of v26_s536_2431pt6_tube_dropout_creep (same state/body/limit; single run is
    knife-edge per A's sw7: 0.317 vs limit 0.1). Requested by A for cyl-rim candidates."""
    return _nudge_ensemble("ef210c0_12000_seed_00536.json", 73, 0.1)


SCENES["v26_s536_2431pt6_tube_dropout_ensemble"] = (_s536_ensemble, ("solver", "rapier", "ensemble", "slow", "release"))

SCENES["v13_s974_u8101_settle_creep"] = (_v26_pile_scene(
    "v13_seed_00974.json", 69, "u8101", 0.1,
    "v13 production batch_950-989 seed 974, generator 'settled' failure (triage ENGINE). Whole pile (116 bodies + 4 "
    "static rim boxes) cold from poses + velocities: 0.6.12 moves u8101 (#69) 0.235 mm in the 2nd second, A's sw8 "
    "0.238 mm, every other body < 0.003 mm; Rapier 0.055 mm, overlap 0.006 mm. Limit 0.1 mm (v26 creep rule)."),
    ("contact", "rapier", "creep", "slow"))


def _s974_ensemble():
    """Release-tier n=20 nudge ensemble of v13_s974_u8101_settle_creep (body 69, limit 0.1). Requested by A."""
    return _nudge_ensemble("v13_seed_00974.json", 69, 0.1)


SCENES["v13_s974_u8101_settle_ensemble"] = (_s974_ensemble, ("contact", "rapier", "ensemble", "slow", "release"))

SCENES["v13_s1047_3001p05_settle_creep"] = (_v26_pile_scene(
    "v13_seed_01047.json", 60, "3001p05", 0.1,
    "v13 production batch_1030-1069 seed 1047, generator 'settled' failure (triage ENGINE). Whole pile (72 bodies + 4 "
    "static rim boxes) cold from poses + velocities: 0.6.12 moves 3001p05 (#60) 0.37 mm in the 2nd second "
    "(integ-0613-sw8 0.370); Rapier 0.062 mm, overlap 0.01 mm. Limit 0.1 mm (v26 creep rule)."),
    ("contact", "rapier", "creep", "slow"))


def _s1047_ensemble():
    """Release-tier n=20 nudge ensemble of v13_s1047_3001p05_settle_creep (body 60, limit 0.1). Requested by A."""
    return _nudge_ensemble("v13_seed_01047.json", 60, 0.1)


SCENES["v13_s1047_3001p05_settle_ensemble"] = (_s1047_ensemble, ("contact", "rapier", "ensemble", "slow", "release"))

SCENES["v13_s1112_3068bp0h_settle_creep"] = (_v26_pile_scene(
    "v13_seed_01112.json", 6, "3068bp0h", 0.1,
    "v13 production batch_1110-1149 seed 1112, generator 'settled' failure (triage ENGINE). Whole pile (78 bodies + 4 "
    "rim boxes) cold: 0.6.12 moves 3068bp0h (#6) 0.208 mm in the 2nd second; Rapier 0.038 mm, overlap 0.005 mm. "
    "rc-d1-curved and ds3: 0.0."), ("contact", "rapier", "creep", "slow"))


def _s1112_ensemble():
    """Release-tier n=20 nudge ensemble of v13_s1112_3068bp0h_settle_creep (body 6, limit 0.1)."""
    return _nudge_ensemble("v13_seed_01112.json", 6, 0.1)


SCENES["v13_s1112_3068bp0h_settle_ensemble"] = (_s1112_ensemble, ("contact", "rapier", "ensemble", "slow", "release"))

# Impacts helper's not-settled creep targets (helper/physics-stress-impact/tools d9575b0; outputs/physics-stress-impact/
# creep/check.jsonl). Gate body is 1-based here (their index is 0-based).
_CREEP745 = "creep_piles-rust-v12b-069-list26__batch_740-779__seed_00745__failed_attempt_s745_0001.json"
_CREEP1238 = "creep_piles-rust-v12h-list26-069__batch_1200-1239__seed_001238__failed_attempt_s1238_0001.json"
SCENES["creep_v12b_s745_2445"] = (_v26_pile_scene(
    _CREEP745, 103, "2445", 0.1,
    "v12b seed 745 not-settled attempt (impacts helper). Whole pile (127 bodies) cold: 2445 (#103) moves 0.28-0.54 mm "
    "in the 2nd second on 0.6.12 and 0.22-0.51 on rc-d1-curved (5/5 +-1 um perturbations); Rapier-Coulomb hi-res "
    "< 2e-6 mm (5/5)."), ("creep", "rapier", "slow", "release"))
SCENES["creep_v12h_s1238_u8040"] = (_v26_pile_scene(
    _CREEP1238, 67, "u8040", 0.1,
    "v12h seed 1238 not-settled attempt (impacts helper). Whole pile (114 bodies) cold: u8040 (#67) 0.31-0.33 mm on "
    "0.6.12 (5/5); rc-d1-curved exact 0.23, perturbed <= 4e-6; Rapier <= 0.03 mm. Body #61 3068bpa1 (5.2 mm on rc-d1 "
    "exact) is partly physical in Rapier (0.06/0.39) and is not gated."), ("creep", "rapier", "slow", "release"))


def _creep745_ensemble():
    """Release-tier n=20 nudge ensemble of creep_v12b_s745_2445 (body 103, limit 0.1)."""
    return _nudge_ensemble(_CREEP745, 103, 0.1)


def _creep1238_ensemble():
    """Release-tier n=20 nudge ensemble of creep_v12h_s1238_u8040 (body 67, limit 0.1)."""
    return _nudge_ensemble(_CREEP1238, 67, 0.1)


SCENES["creep_v12b_s745_2445_ensemble"] = (_creep745_ensemble, ("creep", "rapier", "ensemble", "slow", "release"))
SCENES["creep_v12h_s1238_u8040_ensemble"] = (_creep1238_ensemble, ("creep", "rapier", "ensemble", "slow", "release"))

# A's s1003-sw8 tile (body_rise.py, helper/physics-a/simplified-friction): 4162p0a = plan index 11 (0-based) of
# cyl-rim/gen-s1003-sw8/failed_attempt_s1003_0001, rebuilt from pile.json final poses; 'warm' = final velocities
# applied, 'cold' = zero velocities; 1000 ticks. Gate (A): KE over the 2nd half <= 0.01 uJ AND |w_end| <= 0.1 rad/s,
# both modes. rc-d1-fn1-cap 0/0; ds3 KE 0.33 uJ, w_end 5.8 (warm) / 2.3 (cold).
TILE1003 = "/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/cyl-rim/gen-s1003-sw8/failed_attempt_s1003_0001"


def _tile_run(b=11, dx=0.0, ticks=1000):
    from lp_scene import quat_rot
    pj = json.load(open(os.path.join(TILE1003, "pile.json")))
    pieces = os.path.join(os.path.dirname(TILE1003), "pieces")
    out = {}
    for mode in ("warm", "cold"):
        sc = Scene()
        for i, (p, ps) in enumerate(zip(pj["plan"], pj["final_poses_xyzwxyz"])):
            xyz = list(ps[:3])
            if i == b:
                xyz[0] += dx
            sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), xyz, ps[3:])
        w = sc.build()
        if mode == "warm":
            w.set_velocities(pj["final_velocities"])
        mp = w.body_mass_properties()[b]
        m, I = mp["mass_kg"], np.array(mp["tensor_kg_m2"])
        ke = []
        for k in range(ticks):
            w.step(1)
            if k >= ticks // 2:
                P = np.asarray(w.poses())[b]; V = np.asarray(w.velocities())[b]
                R = np.asarray(quat_rot(P[3:]))
                ke.append((0.5 * m * float(V[:3] @ V[:3]) + 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:])) * 1e6)
        out[mode] = {"ke2_max_uJ": float(max(ke)), "w_end": float(np.linalg.norm(np.asarray(w.velocities())[b][3:]))}
    score = max(max(v["ke2_max_uJ"] / 0.01, v["w_end"] / 0.1) for v in out.values())
    return score, out


@scene("tile_s1003_sw8_4162p0a_rest", ["energy", "contact", "slow"])
def _tile_single():
    """A's s1003-sw8 tile at rest: score = max over warm/cold of KE_2nd_half_max/0.01 uJ and w_end/0.1 rad/s;
    PASS iff score <= 1."""
    s, out = _tile_run()
    return result(s <= 1.0, s, 1.0, "x limit (max of KE2/0.01 uJ, w_end/0.1 rad/s; warm and cold)", **out)


@scene("tile_s1003_sw8_4162p0a_ensemble", ["energy", "contact", "ensemble", "slow", "release"])
def _tile_ensemble():
    """n=20 nudge ensemble of tile_s1003_sw8_4162p0a_rest (body 11 x += k*4e-8). PASS iff median score <= 1 and
    <= 50% of runs over."""
    vals, det = [], []
    for k in range(20):
        s, out = _tile_run(dx=k * 4e-8)
        vals.append(s); det.append(out)
    med = float(np.median(vals)); over = sum(v > 1 for v in vals)
    return result(med <= 1 and over <= 10, med, 1.0, "median x limit over 20 nudges (and <= 50% over)",
                  over_limit=over, n=20, values=vals, runs=det)


@scene("ring_tilt_plate_on_two_tubes", ["contact", "tube", "analytic"])
def _():
    """Box plate (24x12x1.6 mm) resting on the end rings of two upright annular tubes (r 2.4/1.6 mm, 16 mm apart,
    heights differ) so the plate sits tilted at 0.7, 0.78, 0.82, 0.85 and 1.0 deg (the s536 skirt-on-tube
    geometry: A found tube.rs ring() rejects faces tilted more than ~0.81 deg and falls back to tilted_line).
    Static equilibrium exists at every tilt (two supported rims, tiny slope << friction). Gate: at every tilt
    the plate moves < 5 um and rotates < 0.05 deg over 2 s. 790c9d2: 8 rows per ring up to 0.80 deg (holds),
    1 row per ring from 0.82 deg; it tips 2.0 deg at 0.82 and 0.38 deg at 1.0."""
    import ring_tilt
    rows = [ring_tilt.run(t) for t in (0.7, 0.78, 0.82, 0.85, 1.0)]
    worst = max(rows, key=lambda r: (r["drift_mm"] / 0.005, r["rot_deg"] / 0.05))
    bad = [r["tilt_deg"] for r in rows if r["drift_mm"] >= 0.005 or r["rot_deg"] >= 0.05]
    return result(not bad, max(r["rot_deg"] for r in rows), 0.05, "deg worst plate rotation over 2 s (and drift < 5 um)",
                  failing_tilts=bad, per_tilt=rows, worst=worst)


SCENES["c80_s674_3069bph_creep"] = (_v26_pile_scene(
    "eb43428_12000_seed_00674.json", 98, "3069bph", 0.1,
    "check80 eb43428 seed 674, tick 12000, SOLVER. Whole pile cold: eb43428 1.08 mm (warm 2.29), Lego-scale Rapier "
    "0.028 mm; B's no-projection diag 0.002 mm. contact_scan: 3069bph:box <-> 2454b:convex_hull load-bearing dropouts "
    "(23/500) and 4864ap71 box-box. Projection-driven with contact churn."), ("solver", "rapier", "creep", "slow"))
SCENES["c80_s678_18671_creep"] = (_v26_pile_scene(
    "eb43428_12000_seed_00678.json", 2, "18671", 0.1,
    "check80 eb43428 seed 678, tick 12000, SOLVER. Whole pile cold: eb43428 0.73 mm, Rapier 0.09 mm, no-projection "
    "diag 0.000 mm; no contact dropouts/flips. Pure projection case (like s524/s501)."), ("solver", "rapier", "creep", "slow"))
SCENES["c80_s671_925_cylinder_dropout"] = (_v26_pile_scene(
    "eb43428_end_seed_00671.json", 11, "925", 0.1,
    "check80 eb43428 seed 671 end state (pile rejected: 896<->925 overlap 1.54 mm, persistent real "
    "f32-parry-manifold wedge, phantom_check). Whole pile cold: 925 moves 0.87 mm, Rapier 0.11 mm, no-projection "
    "diag 0.000 mm. contact_scan: 925:box <-> 896:cylinder load-bearing pair drops out ~50-60/500 ticks."),
    ("solver", "rapier", "creep", "slow"))


@scene("drop_rebound_corner_on_brick", ["impact", "report_only"])
def _():
    """REPORT (limits not agreed): 3008 and 3245a dropped corner-first from 0.2 and 0.45 m onto a resting 3001,
    4 mm off-centre. Metric (corrected per B's audit): translational energy ratio at the first free-flight tick after
    the impact impulse completes (dv == g dt for 2 ticks; else k0+25) / KE at impact. Lego-scale Rapier Coulomb:
    0.006-0.039 (worst 0.0385); 0.6.9 and 0.6.10 4b480c1: 0.013-0.071. Release horizontal speed is 1.4-1.8x Rapier
    (3245a 0.45 m: 0.73 vs 0.52 m/s). Limit = 2 x Rapier worst = 0.077. See drop_rebound.py for the full matrix."""
    import drop_rebound as d
    rows = [d.run_legophys(p, h, "corner", "3001") for p in ("3008", "3245a") for h in (0.2, 0.45)]
    worst = max(r["trans_ratio"] for r in rows if r)
    return result(worst <= 0.077, worst, 0.077, "worst post-impulse translational energy ratio (Rapier Coulomb worst 0.0385, 2x)",
                  per_case=rows, rapier_coulomb_worst=0.0385)


def _u151_sunk(pile):
    st = load_state(os.path.join(HERE, "states", "v12b700_end_seed_00731.json"))
    bodies = st["bodies"] if pile else [st["bodies"][4]]
    sc = Scene()
    for b in bodies:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    if pile and hasattr(w, "set_velocities"):
        w.set_velocities([b["vel"] for b in bodies])
    i = 5 if pile else 1
    ov = []
    for _k in range(100):
        w.step(1)
        ov.append(max([-g for a, c, g in w.current_contacts() if a == 0 and c == i] + [0.0]) * 1e3)
    return ov


@scene("u151_sunk_in_table_solo", ["overlap", "depenetrate", "tube"])
def _():
    """Production batch_700 s731: thin belt u151 lying flat, sunk ~1.2 mm into the table (annular_tube vs table,
    native-annular-finite-search), alone, cold. Gate: u151-table overlap at tick 50 <= 0.1 mm.
    0.6.9 and 0.6.10 4b480c1: 0.37 mm at tick 50 (0.005 by tick 100, slow push-out); A ring-owns 1628ec4: 0.005."""
    ov = _u151_sunk(False)
    return result(ov[49] <= 0.01, ov[49], 0.01, "mm u151-table overlap at tick 50", tick1_mm=ov[0], tick100_mm=ov[-1])


@scene("u151_sunk_in_table_pile", ["overlap", "depenetrate", "tube", "slow"])
def _():
    """Same s731 end state, whole pile (cold, poses + velocities): neighbours hold u151 down and it stays 1.22 mm
    in the table on 0.6.9 and 4b480c1 for 500 ticks (the production overlap rejection). A ring-owns 1628ec4:
    0.005 mm by tick 50. Gate: overlap at tick 100 <= 0.1 mm."""
    ov = _u151_sunk(True)
    return result(ov[-1] <= 0.01, ov[-1], 0.01, "mm u151-table overlap at tick 100 (whole pile)", tick50_mm=ov[49])


SCENES["b700_s713_3187_tube_flip_creep"] = (_v26_pile_scene(
    "v12b700_12000_seed_00713.json", 2, "3187", 0.1,
    "Production batch_700 seed 713, tick 12000, SOLVER. Whole pile cold: 0.6.9 moves 3187 (#2) 3.8 mm in the 2nd "
    "second; Lego-scale Rapier 0.169 mm (Coulomb ref, limit -> 2x = 0.34). contact_scan: 3187:annular_tube <-> "
    "7452:annular_tube load-bearing normal FLIPs (54/500 ticks); B's no-projection diag 0.000 mm. Shared A (tube-tube "
    "normal) / B (projection)."), ("solver", "rapier", "creep", "tube", "slow"))


SCENES["b740_s758_u151_annular_dropout"] = (_v26_pile_scene(
    "b740_end_seed_00758.json", 31, "u151", 0.1,
    "Production batch_740 seed 758 end state, SOLVER/producer. Whole pile cold: 0.6.9 moves u151 2.05 mm in the 2nd "
    "second; Rapier Coulomb 0.16 mm (limit -> 0.32). contact_scan: load-bearing u151:annular_tube <-> 3009p01:cylinder "
    "drops out on 68/500 ticks (and vs 3067ap02); no-projection diag only partly fixes it (0.18 mm). -> A."),
    ("solver", "rapier", "creep", "tube", "slow"))
def _nudge_ensemble(state, body, lim, n=20, scale=4e-8):
    """Generic nudge ensemble (s614 form): body (1-based) x += k*scale, k=0..n-1; whole pile cold; mover motion in
    the 2nd second per run. Pass iff median <= lim AND at most 50% of runs exceed lim."""
    st = load_state(os.path.join(HERE, "states", state))
    vals = []
    for k in range(n):
        sc = Scene()
        for i, b in enumerate(st["bodies"]):
            p = list(b["pose_xyz_wxyz"])
            if i == body - 1:
                p[0] += k * scale
            sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        w = sc.build()
        why = apply_static_boxes(w, st)
        if why:
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": lim, "unit": "SKIP",
                    "details": {"note": why}}
        if not hasattr(w, "set_velocities"):
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": lim, "unit": "SKIP",
                    "details": {"note": "needs World.set_velocities"}}
        w.set_velocities([b["vel"] for b in st["bodies"]])
        X = []
        for _k in range(40):
            w.step(25)
            X.append(np.asarray(w.poses())[body - 1, :3])
        X = np.array(X)
        vals.append(float(np.linalg.norm(X[20:] - X[19], axis=1).max() * 1e3))
    med = float(np.median(vals)); over = sum(v > lim for v in vals)
    return result(med <= lim and over <= n // 2, med, lim, f"mm median mover motion over {n} nudges (and <= 50% over limit)",
                  over_limit=over, n=n, values=vals)


def _s614_ensemble():
    """ENSEMBLE GATE (coordinator decision). check80 4b480c1 seed 614 end state: 6565 (body 26) nudged by
    x += k * 0.04 um, k = 0..19; whole pile cold, 6565 motion in the 2nd second per run. Fails if the median exceeds
    the limit (1.196 mm = 2 x Rapier-Coulomb 0.598) OR more than 50% of runs exceed it. Single runs are bimodal
    (~0.1-0.5 mm or 1.5-5.2 mm) on every build. n=20 reference: b72bea2 5/20 over, median 0.42; clip4-face
    1a7675b 6/20, median 0.19 (Fisher p = 1.0). Rapier-Coulomb over the same 20 nudges: 2/20 over, median 0.29 mm."""
    st = load_state(os.path.join(HERE, "states", "c80b4_end_seed_00614.json"))
    lim = 1.196
    vals = []
    for k in range(20):
        sc = Scene()
        for i, b in enumerate(st["bodies"]):
            p = list(b["pose_xyz_wxyz"])
            if i == 25:
                p[0] += k * 4e-8
            sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        w = sc.build()
        if not hasattr(w, "set_velocities"):
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": lim, "unit": "SKIP",
                    "details": {"note": "needs World.set_velocities"}}
        w.set_velocities([b["vel"] for b in st["bodies"]])
        X = []
        for _k in range(40):
            w.step(25)
            X.append(np.asarray(w.poses())[25, :3])
        X = np.array(X)
        vals.append(float(np.linalg.norm(X[20:] - X[19], axis=1).max() * 1e3))
    med = float(np.median(vals)); over = sum(v > lim for v in vals)
    return result(med <= lim and over <= 10, med, lim, "mm median 6565 motion over 20 nudges (and <= 50% over limit)",
                  over_limit=over, n=20, values=vals)


SCENES["c80b4_s614_6565_creep"] = (_s614_ensemble, ("solver", "rapier", "creep", "ensemble", "slow", "release"))


def _s614_long_window():
    """REPORT (coordinator): s614 2000-tick no-collapse check, legophys only (no Rapier authority: the hi-res
    Rapier-Coulomb reference itself sinks 3-5 mm by tick 150-200 from this start state, see SWEEP_AUDIT.md).
    Same 20 nudges as the ensemble gate; dz(6565) vs t0 over 2000 ticks; collapse = first dz < -1 mm.
    0.6.12 / integ-0613-sw8: 20/20 collapse (ticks 925-1725, dz@2000 ~ -2.77 mm); rc-d1-curved / 0.6.13: 0/20."""
    st = load_state(os.path.join(HERE, "states", "c80b4_end_seed_00614.json"))
    vel = [b["vel"] for b in st["bodies"]]; coll, dz2000 = [], []
    for k in range(20):
        sc = Scene()
        for i, b in enumerate(st["bodies"]):
            p = list(b["pose_xyz_wxyz"])
            if i == 25:
                p[0] += k * 4e-8
            sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        w = sc.build(); w.set_velocities(vel)
        z0 = float(np.asarray(w.poses())[25, 2]); ct = None
        for t in range(0, 2000, 25):
            w.step(25); dz = (float(np.asarray(w.poses())[25, 2]) - z0) * 1e3
            if ct is None and dz < -1.0:
                ct = t + 25
        coll.append(ct); dz2000.append(dz)
    n = sum(c is not None for c in coll)
    return result(True, float(n), float("inf"), "runs (of 20) where 6565 collapses (dz < -1 mm) within 2000 ticks; REPORT",
                  collapse_ticks=coll, dz2000_mm=dz2000, dz2000_median_mm=float(np.median(dz2000)))


SCENES["c80b4_s614_6565_long_window"] = (_s614_long_window, ("solver", "creep", "ensemble", "slow", "release", "report_only"))


def _s758_ensemble():
    """ENSEMBLE GATE (coordinator; B: the single run passes on 0.6.11 only at LEGOPHYS_SUBSTEP_SWEEPS 128 - 120,
    127, 129, 136 give 3.4-5.4 mm). Production batch_740 seed 758 end state, u151 (body 31) nudged x += k*0.04 um,
    k=0..19; whole pile cold, u151 motion in the 2nd second. Limit = 2 x the hi-res Rapier-Coulomb ensemble median
    (tube case; fixtures in sweeps/s758_rapier_hires.txt); fails if median > limit or > 50% of runs over it."""
    return _nudge_ensemble("b740_end_seed_00758.json", 31, S758_LIMIT)


S758_LIMIT = 0.32   # provisional = 2 x single-run Rapier-Coulomb 0.16; replaced by 2 x hi-res ensemble median
SCENES["b740_s758_u151_annular_dropout"] = (_s758_ensemble, ("solver", "rapier", "creep", "tube", "ensemble", "slow", "release"))


def _s419_ensemble():
    """ENSEMBLE GATE (sweep audit, SWEEP_AUDIT.md: single run P/P/F at LEGOPHYS_SUBSTEP_SWEEPS 120/128/136,
    0.16/0.15/0.38 mm vs 0.211). Triage mid12000 seed 419, 4162p0a (body 12) nudged x += k*0.04 um, k=0..19; whole
    pile cold, motion in the 2nd second. Limit 0.211 = 2 x Rapier-Coulomb 0.105 (coulomb_ref)."""
    return _nudge_ensemble("mid12000_seed_00419.json", 12, 0.2108619688907742)


SCENES["triage_solver_mid_s419_4162p0a"] = (_s419_ensemble, ("triage", "rapier", "ensemble", "slow", "release"))
SCENES["c80b4_s614_6565_creep_single"] = (_v26_pile_scene(
    "c80b4_end_seed_00614.json", 26, "6565", 0.1,
    "check80 4b480c1 seed 614 end state, SOLVER. Whole pile cold: 4b480c1 moves 6565 5.14 mm in the 2nd second; "
    "Rapier Coulomb 0.598 mm (limit -> 1.2); B's no-projection diag 0.025 mm (projection -> B). contact_scan: small "
    "6565:hull <-> table and 90498 dropouts."), ("solver", "rapier", "creep", "slow"))
SCENES["c80b4_s606_3068bpz2_creep"] = (_v26_pile_scene(
    "c80b4_12000_seed_00606.json", 46, "3068bpz2", 0.1,
    "check80 0.6.10 candidate 4b480c1, seed 606, tick 12000, SOLVER. Whole pile cold: 4b480c1 moves 3068bpz2 9.1 mm "
    "in the 2nd second; Rapier Coulomb 0.11 mm (limit -> 0.22); B's no-projection diag 0.000 mm. No contact flags. "
    "Projection -> B."), ("solver", "rapier", "creep", "slow"))
SCENES["c80b4_s618_2422_creep"] = (_v26_pile_scene(
    "c80b4_12000_seed_00618.json", 16, "2422", 0.1,
    "check80 4b480c1 seed 618, tick 12000, SOLVER. Whole pile cold: 2422 moves 1.72 mm (pile median 0); Rapier "
    "Coulomb 0.009 mm. NOT projection: no-projection diag still 1.38 mm; ring-owns 1628ec4 1.72 mm. contact_scan "
    "spikes on 493/500 ticks but no dropout/flip flags."), ("solver", "rapier", "creep", "slow"))


@scene("c80b4_s637_wedge_formation", ["overlap", "tube", "slow"])
def _():
    """GATE (formation). check80 4b480c1 seed 637: 3497 wedges 1.6 mm into u9386 at ~3.3 s. Whole pile cold from the
    tick-1560 state (3.12 s; poses + velocities from a bit-identical 4b480c1 rerun), 300 ticks.
    Gate: final 3497-u9386 overlap <= 0.1 mm. 4b480c1: 1.63 mm (worst 1.65); A cyl-cap-clip 649fed8: 0.000 (worst 0.45).
    Needs set_velocities; otherwise SKIP. START-TICK SENSITIVE: from tick 1505 even 4b480c1 clears it (0.0 mm);
    from 1560/1600 4b480c1 wedges (1.63/1.63). Tick 1560 accepted by the coordinator."""
    st = load_state(os.path.join(HERE, "states", "c80b4_s637_t1560.json"))
    names = [b["name"] for b in st["bodies"]]
    i, j = names.index("3497") + 1, names.index("u9386") + 1
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    if not hasattr(w, "set_velocities"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities"}}
    w.set_velocities([b["vel"] for b in st["bodies"]])
    worst = 0.0
    for _k in range(300):
        w.step(1)
        worst = max([worst] + [-g for a, c, g in w.current_contacts() if {a, c} == {i, j}])
    o = max([-g for a, c, g in w.current_contacts() if {a, c} == {i, j}] + [0.0]) * 1e3
    return result(o <= 0.1, o, 0.1, "mm final 3497-u9386 overlap after 300 ticks (whole pile)", worst_mm=worst * 1e3)


@scene("c80b4_s637_3497_u9386_overlap", ["overlap", "tube", "slow"])
def _():
    """check80 4b480c1 seed 637 end state (pile rejected on overlap): 3497 <-> u9386 1.58 mm,
    native-annular-finite-search, persistent over 200 ticks while still (phantom_check: real). Whole pile cold,
    100 ticks. Gate: pair overlap at tick 100 <= 0.1 mm. 4b480c1 1.605 mm; ring-owns 1628ec4 1.605 mm (not fixed)."""
    st = load_state(os.path.join(HERE, "states", "c80b4_end_seed_00637.json"))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    if hasattr(w, "set_velocities"):
        w.set_velocities([b["vel"] for b in st["bodies"]])
    w.step(100)
    o = max([-g for a, c, g in w.current_contacts() if {a, c} == {29, 34}] + [0.0]) * 1e3
    return result(o <= 0.1, o, 0.1, "mm 3497-u9386 overlap at tick 100 (whole pile)")


def _energy_scene(attempt, body0, eps_uj=0.01):
    def fn():
        pj = json.load(open(os.path.join(attempt, "pile.json")))
        pieces = os.path.join(os.path.dirname(attempt), "pieces")
        sc = Scene()
        for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
            sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
        w = sc.build()
        if not hasattr(w, "set_velocities"):
            return {"passed": False, "skipped": True, "metric": float("nan"), "limit": eps_uj, "unit": "SKIP",
                    "details": {"note": "needs World.set_velocities"}}
        w.set_velocities(pj["final_velocities"])
        mp = w.body_mass_properties()[body0]
        m, I, cl = mp["mass_kg"], np.array(mp["tensor_kg_m2"]), np.array(mp["center_of_mass_m"])

        def energy():
            P = np.asarray(w.poses())[body0]; V = np.asarray(w.velocities())[body0]
            R = np.asarray(quat_rot(P[3:])); com = P[:3] + R @ cl
            return (0.5 * m * float(V[:3] @ V[:3]) + 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:]) + m * G * float(com[2])) * 1e6
        E = [energy()]
        for _k in range(1000):
            w.step(1)
            E.append(energy())
        E = np.array(E)
        rise = float(E[500:].max() - E[0])
        return result(rise <= eps_uj, rise, eps_uj, "uJ max(E over 1-2 s) - E(0) (target KE+PE must not rise)",
                      E0_uJ=float(E[0]), E_last_range_uJ=float(E[500:].max() - E[500:].min()))
    return fn


SCENES["s1009_3024ptc3_stud_wobble"] = (_energy_scene(
    "/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/cyl-cap-clip/s1009_cap/failed_attempt_s1009_0001", 3),
    ("energy", "projection", "slow"))
SCENES["s1009_3024ptc3_stud_wobble"][0].__doc__ = (
    "A's s1009 attempt: 3024ptc3 (upside-down 1x1 plate) wobbling on its stud, cold from pile.json final poses + "
    "velocities, 1000 ticks. Gate: target KE+PE over 1-2 s never exceeds E(0) + 0.01 uJ. A: 79c5d55 fluctuates "
    "+-0.25 uJ for 2000 ticks; no-projection diag settles within 200 ticks. Projection-class -> B.")
SCENES["s1003_3005pt4_stud_rock"] = (_energy_scene(
    "/mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/edge-face-clip/s1003/ftgen-s1003-tca6_clw/failed_attempt_s1003_0001", 26),
    ("energy", "projection", "slow"))
SCENES["s1003_3005pt4_stud_rock"][0].__doc__ = (
    "A's s1003 attempt: 3005pt4 balanced on its stud (rim 6.6 deg, exact single row verified), cold from pile.json "
    "final poses + velocities, 1000 ticks. Gate: KE+PE over 1-2 s <= E(0) + 0.01 uJ. A: +0.4 uJ/s on 267dafb; "
    "no-projection settles in 0.6 s. Projection-class -> B.")


@scene("clip4_wall_cell_rests", ["round", "rest", "primitive282"])
def _():
    """#282 (ported from scenes_primitives.py on helper/catalog/legophys-prims-279-282 2cf34d92): one holed-wall cell
    (annulus r 1.6 mm hole, clipped by 4 end_clip_planes to an 8 x 9.6 mm rectangle, 1.6 mm thick) lying flat on
    the table: rests, no sink. Needs #282 end_clip_planes support (b466b41). B: clip4-face 1a7675b 1.4e-5 mm;
    LEGOPHYS_NO_CLIP_FACE_WITNESSES=1 fails (2.27 mm, 41 deg, 5.46 mm overlap)."""
    ro, ri, hl = 0.0065, 0.0016, 0.0008
    clips = [{"normal": [1.0, 0, 0], "offset_m": 0.004}, {"normal": [-1.0, 0, 0], "offset_m": 0.004},
             {"normal": [0, 1.0, 0], "offset_m": 0.0048}, {"normal": [0, -1.0, 0], "offset_m": 0.0048}]
    vol = 0.008 * 0.0096 * 0.0016 - math.pi * ri * ri * 0.0016
    m = ABS_DENSITY_ * vol
    diag = (m * (0.0096 ** 2 + 0.0016 ** 2) / 12, m * (0.008 ** 2 + 0.0016 ** 2) / 12, m * (0.008 ** 2 + 0.0096 ** 2) / 12)
    man = {"schema": "rust-catalog-part-v1", "schema_version": 1, "part_id": "wallcell",
           "units": {"length": "m", "mass": "kg", "inertia": "kg*m^2"},
           "frame": {"up": "+Z", "handedness": "right", "metres_per_ldu": 0.0004,
                     "ldraw_to_body": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]},
           "inertial": {"mass_kg": m, "center_of_mass_m": [0, 0, 0], "principal_axes_wxyz": [1.0, 0, 0, 0],
                        "diagonal_kg_m2": list(diag), "model": "analytic"},
           "material": {"density_kg_m3": ABS_DENSITY_, "friction": 0.5, "measured": False},
           "shapes": [{"kind": "annular_tube", "axis": "+Z", "pose": {"xyz": [0.0, 0, 0], "quat": [1.0, 0, 0, 0]},
                       "outer_radius_m": ro, "inner_radius_m": ri, "half_length_m": hl, "end_clip_planes": clips}],
           "provenance": {"fasttests": "wallcell"}}
    sc = Scene()
    sc.add(man, [0, 0, TABLE_Z + hl])
    try:
        w = sc.build()
    except Exception as e:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.05, "unit": "SKIP",
                "details": {"note": "build failed (needs #282 end_clip_planes): " + repr(e)[:160]}}
    return rest_check(sc, [0], seconds=3.0)


@scene("rolling_resistance_bar_30374_law_single", ["rolling", "analytic", "law"])
def _rolling_single():
    """LAW CHECK, NOT PHYSICAL TRUTH: tests the UNMEASURED rolling-resistance law (rolling.rs NOMINAL_M = 10 um,
    ROLLING_RESISTANCE_PLAN.md). Bar 30374 (cylinder r 1.6 mm, half-length 16 mm) lying on the table, axis along y,
    in pure rolling at omega = 50 rad/s (v = omega r along x). Gate: linear-fit deceleration over 0.1-1.0 s within
    +-5% of a = mu_r g / (r (1 + I/(m r^2))) = 40.9 mm/s^2 (solid cylinder). Rapier has no rolling resistance and is
    not the authority. A: spin_bar.py gives 40.5-41 mm/s^2 on 58f9539."""
    import glob
    f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json")[0]
    man = json.load(open(f))
    r, mu_r = 0.0016, 1.0e-5
    q = quat_axis([1, 0, 0], -math.pi / 2)          # body +z (cylinder axis) -> world +y
    sc = Scene()
    sc.add(man, [0.0, 0.016, TABLE_Z + r - 5e-6], q)   # rest depth = 5 um contact offset (no initial kick)
    w = sc.build()
    if not hasattr(w, "set_velocities"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 5.0, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities"}}
    omega = 50.0
    w.set_velocities([[omega * r, 0, 0, 0, omega, 0]])
    t, v = [], []
    for k in range(500):
        w.step(1)
        if (k + 1) * DT >= 0.1:
            t.append((k + 1) * DT); v.append(float(np.asarray(w.velocities())[0][0]))
    a_fit = -float(np.polyfit(t, v, 1)[0]) * 1e3
    a_law = mu_r * G / (r * 1.5) * 1e3
    err = abs(a_fit - a_law) / a_law * 100
    return result(err <= 5.0, err, 5.0, "% error of fitted deceleration vs mu_r law (40.9 mm/s^2)",
                  a_fit_mm_s2=a_fit, a_law_mm_s2=a_law, v_end_mm_s=v[-1] * 1e3)


ROLLING_SWEEPS = (112, 120, 128, 136, 144, 256)


@scene("rolling_resistance_bar_30374_law", ["rolling", "analytic", "law", "ensemble"])
def _rolling_sweep_ensemble():
    """SWEEP ENSEMBLE GATE (coordinator, replaces the single run, which passed at 128 sweeps by luck: 1.9%).
    Runs rolling_resistance_bar_30374_law_single in a fresh process at LEGOPHYS_SUBSTEP_SWEEPS = 112/120/128/136/
    144/256 (the engine reads the env once per process). Gate: |median a_fit - 40.87| / 40.87 <= 5% (the law's own
    tolerance, from the analytic target only). Spread (max - min) is REPORT. Recorded at commit: 0.6.12 median 43.75
    (+7.0%, spread 13.5), integ-0613-rc 45.94 (+12.4%), B rolling-live bc4ebd0c 44.86 (+9.8%, spread 6.7): all FAIL
    = known real high bias, assigned to B."""
    import subprocess, statistics, sys as _sys
    vals = {}
    for s in ROLLING_SWEEPS:
        env = dict(os.environ, LEGOPHYS_SUBSTEP_SWEEPS=str(s))
        p = subprocess.run([_sys.executable, os.path.join(HERE, "worker.py"), "rolling_resistance_bar_30374_law_single"],
                           capture_output=True, text=True, env=env, cwd=HERE, timeout=240)
        line = [l for l in p.stdout.splitlines() if l.startswith("FASTTESTS_RESULT ")]
        r = json.loads(line[-1][len("FASTTESTS_RESULT "):]) if line else {}
        if r.get("skipped"):
            return r
        vals[s] = r.get("details", {}).get("a_fit_mm_s2", float("nan"))
    a_law = 1.0e-5 * G / (0.0016 * 1.5) * 1e3
    med = statistics.median(vals.values())
    err = abs(med - a_law) / a_law * 100
    return result(err <= 5.0, err, 5.0, "% error of sweep-median a_fit vs mu_r law (40.9 mm/s^2)",
                  a_fit_by_sweeps=vals, median_mm_s2=med, spread_mm_s2=max(vals.values()) - min(vals.values()),
                  a_law_mm_s2=a_law)


# v13 table rim (data helper, helper/data/pile-generator-v13-rim @ 525eaef RIM / rim_boxes()): 4 static cuboids
# on the engine table's edge (table = fixed cuboid 400x400x10 mm half extents), outer faces |x|,|y| = 0.400,
# 5 mm thick (inner faces 0.395), z from the table plane (-0.003) to +0.012 (15 mm).
RIM_INNER = 0.395
RIM_BOXES = [((0.0025, 0.4, 0.0075), (sx * 0.3975, 0.0, 0.0045)) for sx in (1, -1)] + \
            [((0.4, 0.0025, 0.0075), (0.0, sy * 0.3975, 0.0045)) for sy in (1, -1)]


def _rim_world(sc):
    """legophys world = dynamic scene + the 4 rim walls via A's World.add_static_box(center_xyz, half_extents,
    wxyz, friction=None -> table material 1.0) (helper/physics-a/static-box 76a2d8b). None -> caller SKIPs."""
    w = sc.build()
    f = getattr(w, "add_static_box", None)
    if f is None:
        return None, "needs World.add_static_box (v13 rim)"
    for half, c in RIM_BOXES:
        f(list(c), list(half), [1.0, 0, 0, 0])
    return w, None


def _rim_rapier(sc, steps, velocities=None, record_every=10):
    """Rapier-Coulomb reference with the rim walls as fixed cuboids appended after the dynamic bodies."""
    import copy
    rs = copy.deepcopy(sc)
    n = len(sc.items)
    for k, (half, c) in enumerate(RIM_BOXES):
        rs.add(box(f"rim{k}", list(half), friction=1.0), list(c))   # table material, as legophys statics
    fr = oracles.rapier_run(rs, steps, fixed=tuple(range(n, n + 4)), record_every=record_every,
                            velocities=velocities, extra={"friction_model": "coulomb"})
    return np.array([f["bodies"][:n] for f in fr], float)


@scene("rim_bar_30374_rolls_into_rim", ["rim", "v13", "rolling", "rapier"])
def _():
    """v13 RIM. Bar 30374 (r 1.6 mm, axis along y) rolling at 0.3 m/s (+x) from x = 0.34 into the +x rim wall
    (inner face 0.395). 3 s. Gate: never passes the wall face by > 0.1 mm, ends on the
    table (z within 0.1 mm of rest, i.e. not on/over the 15 mm wall), and stops: final speed <= max(5 mm/s, 2x
    Rapier-Coulomb). Reference: Lego-scale Rapier, friction_model=coulomb, same walls as fixed cuboids (friction 1.0): 0.38 mm
    transient impact overlap, rebounds and rolls back at 14 mm/s (no rolling resistance in Rapier), ends at
    z = rest -0.002 mm -> speed limit 28 mm/s. static-box 76a2d8b: 0.007 mm past, stops at the face (v 0)."""
    import glob
    f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00745/pieces/30374.json")[0]
    man = json.load(open(f))
    r, v0 = 0.0016, 0.3
    z_rest = TABLE_Z + r - 5e-6
    sc = Scene()
    sc.add(man, [0.34, 0.0, z_rest], quat_axis([1, 0, 0], -math.pi / 2))
    vel = [[v0, 0, 0, 0, v0 / r, 0]]
    w, why = _rim_world(sc)
    if w is None:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": why}}
    w.set_velocities(vel)
    tr = Trace(w, int(3.0 / DT))
    x = tr.P[:, 0, 0]
    past = float((x + r - RIM_INNER).max() * 1e3)
    z_err = abs(float(tr.P[-1, 0, 2]) - z_rest) * 1e3
    v_end = float(np.linalg.norm(tr.V[-1, 0, :3]))
    on = bool(np.abs(tr.P[:, 0, :2]).max() <= RIM_INNER)
    det = dict(max_x_m=float(x.max()), final_x_m=float(x[-1]), final_z_err_mm=z_err, v_end_mm_s=v_end * 1e3,
               on_table_throughout=on)
    v_lim = 5e-3
    try:
        R = _rim_rapier(sc, int(3.0 / DT), velocities=vel)
        det.update(rapier_coulomb_past_mm=float((R[:, 0, 0] + r - RIM_INNER).max() * 1e3),
                   rapier_coulomb_final_x_m=float(R[-1, 0, 0]),
                   rapier_coulomb_v_end_mm_s=float(np.linalg.norm(R[-1, 0, 7:10]) * 1e3))
        v_lim = max(v_lim, 2 * det["rapier_coulomb_v_end_mm_s"] * 1e-3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    det["v_limit_mm_s"] = v_lim * 1e3
    ok = on and past <= 0.1 and z_err <= 0.1 and v_end <= v_lim
    return result(ok, past, 0.1, "mm past the rim inner face (and on table, z at rest, stopped)", **det)


@scene("rim_tube_79306f1_rests_against_rim", ["rim", "v13", "round", "rest", "rapier"])
def _():
    """v13 RIM. Round tube 79306-f1 (annulus r 2.0/1.2 mm, 16 mm) lying on the table, axis along y, its side
    touching the +x rim wall (inner face 0.395). 3 s. Gate: no creep (COM drift <= 0.05 mm over 0.1-3 s) and no
    wall penetration (x + R - 0.395 <= 0.01 mm). Rapier-Coulomb, walls as fixed cuboids: hi-res (tol 7.8e-8)
    drift 0.020 mm, penetration -0.005 mm (default-res 0.151 mm drift is annulus faceting)."""
    import glob
    f = glob.glob("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_740-779/seed_00740/pieces/79306-f1.json")[0]
    man = json.load(open(f))
    R_o = 0.002
    sc = Scene()   # shape axis is body +x; yaw 90 deg -> world +y
    sc.add(man, [RIM_INNER - R_o - 5e-6, 0.0, TABLE_Z + R_o - 5e-6], quat_axis([0, 0, 1], math.pi / 2))
    w, why = _rim_world(sc)
    if w is None:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.05, "unit": "SKIP",
                "details": {"note": why}}
    tr = Trace(w, int(3.0 / DT))
    win = tr.window(0.1)
    P = tr.P[win, 0, :3]
    drift = float(np.linalg.norm(P - P[0], axis=1).max() * 1e3)
    pen = float((tr.P[:, 0, 0] + R_o - RIM_INNER).max() * 1e3)
    det = dict(wall_penetration_mm=pen, max_overlap_mm=float(tr.O.max() * 1e3), final_x_m=float(tr.P[-1, 0, 0]))
    try:
        Rr = _rim_rapier(sc, int(3.0 / DT))
        det.update(rapier_coulomb_drift_mm=float(np.linalg.norm(Rr[5:, 0, :3] - Rr[5, 0, :3], axis=1).max() * 1e3),
                   rapier_coulomb_wall_penetration_mm=float((Rr[:, 0, 0] + R_o - RIM_INNER).max() * 1e3))
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(drift <= 0.05 and pen <= 0.01, drift, 0.05, "mm COM drift 0.1-3 s (and wall penetration <= 0.01 mm)",
                  **det)


def _gen_frame_world(attempt, frame):
    """A's gen_replay.py construction: poses at recorded frame F, finite-difference velocities F->F+1,
    unspawned parts parked far away."""
    d = json.load(open(os.path.join(attempt, "pile.json")))
    z = np.load(os.path.join(attempt, "generation-poses.npz"))
    P, Tm = z["poses_xyzwxyz"], z["time_s"]

    def qmul(a, c):
        w1, x1, y1, z1 = a; w2, x2, y2, z2 = c
        return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
    sc, vel = Scene(), []
    for k, pl in enumerate(d["plan"]):
        m = json.load(open(os.path.join(attempt, "..", "pieces", pl["part_id"] + ".json")))
        p, q = P[frame, k], P[frame + 1, k]
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
            sc.add(m, [5.0 + k, 5.0, 1.0], [1, 0, 0, 0]); vel.append([0] * 6); continue
        h = Tm[frame + 1] - Tm[frame]
        dq = qmul(q[3:], p[3:] * np.array([1, -1, -1, -1]))
        if dq[0] < 0:
            dq = -dq
        ang = 2 * np.arctan2(np.linalg.norm(dq[1:]), dq[0])
        ax = dq[1:] / (np.linalg.norm(dq[1:]) + 1e-30)
        sc.add(m, p[:3], p[3:]); vel.append(list((q[:3] - p[:3]) / h) + list(ax * ang / h))
    return sc, vel, [pl["part_id"] for pl in d["plan"]]


def _formation_depth(att, frame, pair, ticks, limit):
    sc, vel, _ = _gen_frame_world(att, frame)
    w = sc.build()
    if not hasattr(w, "set_velocities"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": limit, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities"}}
    w.set_velocities(vel)

    def depth():
        return max([-g for a, c, g in w.current_contacts() if {a, c} == set(pair)] + [0.0]) * 1e3
    worst = depth()
    for _k in range(ticks // 50):
        w.step(50); worst = max(worst, depth())
    d = depth()
    return result(d <= limit, d, limit, "mm pair %d-%d depth after %d ticks (formation)" % (pair + (ticks,)),
                  worst_mm=worst)


@scene("b860_s882_sink_formation", ["overlap", "sink", "formation"])
def _():
    """GATE (formation). Production batch_860 seed 882: u568 (#30) <-> 10202p01 (#36) sinks to 1.69 mm
    (DEPENETRATION at tick 12000 / end). Rebuilt from generation-poses.npz frame 136 (B's gen_pair_replay.py =
    A's gen_replay construction), 600 ticks. Gate: final u568-10202p01 depth <= 0.05 mm. Needs set_velocities.
    0.6.9 FAIL 0.380 mm (worst 0.415, still sinking); af166cc PASS 0.005 mm (worst 0.412)."""
    return _formation_depth("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_860-899/"
                            "seed_00882/failed_attempt_s882_0001", 136, (30, 36), 600, 0.05)


@scene("b860_s868_cylcap_sink_formation", ["overlap", "sink", "formation"])
def _():
    """GATE (formation). Production batch_860 seed 868: u9386 (#51) lands flat on 0902's (#12) hull face and sinks
    to 1.62 mm (recording frames 178-183, t 6.27-6.44 s; s637 cyl-cap class, A). Rebuilt from frame 177, 500
    ticks. Gate: FINAL 0902-u9386 depth <= 0.05 mm (max reaches 0.14 mm transiently on af166cc; not gated).
    A: 267dafb 1.643 mm (reproduces), af166cc 0.000 mm. Here: 0.6.9 FAIL 1.624 mm, af166cc PASS 0.000."""
    return _formation_depth("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_860-899/"
                            "seed_00868/failed_attempt_s868_0001", 177, (12, 51), 500, 0.05)


@scene("b780_s793_bar_wedge_end", ["overlap", "wedge", "report_only", "slow"])
def _():
    """REPORT (end state): s793 pile.json final poses + velocities, 100 ticks; 0903-2705 overlap (1.67 mm recorded,
    persistent f32-parry-manifold wedge). The formation variant gates."""
    att = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_780-819/seed_00793/failed_attempt_s793_0001"
    pj = json.load(open(os.path.join(att, "pile.json")))
    sc = Scene()
    for pl, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
        sc.add(json.load(open(os.path.join(att, "..", "pieces", pl["part_id"] + ".json"))), ps[:3], ps[3:])
    w = sc.build()
    if hasattr(w, "set_velocities"):
        w.set_velocities(pj["final_velocities"])
    w.step(100)
    o = max([-g for a, c, g in w.current_contacts() if {a, c} == {48, 74}] + [0.0]) * 1e3
    return result(o <= 0.1, o, 0.1, "mm 0903-2705 overlap after 100 ticks (end state)")


@scene("b780_s793_bar_wedge_formation", ["overlap", "wedge", "slow"])
def _():
    """GATE (formation). Production batch_780 seed 793: 0903 <-> 2705 (bar) wedge, 1.67 mm persistent at the end.
    Rebuilt from generation-poses.npz frame 276 (A's gen_replay.py construction: finite-difference velocities,
    unspawned parts parked), 400 ticks. Gate: final 0903-2705 overlap <= 0.1 mm. A: 7547731 0.487 mm, bar-face
    58f9539 0.005 mm. Needs set_velocities."""
    att = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v12b-069-list26/batch_780-819/seed_00793/failed_attempt_s793_0001"
    sc, vel, names = _gen_frame_world(att, 276)
    i, j = names.index("0903") + 1, names.index("2705") + 1
    w = sc.build()
    if not hasattr(w, "set_velocities"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": "needs World.set_velocities"}}
    w.set_velocities(vel)
    worst = 0.0
    for _k in range(400):
        w.step(1)
        worst = max([worst] + [-g for a, c, g in w.current_contacts() if {a, c} == {i, j}])
    o = max([-g for a, c, g in w.current_contacts() if {a, c} == {i, j}] + [0.0]) * 1e3
    return result(o <= 0.1, o, 0.1, "mm final 0903-2705 overlap after 400 ticks", worst_mm=worst * 1e3)


@scene("s401_mid_cut_24299p01", ["solver", "extracted", "rapier", "triage"])
def _():
    """Root-cause triage SOLVER case, minimal: v11 s401 at tick 12000 (0.6.7 snapshot, exported portable with
    velocities). 24299p01 (#89) + 2 contact partners free with their recorded velocities, the contact ring
    (10 bodies) frozen, real table. 0.6.7 moves 24299p01 3.4 mm in the 2nd second; Lego-scale Rapier 0.000 mm.
    Needs World.set_velocities (A's API); without it the scene starts at rest and reports so."""
    spec = json.load(open(os.path.join(HERE, "states", "s401_mid_cut.json")))
    st = load_state(os.path.join(HERE, "states", spec["state"]))
    sc, ids, _ = extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"], keep_velocity=True)
    w = sc.build()
    has_v = hasattr(w, "set_velocities")
    if not has_v:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": "wheel lacks World.set_velocities; the repro needs the recorded velocities"}}
    w.set_velocities(sc.velocities)
    i = ids[spec["target"]]
    for k in range(40):
        w.step(25)
        if k == 19:
            p0 = np.array(w.poses())[i, :3]
            m = 0.0
        if k >= 20:
            m = max(m, float(np.linalg.norm(np.array(w.poses())[i, :3] - p0)))
    det = {"velocities_applied": has_v}
    try:
        fr = oracles.rapier_run(sc, 1000, record_every=25, velocities=sc.velocities)
        R = np.array([f["bodies"][i][:3] for f in fr])
        h = len(R) // 2
        det["rapier_mm"] = float(np.linalg.norm(R[h:] - R[h], axis=1).max() * 1e3)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    return result(m * 1e3 < 0.1, m * 1e3, 0.1, "mm mover motion in 2nd second", **det)


@scene("s110_squeeze_3070bph1", ["squeeze", "extracted"])
def _():
    """s110 tick 15000 (F4e build state) target 93 (3070bph1) clamped by 0904 walls, cold start.
    Must not build up and launch: max speed bounded, small displacement."""
    st = load_state(f"{HERE}/states/s110_tick15000.json")
    sc, ids, frozen = extract(st, [93], radius=0.003)
    w = sc.build()
    tr = Trace(w, int(4.0 / DT), every=2)
    i = ids[93]
    vmax = tr.speed(i)
    disp = tr.drift(i, 0.0) * 1e3
    ok = vmax < 0.05 and disp < 0.5
    return result(ok, vmax, 0.05, "m/s max speed", displacement_mm=disp, max_spin=tr.spin(i),
                  max_overlap_mm=float(tr.O.max() * 1e3), frozen=len(frozen))


# Reference-backed limits (coordinator rule): for every rapier-held scene the gate limit is
# max(base limit, 2 x Coulomb-Rapier reference motion of the same quantity), so a gate never demands
# more than the Coulomb reference achieves (2x margin). References in coulomb_ref.json (Lego-scale
# Rapier, friction_model=coulomb, measured on 0.6.9's suite run / the triage RC column).
def _apply_coulomb_limits():
    path = os.path.join(HERE, "coulomb_ref.json")
    if not os.path.exists(path):
        return
    ref = json.load(open(path))
    for name, refmm in ref.items():
        if name not in SCENES:
            continue
        fn, tags = SCENES[name]

        def wrapped(fn=fn, refmm=refmm):
            r = fn()
            if not isinstance(r, dict) or r.get("skipped") or r.get("error"):
                return r
            try:
                base = float(r["limit"]); m = float(r["metric"])
            except Exception:
                return r
            lim = max(base, 2.0 * float(refmm))
            d = r.setdefault("details", {})
            d.update(base_limit=base, coulomb_ref_mm=float(refmm))
            if lim != base:
                r["limit"] = lim
                speed_ok = float(d.get("max_speed", 0.0) or 0.0) < 1.0
                r["passed"] = bool(m < lim and (r["passed"] or speed_ok))
            return r
        wrapped.__doc__ = (fn.__doc__ or "") + f" [limit = max(base, 2 x Coulomb-Rapier {refmm:.3g} mm)]"
        SCENES[name] = (wrapped, tags)


# ---------------------------------------------------------------- stress-robust (adversarial)

def _flat_drop(speed, seconds=0.5):
    """1x1-footprint brick falling flat at `speed` m/s from 3 cm onto the table."""
    sc = Scene()
    sc.add(box("b", [0.004, 0.004, 0.0016]), [0, 0, 0.03])
    w = sc.build()
    w.set_velocities([[0, 0, -speed, 0, 0, 0]])
    tr = Trace(w, int(seconds / DT), every=1)
    rest = TABLE_Z + 0.0016
    zend = float(tr.P[-1, 0, 2])
    pen = float(tr.O.max()) * 1e3
    err = abs(zend - rest) * 1e3
    return result(err < 0.05 and pen < 1.0, err, 0.05, "mm end height error", z_end_m=zend,
                  max_overlap_mm=pen)


@scene("stress_table_tunnel_30ms", ["stress", "analytic"])
def _():
    """T1: 30 m/s (60 mm/step) flat drop must stop on the table (0.6.11 exits through it)."""
    return _flat_drop(30.0)


@scene("stress_table_tunnel_12ms", ["stress", "analytic"])
def _():
    """T1: 12 m/s, the lowest speed that tunnelled on 0.6.11 (24 mm/step > 20 mm slab)."""
    return _flat_drop(12.0)


def _pillars(ratio, seconds=3.0, settle=0.1):
    """Heavy 80x80x8 mm plate on five 4x4x3.2 mm ABS pillars; ratio = plate/pillar mass."""
    pillar = box("p", [0.002, 0.002, 0.0016])
    dens = ratio * (0.004 * 0.004 * 0.0032 * ABS_DENSITY_) / (0.08 * 0.08 * 0.008)
    sc = Scene()
    for x, y in [(-0.035, -0.035), (0.035, -0.035), (-0.035, 0.035), (0.035, 0.035), (0, 0)]:
        sc.add(pillar, [x, y, TABLE_Z + 0.0016])
    sc.add(box("heavy", [0.04, 0.04, 0.004], density=dens), [0, 0, TABLE_Z + 0.0072 + 1e-6])
    return rest_check(sc, range(6), seconds=seconds, settle=settle)


# list-v26 worst heavy/light pair: 648 Baseplate 16x32 (59.2 g) / 2705 pin (0.024 g) = 2492.
for _r in (500, 1000, 2500):
    scene(f"stress_mass_ratio_{_r}", ["stress", "report_only"])(lambda r=_r: _pillars(r))


@scene("stress_mass_ratio_5000", ["stress", "analytic"])
def _():
    """5000:1 (2x the catalog worst case). The load-on transient pushes the pillars ~20 um into the table and
    tilts them ~0.07 deg in the first 0.1 s; PGS recovers them to slop depth by ~0.5 s (0.6.18: 0.04 deg residual,
    the same as 2500). Coordinator: gate the end state (drift/tilt measured after a 0.5 s settle); the transient
    peak (from t = 0) is logged, report-only."""
    r = _pillars(5000, settle=0.5)
    pk = _pillars(5000, seconds=0.5, settle=0.0)
    r.setdefault("details", {}).update(transient_tilt_deg=pk["details"]["tilt_deg"],
                                       transient_max_overlap_mm=pk["details"]["max_overlap_mm"],
                                       transient_drift_mm=pk["metric"])
    return r


def _wall_hit(speed, edge, seconds=0.3):
    """Brick sliding at `speed` m/s into a 5 mm static wall (World.add_static_box)."""
    sc = Scene()
    if edge:
        sc.add(box("b", [0.004, 0.004, 0.0016]), [-0.05, 0, TABLE_Z + 0.004 + 1e-4], quat_axis([1, 0, 0], math.pi / 2))
    else:
        sc.add(box("b", [0.004, 0.004, 0.0016]), [-0.05, 0, TABLE_Z + 0.0016 + 1e-4])
    w = sc.build()
    if not hasattr(w, "add_static_box"):
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.0, "unit": "SKIP",
                "details": {"reason": "no World.add_static_box in this build"}}
    w.add_static_box([0.0, 0, TABLE_Z + 0.01], [0.0025, 0.03, 0.01], [1, 0, 0, 0], None)
    w.set_velocities([[speed, 0, 0, 0, 0, 0]])
    tr = Trace(w, int(seconds / DT), every=1)
    xmax = float(tr.P[:, 0, 0].max()) * 1e3
    # wall face at x = -2.5 mm; brick half-length 4 mm => contact centre x = -6.5 mm
    return result(xmax < -6.0, xmax, -6.0, "mm max brick x (wall face -2.5, contact at -6.5)",
                  max_overlap_mm=float(tr.O.max()) * 1e3)


for _v in (5, 30):
    scene(f"stress_static_wall_{_v}ms_flat", ["stress", "analytic", "static_box"])(lambda v=_v: _wall_hit(v, False))
    scene(f"stress_static_wall_{_v}ms_edge", ["stress", "analytic", "static_box"])(lambda v=_v: _wall_hit(v, True))


@scene("stress_phantom_3003_on_stud_tops", ["stress", "overlap", "catalog"])
def _():
    """P1: 3003 resting on the stud tops of a 3003, offset (4,2) mm (poses from a live drop, tick 6).
    The cold overlap query (generator gate) reported 4.46 mm from a parry cylinder-cuboid phantom row;
    the true touch is 3e-7 mm (+-1 um pose changes give 0.001 mm)."""
    m = catalog("3003")
    P = [[-1.8649208217811743e-14, 3.473842378412547e-14, 0.006600000381482957, 1.0, -1.8018431488573751e-12,
          -9.820743833590924e-13, 4.091440469388038e-14],
         [0.004000000129512661, 0.001999999154448929, 0.017800002024500567, 0.9999999999999936,
          1.1233339195376069e-07, 1.3597380571735672e-08, 3.5140855774777075e-10]]
    sc = Scene()
    for p in P:
        sc.add(m, p[:3], p[3:])
    w = sc.build()
    depth = max_overlap(w) * 1e3
    return result(depth < 0.1, depth, 0.1, "mm cold overlap at rest on stud tops")


@scene("stress_lost_brick_extreme_speculative", ["stress", "invariant"])
def _():
    """L1: s14 bodies at ~1e9 mm moving 1e8 m/s / 3e9 rad/s (states/s14_lost_brick_t194.json). A speculative
    row 2.9e9 mm long used A's point for B's arm; n.K.n cancelled negative, PGS diverged and the pose went NaN
    ('lost brick' EngineError on 0.6.11 defaults). Gate: 20 steps, no EngineError, all poses finite."""
    st = json.load(open(os.path.join(HERE, "states", "s14_lost_brick_t194.json")))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(b["manifest"], p[:3], p[3:])
    w = sc.build()
    w.set_velocities([b["vel"] for b in st["bodies"]])
    try:
        w.step(20)
    except Exception as e:  # legophys.EngineError
        return result(False, 1.0, 0.5, "1 = EngineError/non-finite", error=str(e)[:200])
    ok = bool(np.isfinite(np.asarray(w.poses())).all())
    return result(ok, 0.0 if ok else 1.0, 0.5, "1 = EngineError/non-finite")



@scene("stress_deep_interlock_60235p01_3456", ["stress", "overlap", "depenetrate", "catalog"])
def _():
    """D1: 60235p01 spawned 7.4 mm inside 3456 (random-pair tube probe, seed 1; an invalid spawn, as a user/arm
    /restore can make). Its convex sub-pairs give opposing deep normals (+z/-z): per-witness projections cancel,
    overlap held 6-8 mm for 400 ticks, then the warm squeeze ratcheted to a 30 m/s launch (0.6.11 too).
    Gate: after 0.6 s cold overlap < 0.1 mm and both bodies slower than 2 m/s for the whole run."""
    ma = json.load(open(f"{CATALOG}/60235p01/d9550db931cf2fcd1688.json"))
    mb = json.load(open(f"{CATALOG}/3456/6619f2bfe29523efd0ca.json"))
    sc = Scene()
    sc.add(ma, [0, 0, 0.03], [-0.5614261865779547, -0.26951789525298914, -0.00262094545124415, 0.7005849156202612])
    sc.add(mb, [0.0021715326336751075, -0.001520184920431923, 0.07],
           [-1.525819468690994, -0.7123524072148611, 1.432538269682198, 0.48678204726485924])
    w = sc.build()
    spin = [0, 0, 0, 0.9033482576005127, -20.112110878129506, 13.793769029219916]
    w.set_velocities([spin, spin])
    vmax = 0.0
    for _t in range(300):
        w.step(1)
        vmax = max(vmax, float(np.linalg.norm(np.asarray(w.velocities())[:, :3], axis=1).max()))
    depth = max_overlap(w) * 1e3
    return result(depth < 0.1 and vmax < 2.0, depth, 0.1, "mm cold overlap after 0.6 s", vmax_ms=vmax)


@scene("static_catalog_part_matches_heavy_body", ["stress", "static_part", "catalog"])
def _():
    """World.add_static_catalog_part: 3001 dropped 23.4 mm onto a 3003 that is (a) a static catalog part,
    (b) a dynamic 3003 of 10000x mass. A static part must behave like an immovable body: same rest height
    (+-0.1 mm), never moves, no overlap > 0.05 mm, cold contacts report its static id. SKIP without the API."""
    import legophys
    if not hasattr(legophys.World, "add_static_catalog_part"):
        return result(True, float("nan"), 0.1, "SKIP")
    mb, mt = catalog("3003"), catalog("3001")
    base_xyz, top_xyz = [0, 0, TABLE_Z + 0.0096], [0, 0, TABLE_Z + 0.033]
    w = legophys.World.from_catalog_part(json.dumps(mt), xyz=top_xyz, wxyz=[1, 0, 0, 0])
    sid = w.add_static_catalog_part(json.dumps(mb), base_xyz, [1, 0, 0, 0])
    w.step(500)
    z_static = w.poses()[0][2] * 1e3
    ids = {a for a, _, _ in w.current_contacts()}
    depth = max_overlap(w) * 1e3
    heavy = json.loads(json.dumps(mb))
    heavy["inertial"]["mass_kg"] *= 1e4
    heavy["inertial"]["diagonal_kg_m2"] = [v * 1e4 for v in heavy["inertial"]["diagonal_kg_m2"]]
    h = legophys.World.from_catalog_part(json.dumps(heavy), xyz=base_xyz, wxyz=[1, 0, 0, 0])
    h.add_catalog_part(json.dumps(mt), top_xyz, [1, 0, 0, 0])
    h.step(500)
    z_heavy = h.poses()[1][2] * 1e3
    err = abs(z_static - z_heavy)
    ok = err < 0.1 and depth < 0.05 and sid in ids and w.static_catalog_parts()[0][1] == base_xyz
    return result(ok, err, 0.1, "mm rest height |static - 1e4x heavy dynamic|", z_static=z_static, z_heavy=z_heavy,
                  overlap_mm=depth, reported_ids=sorted(ids))


@scene("rim_corner_6141_slide_2ms", ["rim", "v13", "round", "impact", "rapier"])
def _():
    """Rim fuzz (rim_fuzz.py seed 3 #27): round plate 6141 sliding at 2 m/s into the +x wall near the corner,
    oblique (vy 0.84 m/s). The wall-friction impulse spins it to ~260 rad/s in the impact tick; the curved rim
    rotates ~0.5 rad within one step, so the linearised speculative row under-predicts and the cold rim overlap
    peaks at 1.07 mm (Rapier-Coulomb, same walls: 1.59 mm at frame 9). Gate: never leaves the table
    (|x|,|y| <= rim inner face), ends at rest on the table, peak rim overlap <= max(0.1, 1.25 x Rapier)."""
    m = catalog("6141")
    x0 = [0.35944738907715196, 0.35944738907715196, 0.0035526109228480422]
    q0 = [-0.6882198713351366, -0.04905776345115868, 0.5670522923510898, 0.4498871439416694]
    vel = [[1.8161528437661116, 0.837609006685259, 0.0, 0, 0, 0]]
    sc = Scene()
    sc.add(m, x0, q0)
    w, why = _rim_world(sc)
    if w is None:
        return {"passed": False, "skipped": True, "metric": float("nan"), "limit": 0.1, "unit": "SKIP",
                "details": {"note": why}}
    w.set_velocities(vel)
    deep, inside = 0.0, True
    for _t in range(600):
        w.step(1)
        p = w.poses()[0]
        inside = inside and max(abs(p[0]), abs(p[1])) <= RIM_INNER
        deep = max([deep] + [-g * 1e3 for a, b, g in w.current_contacts() if a >= 1_000_000])
    v_end = float(np.linalg.norm(np.asarray(w.velocities()[0])[:3]))
    det = dict(v_end_mm_s=v_end * 1e3, inside=inside)
    lim = 0.1
    try:
        R = _rim_rapier(sc, 300, velocities=vel, record_every=1)
        rd = 0.0
        for t in range(R.shape[0]):
            s2 = Scene()
            s2.add(m, list(R[t, 0, :3]), list(R[t, 0, 3:7]))
            w2, _ = _rim_world(s2)
            rd = max([rd] + [-g * 1e3 for a, b, g in w2.current_contacts() if a >= 1_000_000])
        det["rapier_coulomb_peak_overlap_mm"] = rd
        lim = max(0.1, 1.25 * rd)
    except Exception as e:
        det["rapier_error"] = repr(e)[:200]
    ok = inside and v_end < 0.005 and deep <= lim
    return result(ok, deep, lim, "mm peak rim overlap (and on table, at rest)", **det)


# ---- Standing projection-work gate (coordinator: no positive F4 projection work at rest) ----------------------
# Per-body W_proj = sum over the ledger's pose_corrections of m g dz (the PE the position projection injects),
# accumulated per 0.5 s window. A resting pile must not be lifted by projection: every body's net W_proj per
# window must stay within floating-point noise. KNOWN-OPEN (report_only) until B's split-impulse F4 lands:
# rc-0615 projects persistent press-fit / skin overlap every tick (s1161 stud press fit, s1334 rocking, s1433 lift).
ENERGY_GAIN_LIMIT_J = 1e-9   # 1 nJ pile-total per 0.5 s (fp/integration noise; s1161 projection pumps ~50 nJ)


def _quat_mat(q):
    a, b_, c, d = q
    return np.array([[1-2*(c*c+d*d), 2*(b_*c-d*a), 2*(b_*d+c*a)], [2*(b_*c+d*a), 1-2*(b_*b_+d*d), 2*(c*d-b_*a)],
                     [2*(b_*d-c*a), 2*(c*d+b_*a), 1-2*(b_*b_+c*c)]])


def _pile_energy(w, mans):
    """Total mechanical energy (J) of all pile bodies: translational + rotational KE + m g z_com."""
    P, V = np.asarray(w.poses(), float), np.asarray(w.velocities(), float)
    e = 0.0
    for i, m in enumerate(mans):
        inr = m["inertial"]; R = _quat_mat(P[i, 3:]); Rp = R @ _quat_mat(inr["principal_axes_wxyz"])
        Iw = Rp @ np.diag(inr["diagonal_kg_m2"]) @ Rp.T
        zc = (R @ np.asarray(inr["center_of_mass_m"]) + P[i, :3])[2]
        e += 0.5 * inr["mass_kg"] * V[i, :3] @ V[i, :3] + 0.5 * V[i, 3:] @ Iw @ V[i, 3:] + inr["mass_kg"] * G * zc
    return e


def _wproj_gate(w, mans, seconds, window=0.5):
    """Coordinator criterion (replaces W_proj <= fp, which a correct overlap removal cannot meet): with no external
    work, the pile's total mechanical energy must not increase over any 0.5 s window beyond fp noise. Per-body
    F4 projection work W_proj (sum m g dz of the ledger's pose_corrections) is recorded as attribution."""
    masses = [m["inertial"]["mass_kg"] for m in mans]
    w.configure_impulse_ledger(True)
    nwin = max(1, round(seconds / window)); per = round(window / w.dt)
    worst = (-np.inf, None); total = {}; gains = []
    # Creep displacement (coordinator): friction can dissipate projection work inside a window, so pumping must
    # also show up as motion. Per-body COM path (mm) sampled at 30 fps over [1 s, 2 s] (after a 1 s transient).
    t_from, t_to, stride = round(1.0 / w.dt), round(2.0 / w.dt), max(1, round(1.0 / 30.0 / w.dt))
    coms = []; tick = 0

    def com_now():
        P = np.asarray(w.poses(), float)
        return np.array([_quat_mat(P[i, 3:]) @ np.asarray(m["inertial"]["center_of_mass_m"]) + P[i, :3]
                         for i, m in enumerate(mans)])
    for k in range(nwin):
        e0 = _pile_energy(w, mans)
        for _ in range(per):
            if t_from <= tick <= t_to and (tick - t_from) % stride == 0:
                coms.append(com_now())
            w.clear_impulse_ledger(); w.step(1); tick += 1
            for pc in w.impulse_ledger(None)["last_native_interval"]["pose_corrections"]:
                b = pc["endpoint"].get("body_id")
                if b is None or b < 1 or b > len(masses):
                    continue
                total[b] = total.get(b, 0.0) + masses[b - 1] * G * float(pc["com_translation_world_m"][2])
        gain = _pile_energy(w, mans) - e0
        gains.append(gain)
        if gain > worst[0]:
            worst = (gain, k)
    if t_from <= tick <= t_to and (tick - t_from) % stride == 0:
        coms.append(com_now())
    w.configure_impulse_ledger(False)
    top = sorted(total.items(), key=lambda kv: -kv[1])[:3]
    creep = {}
    if len(coms) >= 2:
        path = np.linalg.norm(np.diff(np.stack(coms), axis=0), axis=2).sum(axis=0) * 1e3   # mm per body
        order = np.argsort(-path)[:3]
        creep = dict(creep_max_path_mm=float(path[order[0]]), creep_samples=len(coms),
                     creep_top_path_mm=[[int(i) + 1, float(path[i])] for i in order])
    return result(worst[0] <= ENERGY_GAIN_LIMIT_J, worst[0], ENERGY_GAIN_LIMIT_J,
                  "J max pile mechanical-energy gain per 0.5 s window", worst_window=worst[1],
                  window_gains_J=[float(g) for g in gains], wproj_top_total_J=[[int(b), float(v)] for b, v in top],
                  seconds=seconds, **creep)


def _pile_json_world(att, warm=True):
    pj = json.load(open(f"{att}/pile.json")); pieces = os.path.join(os.path.dirname(att), "pieces")
    mans = [json.load(open(f"{pieces}/{p['part_id']}.json")) for p in pj["plan"]]
    sc = Scene()
    for m, ps in zip(mans, pj["final_poses_xyzwxyz"]):
        sc.add(m, ps[:3], ps[3:])
    w = sc.build()
    for g in pj.get("static_geometry", []):
        w.add_static_box(g["pos"], g["half_size"], g["quat"], None)
    for c_, h_ in ((pj.get("scene") or {}).get("rim") or {}).get("boxes", []):
        w.add_static_box([float(v) for v in c_], [float(v) for v in h_], [1., 0., 0., 0.])
    if warm and "final_velocities" in pj:
        w.set_velocities([list(v) for v in pj["final_velocities"]])
    return w, mans


@scene("wproj_rest88", ["projection", "energy", "pile", "slow", "report_only"])
def _():
    """KNOWN-OPEN standing gate: per-body F4 projection work W_proj <= 1 pJ per 0.5 s on the s203 tick-14000
    pile (88 bodies, rest88) rebuilt cold, 2 s after 50 warm-up ticks."""
    st = load_state(f"{HERE}/states/s203_tick14000.json")
    sc = Scene(); mans = []
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; m = json.load(open(b["manifest_path"])); mans.append(m)
        sc.add(m, p[:3], p[3:])
    w = sc.build(); w.step(50)
    return _wproj_gate(w, mans, 2.0)


@scene("wproj_s1161_pressfit_creep", ["projection", "energy", "pile", "slow", "report_only"])
def _():
    """KNOWN-OPEN standing gate: s1161 (v13 batch_1150-1189 seed 1161 attempt 1) cold rebuild from pile.json final
    poses/velocities. rc-0615: the persistent -57 um stud press fit 68297 leaf 57 / 26603p04 tube leaf 9 is projected
    every tick and ratchets the cluster (static under LEGOPHYS_DIAG_NO_PROJ). 2 s from t = 2 s."""
    w, mans = _pile_json_world(f"{_V13}/batch_1150-1189/seed_01161/failed_attempt_s1161_0001")
    w.step(1000)
    return _wproj_gate(w, mans, 2.0)


@scene("wproj_s1334_rocking", ["projection", "energy", "pile", "slow", "report_only"])
def _():
    """KNOWN-OPEN standing gate: s1334 (v13-0613 batch_1310-1349 seed 1334 attempt 1) cold from final poses with ZERO
    velocities (B's ZERO_VEL); body 31 (engine 32) rocks on projection (B: W_proj ~ +205 nJ / s). 2 s from tick 0."""
    w, mans = _pile_json_world("/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/"
                               "batch_1310-1349/seed_01334/failed_attempt_s1334_0001", warm=False)
    return _wproj_gate(w, mans, 2.0)

import mass_ratio as _mass_ratio
_mass_ratio.register(SCENES)

@scene("wproj_s1433_warm_rocking", ["projection", "energy", "pile", "slow", "report_only"])
def _():
    """System-energy scene on a WARM rocking pile (coordinator: system energy discriminates on warm rocking, not on
    cold ZERO_VEL scenes). s1433 (v13-0613 batch_1430-1469 seed 1433 pile_0001) replayed from its spawn plan on 0.6.16
    with B's s1433_replay.py and saved (format 8) at t = 12.6 s. Body 90 (5065, engine id 91) is still rocking there
    on 0.6.16 (|w| 0.2-1.2 rad/s at 12.1-14.1 s, at rest from 14.28 s), so it differs from the 0.6.13 recording.
    2 s from the snapshot."""
    import legophys
    R = "/mnt/dockyard/lego-robot-data/outputs/physics-stress-robust/s1433-warm/"
    D = "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v13-0613-list26/batch_1430-1469/seed_01433"
    w = legophys.World.restore(open(R + "s1433_t12p6_v0616.snapshot", "rb").read())
    plan = json.load(open(f"{D}/pile_0001/pile.json"))["plan"]
    ids = {int(k): v for k, v in json.load(open(R + "s1433_t12p6_v0616.snapshot.ids.json")).items()}
    by_id = sorted((v, k) for k, v in ids.items())
    mans = [json.load(open(f"{D}/pieces/{plan[k]['part_id']}.json")) for _v, k in by_id]
    return _wproj_gate(w, mans, 2.0)


def _pick_regression(case, arm_dt):
    def fn():
        import pick_regression
        return pick_regression.run(case, arm_dt)
    fn.__doc__ = (f"PICK-PLACE REGRESSION {case} at arm dt {arm_dt * 1e3:g} ms (pick_regression.py): recorded q* replay "
                  "on the fixed sparse pile; gates system_excess <= +1 uJ over transport, COM climb in jaw <= 0.5 mm, "
                  "jaw rotation <= 5 deg, placed. s63 under the legacy 0.5 mm arm rolling + 5 mm arm torsion: +421.7 uJ, "
                  "14.4 mm climb, 180 deg flip (FAIL).")
    return fn


for _c in ("s63", "s62"):
    for _dt, _tag in ((0.002, "2ms"), (0.0005, "0p5ms")):
        SCENES[f"pick_place_{_c}_jaw_energy_{_tag}"] = (_pick_regression(_c, _dt), ("arm", "grasp", "pile", "energy", "slow"))


@scene("s1860_3005pwc_knife_edge_wobble", ["settle", "warm_start", "restore", "slow"])
def _():
    """s1860 3005pwc knife-edge lossless wobble (warm-start spring); see s1860_regression.py for gates/fixture.
    (impacts helper/impacts/s1860-regression b3c9239; scene + fixture only, its diag switches not taken)"""
    import s1860_regression
    return s1860_regression.run()


_apply_coulomb_limits()
