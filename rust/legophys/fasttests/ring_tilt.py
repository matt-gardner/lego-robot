"""Box plate resting on the end rings of two upright annular tubes whose heights differ so the plate sits at a
fixed tilt (s536 skirt-on-tube geometry). Reports plate drift (0.5-2.5 s), deepest overlap and contact-method
switches on the plate-env pair. usage: python ring_tilt.py [tilts_deg...]"""
import json, math, os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene, box, quat_axis, TABLE_Z
from frozen import env_manifest, PLATE_HALF_Z

RO, RI, HL = 0.0024, 0.0016, 0.004      # tube outer/inner radius, half length
L = 0.016                               # tube centre spacing (x)
PH = (0.012, 0.006, 0.0008)             # plate half extents


def build(tilt_deg, gap=2e-6):
    th = math.radians(tilt_deg)
    base = TABLE_Z + 2 * PLATE_HALF_Z
    dz = L * math.tan(th)
    tubes = []
    for x, extra in ((-L / 2, 0.0), (L / 2, dz)):
        tubes.append({"kind": "annular_tube", "axis": "+Z", "pose": {"xyz": [x, 0.0, base + HL + extra], "quat": [1.0, 0, 0, 0]},
                      "outer_radius_m": RO, "inner_radius_m": RI, "half_length_m": HL + extra if False else HL, "end_clip_planes": []})
    # tube 2 must reach the table: lengthen by dz/2 each side -> simpler: raise it on a box pedestal
    ped = {"kind": "box", "pose": {"xyz": [L / 2, 0.0, base + dz / 2], "quat": [1.0, 0, 0, 0]},
           "half_extents_m": [RO, RO, max(dz / 2, 1e-6)]}
    tubes[1]["pose"]["xyz"][2] = base + dz + HL
    shapes = tubes + ([ped] if dz > 2e-6 else [])
    env = env_manifest(shapes, plate_centre_xy=(0.0, 0.0), plate_half_xy=(0.03, 0.03))
    q = quat_axis([0, 1, 0], -th)  # +x end up
    R = np.array([[math.cos(th), 0, -math.sin(th)], [0, 1, 0], [math.sin(th), 0, math.cos(th)]])
    n = R @ np.array([0, 0, 1.0])
    # plate centre so that the highest ring rim point is `gap` below the plate bottom plane
    best = -1e9
    for (cx, top) in ((-L / 2, base + 2 * HL), (L / 2, base + dz + 2 * HL)):
        for a in np.linspace(0, 2 * math.pi, 721):
            p = np.array([cx + RO * math.cos(a), RO * math.sin(a), top])
            best = max(best, n @ p)
    c = n * (best + gap + PH[2])  # plane n.x = best+gap is the bottom face; centre PH[2] above it along n
    c = c + (np.array([0.0, 0, 0]) - n * (n @ np.array([0.0, 0, 0])))
    sc = Scene()
    sc.add(env, [0, 0, 0])
    sc.add(box("ft_plate", PH), c.tolist(), q)
    return sc


def run(tilt):
    w = build(tilt).build()
    w.step(250)
    p0 = np.asarray(w.poses())[1].copy()
    rows_seen = set()
    for _ in range(1000):
        w.step(1)
        n = tuple(sum(1 for x in w.cached_pile_contact_geometry() if x["pair"] == [1, 2] and x["subshapes"][0] == k)
                  for k in (0, 1))
        rows_seen.add(n)
    p1 = np.asarray(w.poses())[1]
    d = float(np.linalg.norm(p1[:3] - p0[:3]) * 1e3)
    rot = float(2 * math.degrees(math.acos(min(1.0, abs(float(np.dot(p0[3:], p1[3:])))))))
    return {"tilt_deg": tilt, "drift_mm": round(d, 6), "rot_deg": round(rot, 5),
            "rows_per_ring": sorted(rows_seen)}


if __name__ == "__main__":
    import legophys
    print(hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8])
    for t in [float(x) for x in sys.argv[1:]] or [0.7, 0.78, 0.85, 1.0]:
        print(json.dumps(run(t)), flush=True)
