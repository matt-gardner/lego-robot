"""Housner rocking block: legophys amplitude decay per half-cycle vs analytic restitution.
Block (half b in x, h in z, d in y) released at rest at tilt theta0 about y on the table.
Housner (uniform block, about base edges): angular-velocity restitution r = 1 - 1.5 sin^2(alpha),
alpha = atan(b/h); energy ratio per impact r^2. Small-angle peak relation follows from energy:
E(theta) = m g R (cos(alpha - |theta|) - cos alpha).
usage: housner.py [SECONDS]   (env: legophys build under test)"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from lp_scene import Scene, box, TABLE_Z, DT, quat_axis

CASES = {  # name: (b, d, h) half extents m, theta0 as fraction of alpha
    "brick_long_edge": ((0.0048, 0.016, 0.008), 0.5),
    "tall_block": ((0.004, 0.008, 0.016), 0.5),
    "tall_block_small": ((0.004, 0.008, 0.016), 0.2),
}


def tilt(q):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    up = R[:, 2]
    return math.atan2(up[0], up[2])  # signed rotation about y


def run(name, half, frac, secs):
    b, d, h = half
    alpha = math.atan(b / h)
    R = math.hypot(b, h)
    th0 = frac * alpha
    q = quat_axis([0, 1, 0], th0)
    # lowest corner height after rotation: z of (-b,*, -h) rotated about y by th0
    zc = -(b * math.sin(th0) + h * math.cos(th0))
    sc = Scene()
    sc.add(box("housner_" + name, list(half), friction=1.0), [0.0, 0.0, TABLE_Z - zc + 1e-6], q)
    w = sc.build()
    n = int(secs / DT)
    th = []
    for _ in range(n):
        w.step(1)
        P = np.asarray(w.poses())
        th.append(tilt(P[-1, 3:]))
    th = np.array(th)
    # peaks of |theta| between sign changes
    peaks = []
    seg = [th0]
    for k in range(1, n):
        if np.sign(th[k]) != np.sign(th[k - 1]) and th[k] != 0:
            peaks.append(max(abs(x) for x in seg)); seg = []
        seg.append(th[k])
    peaks.append(max(abs(x) for x in seg))
    E = lambda t: math.cos(alpha - abs(t)) - math.cos(alpha)
    r = 1 - 1.5 * math.sin(alpha) ** 2
    ratios = [E(peaks[i + 1]) / E(peaks[i]) for i in range(len(peaks) - 1) if E(peaks[i]) > 1e-12][:8]
    # analytic peak sequence
    ana = [th0]
    for _ in range(8):
        e = E(ana[-1]) * r * r
        ana.append(alpha - math.acos(e + math.cos(alpha)))
    last_big = next((i for i in range(n - 1, -1, -1) if abs(th[i]) > 0.01 * th0), 0)
    return {"case": name, "alpha_deg": round(math.degrees(alpha), 2), "theta0_deg": round(math.degrees(th0), 2),
            "housner_r2": round(r * r, 4),
            "peaks_deg": [round(math.degrees(p), 3) for p in peaks[:10]],
            "housner_peaks_deg": [round(math.degrees(p), 3) for p in ana[:10]],
            "energy_ratio_per_impact": [round(x, 4) for x in ratios],
            "final_tilt_deg": round(math.degrees(th[-1]), 4),
            "settled_at_s": round((last_big + 1) * DT, 3)}


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
    for k, (half, frac) in CASES.items():
        print(json.dumps(run(k, half, frac, secs)), flush=True)
