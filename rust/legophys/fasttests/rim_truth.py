"""Exact-geometry spot check of legophys contact rows for a cylinder (stud) leaf against the table.
Truth: lowest point of the tilted cylinder = the cap-rim point most opposed to +Z (or the cap face if exactly
upright). Compares each solver row's world point / normal / gap. usage: python rim_truth.py STATE BODY LEAF"""
import json, sys, math
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
from lp_scene import Scene, TABLE_Z, quat_rot
import legophys
st = json.load(open(sys.argv[1])); b = int(sys.argv[2]); leaf = int(sys.argv[3])
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.step(1)
P = np.asarray(w.poses())[b - 1]; R = np.asarray(quat_rot(P[3:])); t = P[:3]
m = json.load(open(st["bodies"][b - 1]["manifest_path"])); s = m["shapes"][leaf]
Rs = R @ np.asarray(quat_rot(s["pose"]["quat"])); c = t + R @ np.asarray(s["pose"]["xyz"])
a = Rs[:, 2]; r = s["radius_m"]; hl = s["half_length_m"]
tilt = math.degrees(math.acos(min(1.0, abs(a[2]))))
best = None
for sgn in (1, -1):
    ce = c + sgn * hl * a
    u = -(np.array([0, 0, 1.0]) - a[2] * a); nu = np.linalg.norm(u)
    q = ce + (r * u / nu if nu > 1e-12 else 0)
    if best is None or q[2] < best[2]:
        best = q
gap_true = best[2] - TABLE_Z
print(json.dumps({"tilt_deg": round(tilt, 3), "exact_lowest_point_mm": np.round(best * 1e3, 4).tolist(), "exact_gap_um": round(gap_true * 1e6, 3)}))
for row in w.cached_pile_contact_geometry():
    if row["pair"] == [0, b] and row["subshapes"][1] == leaf:
        pw = R @ np.array(row["point_body2_m"]) + t
        n = -(R @ np.array(row["normal_body2"]))
        print(json.dumps({"eligible": row["solver_eligible"], "gap_um": round(row["signed_gap_m"] * 1e6, 3),
                          "point_mm": np.round(pw * 1e3, 4).tolist(), "point_err_um": round(float(np.linalg.norm(pw - best)) * 1e6, 2),
                          "normal": np.round(n, 4).tolist()}))
