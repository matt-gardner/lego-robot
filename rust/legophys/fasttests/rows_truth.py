"""Exact-geometry check of every solver row of BODY in a state (box/cylinder leaves; table = z plane).
For each row: the witness point on body2's leaf should lie on that leaf's surface (|sdf| ~ 0), and the reported
gap should equal the exact signed distance from that witness to body1's leaf. usage: python rows_truth.py STATE BODY"""
import json, sys, math
import numpy as np
sys.path.insert(0, "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/repo/rust/legophys/fasttests")
from lp_scene import Scene, TABLE_Z, quat_rot

st = json.load(open(sys.argv[1])); B = int(sys.argv[2])
sc = Scene()
for x in st["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.step(1)
P = np.asarray(w.poses())
mans = [json.load(open(x["manifest_path"])) for x in st["bodies"]]


def frame(b, leaf):
    R = np.asarray(quat_rot(P[b - 1][3:])); t = P[b - 1][:3]; s = mans[b - 1]["shapes"][leaf]
    return s, R @ np.asarray(quat_rot(s["pose"]["quat"])), t + R @ np.asarray(s["pose"]["xyz"])


def sdf(b, leaf, x):
    if b == 0:
        return x[2] - TABLE_Z
    s, Rs, c = frame(b, leaf); q = Rs.T @ (x - c)
    if s["kind"] == "box":
        h = np.asarray(s["half_extents_m"]); d = np.abs(q) - h
        return float(np.linalg.norm(np.maximum(d, 0)) + min(d.max(), 0))
    if s["kind"] == "cylinder":
        d = np.array([math.hypot(q[0], q[1]) - s["radius_m"], abs(q[2]) - s["half_length_m"]])
        return float(np.linalg.norm(np.maximum(d, 0)) + min(d.max(), 0))
    return None


out = []
for r in w.cached_pile_contact_geometry():
    if B not in r["pair"] or not r["solver_eligible"]:
        continue
    a, c = r["pair"]; la, lc = r["subshapes"]
    Rc = np.asarray(quat_rot(P[c - 1][3:])); pw = Rc @ np.array(r["point_body2_m"]) + P[c - 1][:3]
    on2 = sdf(c, lc, pw); d1 = sdf(a, la, pw)
    kinds = ("table" if a == 0 else mans[a - 1]["shapes"][la]["kind"], mans[c - 1]["shapes"][lc]["kind"])
    n1 = (np.asarray(quat_rot(P[a - 1][3:])) if a else np.eye(3)) @ np.array(r["normal_body1"])
    tilt = math.degrees(math.acos(min(1, abs(n1[2]))))
    out.append({"pair": [a, c], "leaves": [la, lc], "kinds": kinds, "normal_tilt_deg": round(tilt, 2),
                "gap_um": round(r["signed_gap_m"] * 1e6, 2), "witness_on_leaf2_um": None if on2 is None else round(on2 * 1e6, 2),
                "exact_dist_to_leaf1_um": None if d1 is None else round(d1 * 1e6, 2)})
for o in out:
    print(json.dumps(o))
