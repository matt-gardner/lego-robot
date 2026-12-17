"""Cone + normal-staleness check for one body over the first N ticks of a cold rebuild (coordinator, s1647).
Per tick: impulse-ledger rows touching BODY -> per partner Jn, |Jt|, ratio |Jt|/Jn vs mu=0.5 (row-level and
partner-aggregate); every K ticks the row normals are compared with the normals a FRESH cold world (rebuilt from
the current poses, one step) produces for the same pair (min angle, degrees).
usage: cone_check.py STATE.json BODY [TICKS=40] [K=5]"""
import json, os, sys, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lp_scene import Scene
from frozen import apply_static_boxes
st = json.load(open(sys.argv[1])); B = int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 40; K = int(sys.argv[4]) if len(sys.argv) > 4 else 5
MU = 0.5


def build(poses=None):
    sc = Scene()
    for i, b in enumerate(st["bodies"]):
        p = b["pose_xyz_wxyz"] if poses is None else list(poses[i][:7])
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build(); apply_static_boxes(w, st)
    return w


def normals_by_partner(w):
    out = collections.defaultdict(list)
    for r in w.cached_pile_contact_geometry():
        a, c = r["pair"]
        if B in (a, c) and r["solver_eligible"]:
            out[c if a == B else a].append(np.asarray(r.get("normal_world", r.get("normal_body1")), float))
    return out


w = build()
w.configure_impulse_ledger(True)
worst = []
for t in range(1, N + 1):
    w.step(1)
    rows = w.impulse_ledger(B)["last_native_interval"].get("pairs", [])
    agg = collections.defaultdict(lambda: [0.0, np.zeros(3)])
    nviol = 0; rmax = 0.0
    for r in rows:
        on_b = r["b"].get("body_id") == B
        other = r["a"] if on_b else r["b"]
        pid = other.get("body_id", other.get("kind"))
        jn_v = np.asarray(r["normal_impulse_on_b_world_ns"]); jt_v = np.asarray(r["tangent_impulse_on_b_world_ns"])
        jn = float(np.linalg.norm(jn_v)); jt = float(np.linalg.norm(jt_v))
        if jn > 1e-12:
            rr = jt / jn; rmax = max(rmax, rr); nviol += rr > MU * (1 + 1e-6)
        agg[pid][0] += jn; agg[pid][1] += jt_v if on_b else -jt_v
    line = {"tick": t, "rows": len(rows), "row_ratio_max": round(rmax, 4), "rows_over_mu": nviol,
            "partners": {str(k): [round(v[0] * 1e6, 3), round(float(np.linalg.norm(v[1])) / max(v[0], 1e-18), 4)] for k, v in agg.items()}}
    if t % K == 0 or t == 1:
        P = np.asarray(w.poses()); fresh = build(P); fresh.step(1)
        nf = normals_by_partner(fresh); nw = normals_by_partner(w)
        ang = {}
        for k, ns in nw.items():
            if k in nf:
                ang[str(k)] = round(min(np.degrees(np.arccos(np.clip(abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))), 0, 1)))
                                       for a in ns for b in nf[k]), 2)
            else:
                ang[str(k)] = "no fresh row"
        line["normal_angle_vs_fresh_deg"] = ang
    print(json.dumps(line), flush=True)
    worst.append(rmax)
print(json.dumps({"summary": {"ticks": N, "max_row_ratio": round(max(worst), 4), "ticks_with_rows_over_mu": int(sum(x > MU * (1 + 1e-6) for x in worst))}}))
