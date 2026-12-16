"""Leaf-level comparison for one pair from a portable state, tick 1 (cold): legophys ledger rows (subshape ids,
gap, point, normal) vs Rapier hi-res rows (leaf ids, shapes, dist). usage: pair_leaves.py STATE A B [TICKS=3]"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys, oracle_geom, oracles
from lp_scene import Scene
S = json.load(open(sys.argv[1])); A, B = int(sys.argv[2]), int(sys.argv[3]); T = int(sys.argv[4]) if len(sys.argv) > 4 else 3
man = {i: json.load(open(S["bodies"][i]["manifest_path"])) for i in (A, B)}
for i in (A, B):
    print("body", i, S["bodies"][i]["name"], "shapes:")
    for k, s in enumerate(man[i]["shapes"]):
        print("   ", k, {kk: (vv if not isinstance(vv, list) or len(vv) < 8 else f"list{len(vv)}") for kk, vv in s.items()})
sc = Scene()
for x in S["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b["vel"] for b in S["bodies"]]); w.configure_impulse_ledger(True)
for t in range(T):
    w.step(1)
    meth = {(a, b): m for a, b, m in w.solver_contact_methods()}
    print("legophys tick", t + 1, "method", meth.get((min(A, B) + 1, max(A, B) + 1)))
    for r in w.impulse_ledger(A + 1)["last_native_interval"]["pairs"]:
        ids = {r["a"]["body_id"], r["b"]["body_id"]}
        if ids == {A + 1, B + 1}:
            print("   a", r["a"]["body_id"], "sub", r["a"]["subshape_id"], "b", r["b"]["body_id"], "sub", r["b"]["subshape_id"],
                  "gap_mm %.4f" % (r["signed_gap_m"] * 1e3), "n", np.round(r["normal_world"], 3).tolist(),
                  "pt", np.round(np.array(r["application_point_world_m"]) * 1e3, 3).tolist(), "J", r["normal_impulse_on_b_world_ns"])
oracle_geom.segments_for.__defaults__ = (0.0, 7.8e-8)
xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[A]) < 0.05 or k == B]
sb = [S["bodies"][k] for k in sub]
sc2 = Scene()
for x in sb:
    p = x["pose_xyz_wxyz"]; sc2.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
cap = {}
real = subprocess.run
def fake(*a, **k):
    r = real(*a, **k); cap["err"] = r.stderr; return r
subprocess.run = fake
oracles.rapier_run(sc2, T, fixed=(), record_every=1, velocities=[b["vel"] for b in sb],
                   extra={"friction_model": "coulomb", "dump_body": sub.index(A), "dump_ticks": T})
subprocess.run = real
ticks = [json.loads(l) for l in cap["err"].splitlines() if l.startswith("{")]
bi = sub.index(B)
for k, t in enumerate(ticks):
    print("rapier tick", k + 1)
    for r in t["rows"]:
        if r["other"] == bi:
            print("   leaf1", r["leaf1"], r["shape1"], "leaf2", r["leaf2"], r["shape2"], "flip", r["flip"], "dist_mm %.4f" % (r["dist"] * 1e3),
                  "n", np.round(r["normal"], 3).tolist(), "pt", np.round(np.array(r["point"]) * 1e3, 3).tolist(), "J", r["impulse"])
