"""Rapier (Coulomb, hi-res) contact rows for the ejected body of a triage state, ticks T0..T1, side by side with
the legophys pair impulses. usage: rapier_rows.py STATE PLAN_INDEX T0 T1"""
import json, os, subprocess, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import oracle_geom, oracles
from lp_scene import Scene
oracle_geom.segments_for.__defaults__ = (0.0, 7.8e-8)
S = json.load(open(sys.argv[1])); bi = int(sys.argv[2]); t0, t1 = int(sys.argv[3]), int(sys.argv[4])
xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
ci = int(os.environ.get("CENTER", bi))
sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[ci]) < 0.15]
si = sub.index(bi); sb = [S["bodies"][k] for k in sub]
sc = Scene()
for x in sb:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
cap = {}
real = subprocess.run
def fake(*a, **k):
    r = real(*a, **k); cap["err"] = r.stderr; return r
subprocess.run = fake
fr = oracles.rapier_run(sc, t1, fixed=(), record_every=1, velocities=[b["vel"] for b in sb],
                        extra={"friction_model": "coulomb", "dump_body": si, "dump_ticks": t1})
subprocess.run = real
names = [x["name"] for x in sb]
ticks = [json.loads(l) for l in cap["err"].splitlines() if l.startswith("{")]
for k, t in enumerate(ticks):
    if k + 1 < t0:
        continue
    v = fr[k]["bodies"][si][7:13]
    print("tick", k + 1, "v", np.round(v[:3], 3).tolist(), "|w|", round(float(np.linalg.norm(v[3:])), 1))
    agg = {}
    for r in t["rows"]:
        o = r["other"]; nm = "table" if o is None or o < 0 else names[o]
        key = (nm, tuple(np.round(r.get("normal", [0, 0, 0]), 2)))
        a = agg.setdefault(key, [0, 0.0, []]); a[0] += 1
        a[1] += float(r.get("impulse", 0) or 0); a[2].append(round(float(r.get("dist", 0)) * 1e3, 2))
    for key, a in agg.items():
        print("   ", key, "rows", a[0], "J", round(a[1] * 1e3, 4), "mNs gaps_mm", sorted(a[2])[:4])
print("rows keys example:", ticks[t0]["rows"][:1] if len(ticks) > t0 else None)
