"""Perturbed-ensemble release comparison for one triaged ejection case.
K perturbations: every body moving faster than 0.1 m/s at the state is shifted by U(-0.3,0.3) mm in x and y
(same perturbation for both engines). For each: peak 1-tick origin hspeed of the ejected part over 0.3 s,
legophys (current interpreter) and Rapier-Coulomb hi-res (GEOM_TOL 7.8e-8), local subset as triage_eject.py.
usage: ensemble.py TRIAGE_JSONL PILE_REL K OUT_JSONL"""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys, oracle_geom, oracles
from lp_scene import Scene, DT
oracle_geom.segments_for.__defaults__ = (0.0, 7.8e-8)
N = int(round(0.3 / DT))
src, rel, K, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
r = [x for x in map(json.loads, open(src)) if x["pile"] == rel][0]
S = json.load(open(r["state"])); bi = r["plan_index"]
xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[bi]) < 0.15]
si = sub.index(bi)
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]


def hs(X):
    X = np.asarray(X)
    return float((np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT).max())


for k in range(K):
    key = r["run"][-30:] + "/" + rel
    if os.path.exists(out) and any(json.loads(l)["case"] == key and json.loads(l)["k"] == k for l in open(out)):
        continue
    rng = np.random.default_rng(1000 + k)
    sb = json.loads(json.dumps([S["bodies"][j] for j in sub]))
    if k > 0:
        for b in sb:
            if np.linalg.norm(b["vel"][:3]) > 0.1:
                b["pose_xyz_wxyz"][0] += rng.uniform(-3e-4, 3e-4); b["pose_xyz_wxyz"][1] += rng.uniform(-3e-4, 3e-4)
    sc = Scene()
    for x in sb:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    w = sc.build(); w.set_velocities([b["vel"] for b in sb])
    X = [np.asarray(w.poses())[si][:3]]
    for _ in range(N):
        w.step(1); X.append(np.asarray(w.poses())[si][:3])
    L = hs(X)
    if os.environ.get("SKIP_RAPIER"):
        open(out, "a").write(json.dumps({"case": r["run"][-30:] + "/" + rel, "k": k, "native": nat, "L": L,
                                         "substeps": os.environ.get("LEGOPHYS_SUBSTEPS", "4")}) + "\n")
        continue
    fr = oracles.rapier_run(sc, N, fixed=(), record_every=1, velocities=[b["vel"] for b in sb],
                            extra={"friction_model": "coulomb"})
    R = hs([sb[si]["pose_xyz_wxyz"][:3]] + [f["bodies"][si][:3] for f in fr])
    open(out, "a").write(json.dumps({"case": r["run"][-30:] + "/" + rel, "k": k, "native": nat,
                                     "L": L, "RH": R, "orig_class": r["class"]}) + "\n")
