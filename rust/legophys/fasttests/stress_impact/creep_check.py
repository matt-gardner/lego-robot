"""Creep target check: n perturbations (k=0 exact, others +-1 um xy on all bodies), cold rebuild, whole pile,
2 s, displacement in the 2nd second of the TARGET body and the pile max (mm). With --rapier also Rapier-Coulomb
hi-res on the 0.05 m subset around the target, same perturbations.
usage: creep_check.py STATE TARGET_INDEX N [--rapier] >> out.jsonl"""
import hashlib, json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys
from lp_scene import Scene, DT
st, ti, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); rap = "--rapier" in sys.argv
S = json.load(open(st)); NB = int(2.0 / DT) // 25
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]


def build(B):
    sc = Scene()
    for x in B:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    return sc


def disp(X):
    X = np.array(X); h = len(X) // 2
    return np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3


for k in range(n):
    rng = np.random.default_rng(k)
    B = json.loads(json.dumps(S["bodies"]))
    if k:
        for b in B:
            b["pose_xyz_wxyz"][0] += rng.uniform(-1e-6, 1e-6); b["pose_xyz_wxyz"][1] += rng.uniform(-1e-6, 1e-6)
    row = {"state": os.path.basename(st), "target": ti, "k": k}
    if rap:
        import oracle_geom, oracles
        oracle_geom.segments_for.__defaults__ = (0.0, 7.8e-8)
        xy = np.array([b["pose_xyz_wxyz"][:2] for b in B])
        sub = [j for j in range(len(B)) if np.linalg.norm(xy[j] - xy[ti]) < float(os.environ.get("SUBR", "0.05"))]
        sb = [B[j] for j in sub]
        fr = oracles.rapier_run(build(sb), NB * 25, fixed=(), record_every=25, velocities=[b["vel"] for b in sb],
                                extra={"friction_model": "coulomb"})
        m = disp([[b[:3] for b in f["bodies"]] for f in fr])
        row.update(engine="rapier-hires-subset", target_mm=float(m[sub.index(ti)]), max_mm=float(m.max()), n_sub=len(sub))
    else:
        w = build(B).build(); w.set_velocities([b["vel"] for b in B])
        X = []
        for _ in range(NB):
            w.step(25); X.append(np.array(w.poses())[:, :3])
        m = disp(X)
        row.update(engine="legophys-" + nat, target_mm=float(m[ti]), max_mm=float(m.max()), worst=int(np.argmax(m)))
    print(json.dumps(row), flush=True)
