"""Path-length (generator 'path' criterion) probe for one body: per-tick path in the 2nd second of 2 s, plus net
displacement, dominant oscillation, and the body's contacts (method, rows, gaps). Engines: legophys warm (snapshot,
own build) / cold (state) on the running build, or Rapier-Coulomb (default-res, subset SUBR m, record every tick).
usage: path_probe.py warm SNAPSHOT BODY | cold STATE BODY | rapier STATE BODY"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys
from lp_scene import Scene, DT
mode, src, bi = sys.argv[1], sys.argv[2], int(sys.argv[3]); N = int(2.0 / DT)


def build(B):
    sc = Scene()
    for x in B:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    return sc


def report(X, tag):
    X = np.asarray(X); h = len(X) // 2
    seg = np.linalg.norm(np.diff(X[h:, :3], axis=0), axis=1)
    path = seg.sum() * 1e3; net = np.linalg.norm(X[-1, :3] - X[h, :3]) * 1e3
    z = X[h:, 2] - X[h:, 2].mean(); f = np.abs(np.fft.rfft(z)); fr = np.fft.rfftfreq(len(z), DT)
    print(tag, "path_2nd_s_mm %.4f net_mm %.4f z_ptp_um %.2f dominant_Hz %.1f" % (path, net, np.ptp(X[h:, 2]) * 1e6, fr[1:][np.argmax(f[1:])]))


if mode == "rapier":
    import oracles
    S = json.load(open(src)); B = S["bodies"]
    xy = np.array([b["pose_xyz_wxyz"][:2] for b in B])
    sub = [j for j in range(len(B)) if np.linalg.norm(xy[j] - xy[bi]) < float(os.environ.get("SUBR", "0.15"))]
    sb = [B[j] for j in sub]
    fr = oracles.rapier_run(build(sb), N, fixed=(), record_every=1, velocities=[b["vel"] for b in sb],
                            extra={"friction_model": "coulomb"})
    report([f["bodies"][sub.index(bi)][:3] for f in fr], f"rapier n_sub={len(sub)}")
else:
    if mode == "warm":
        w = legophys.World.restore(open(src, "rb").read())
    else:
        S = json.load(open(src)); w = build(S["bodies"]).build(); w.set_velocities([b["vel"] for b in S["bodies"]])
    names = [p["name"] for p in w.body_mass_properties()]
    X = []
    for t in range(N):
        w.step(1); X.append(np.asarray(w.poses())[bi][:3])
    report(X, f"legophys-{mode} {names[bi]}")
    meth = {(a, b): m for a, b, m in w.solver_contact_methods()}
    for a, b, g in w.contacts():
        if bi + 1 in (a, b):
            o = b if a == bi + 1 else a
            print("   contact", "table" if o == 0 else names[o - 1], meth.get((a, b)), "min gap mm %.4f" % (g * 1e3))
