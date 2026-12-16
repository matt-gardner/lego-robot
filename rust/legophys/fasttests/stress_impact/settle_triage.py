"""Not-settled failure triage: engine creep vs physical vs warm-only/chaos.

usage: settle_triage.py ATTEMPT_DIR OUT_JSONL      (run with the attempt's OWN build; env OTHER_PY = python of a
second build for a cold check, e.g. 0.6.11)
From the failed attempt's end world.snapshot (state at the settle time limit), S = 2 s, mover metric = max
displacement in the 2nd second (as fasttests triage_mid), MOVE = 0.1 mm:
  Lw   warm restore, own build, whole pile (reproduces the generator exactly)
  Lc   cold rebuild from exported poses+velocities, own build, whole pile
  Lc2  cold rebuild on OTHER_PY build (0.6.11), whole pile
  Ls   cold, own build, local subset (bodies within 0.10 m of the worst warm mover)
  RH   Rapier-Coulomb, hi-res GEOM_TOL 7.8e-8, same subset
  Lp   cold, own build, whole pile, 3 perturbations (all bodies +-1 um xy): number that move
Classes:
  SETTLED-NOREPRO  Lw < MOVE
  WARM-ONLY        Lw >= MOVE, Lc < MOVE (motion carried by warm-start/cache state, not poses+velocities)
  PHYSICAL         RH >= MOVE and RH >= 0.5*Ls (the oracle moves too)
  ENGINE-CREEP     Lc >= MOVE and Ls >= MOVE and RH < max(MOVE, 0.5*Ls)
  SUBSET-NOREPRO   Lc >= MOVE but Ls < MOVE (needs the whole pile; no oracle verdict)
  CHAOS flag       added when 1..2 of the 3 perturbed cold runs move (sensitive), reported not a class
"""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np
FT = "/workspace/lp-stress/rust/legophys/fasttests"
sys.path.insert(0, FT)
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys
from lp_scene import Scene, DT
MOVE, S = 0.1, 2.0
NB = int(S / DT) // 25


def movers(w):
    X = []
    for _ in range(NB):
        w.step(25); X.append(np.array(w.poses())[:, :3])
    X = np.array(X); h = NB // 2
    return np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3


def build(bodies):
    sc = Scene()
    for x in bodies:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    return sc


COLD_SNIPPET = r'''
import json, sys, numpy as np
sys.path.insert(0, "%s")
from lp_scene import Scene, DT
S = json.load(open(sys.argv[1])); NB = int(2.0 / DT) // 25
sc = Scene()
for x in S["bodies"]:
    p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
w = sc.build(); w.set_velocities([b["vel"] for b in S["bodies"]])
X = []
for _ in range(NB):
    w.step(25); X.append(np.array(w.poses())[:, :3])
X = np.array(X); h = NB // 2
mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
i = int(np.argmax(mv)); print(json.dumps([float(mv[i]), i]))
''' % FT


def main():
    att, outp = sys.argv[1:3]
    sdir = os.path.dirname(att.rstrip("/"))
    pj = json.load(open(os.path.join(att, "pile.json")))
    native = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    assert native == pj["engine"]["native_sha256"], "run with the attempt's own build"
    snap = os.path.join(att, "world.snapshot")
    row = {"attempt": att, "native": native[:8]}
    w = legophys.World.restore(open(snap, "rb").read())
    names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
    mv = movers(w); i = int(np.argmax(mv))
    row.update(Lw=float(mv[i]), worst=i, worst_name=names[i], Lw_n_moving=int((mv > MOVE).sum()), bodies=len(names))
    st = os.path.join(tempfile.mkdtemp(prefix="st-", dir="/workspace/settle-scratch"), "state.json")
    subprocess.run([sys.executable, os.path.join(FT, "export_state.py"), snap, sdir, native, st], check=True,
                   capture_output=True)
    row["state"] = st
    Sx = json.load(open(st))
    w = build(Sx["bodies"]).build(); w.set_velocities([b["vel"] for b in Sx["bodies"]])
    mc = movers(w); row["Lc"] = float(mc.max()); row["Lc_worst"] = int(np.argmax(mc))
    if os.environ.get("OTHER_PY"):
        p = subprocess.run([os.environ["OTHER_PY"], "-c", COLD_SNIPPET, st], capture_output=True, text=True)
        row["Lc2"] = json.loads(p.stdout.strip().splitlines()[-1])[0] if p.returncode == 0 else ("err " + p.stderr[-200:])
    # perturbations
    moved = 0
    for k in range(3):
        rng = np.random.default_rng(k)
        B = json.loads(json.dumps(Sx["bodies"]))
        for b in B:
            b["pose_xyz_wxyz"][0] += rng.uniform(-1e-6, 1e-6); b["pose_xyz_wxyz"][1] += rng.uniform(-1e-6, 1e-6)
        w = build(B).build(); w.set_velocities([b["vel"] for b in B])
        moved += int(movers(w).max() >= MOVE)
    row["Lp_moved_of_3"] = moved
    # local subset around the worst mover (warm worst if warm moved, else cold worst)
    c = i if row["Lw"] >= MOVE else row["Lc_worst"]
    xy = np.array([b["pose_xyz_wxyz"][:2] for b in Sx["bodies"]])
    sub = [k for k in range(len(Sx["bodies"])) if np.linalg.norm(xy[k] - xy[c]) < 0.05]  # 0.10 OOMed hi-res (6 GB)
    sb = [Sx["bodies"][k] for k in sub]
    w = build(sb).build(); w.set_velocities([b["vel"] for b in sb])
    ms = movers(w); row["Ls"] = float(ms.max()); row["n_sub"] = len(sub)
    import oracle_geom, oracles
    oracle_geom.segments_for.__defaults__ = (0.0, 7.8e-8)
    try:
        fr = oracles.rapier_run(build(sb), NB * 25, fixed=(), record_every=25, velocities=[b["vel"] for b in sb],
                                extra={"friction_model": "coulomb"})
        X = np.array([[b[:3] for b in f["bodies"]] for f in fr]); h = len(X) // 2
        mR = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
        row["RH"] = float(mR.max()); row["RH_worst_global"] = sub[int(np.argmax(mR))]
        row["RH_on_worst"] = float(mR[sub.index(c)])
    except Exception as e:
        row["RH"] = None; row["RH_error"] = str(e)[-200:]
    Lw, Lc, Ls, RH = row["Lw"], row["Lc"], row["Ls"], row["RH"]
    # whole pile, default-tolerance Rapier-Coulomb (memory-bounded), used when the subset does not reproduce
    oracle_geom.segments_for.__defaults__ = (0.0, 5e-6)
    try:
        fr = oracles.rapier_run(build(Sx["bodies"]), NB * 25, fixed=(), record_every=25,
                                velocities=[b["vel"] for b in Sx["bodies"]], extra={"friction_model": "coulomb"})
        X = np.array([[b[:3] for b in f["bodies"]] for f in fr]); h = len(X) // 2
        mW = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
        row["RW"] = float(mW.max()); row["RW_worst"] = int(np.argmax(mW)); row["RW_on_worst"] = float(mW[c])
    except Exception as e:
        row["RW"] = None; row["RW_error"] = str(e)[-200:]
    RW = row["RW"]
    if Lw < MOVE:
        cl = "SETTLED-NOREPRO"
    elif Lc < MOVE:
        cl = "WARM-ONLY"
    elif Ls < MOVE:
        cl = ("ORACLE-FAILED" if RW is None else
              "PHYSICAL(whole)" if RW >= MOVE and RW >= 0.5 * Lc else "ENGINE-CREEP(whole)")
    elif RH is None:
        cl = "ORACLE-FAILED"
    elif RH >= MOVE and RH >= 0.5 * Ls:
        cl = "PHYSICAL"
    else:
        cl = "ENGINE-CREEP"
    row["class"] = cl
    row["other_build_cold_holds"] = isinstance(row.get("Lc2"), float) and row["Lc2"] < MOVE
    row["chaos_flag"] = 0 < moved < 3
    open(outp, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row))


main()
