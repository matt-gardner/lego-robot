"""Ejection triage for v12h piles: legophys vs Lego-scale Rapier-Coulomb from the pre-impact state.

usage: triage_eject.py RUN_DIR PILE_REL NATIVE_SHA OUT_JSONL
 1. re-run the unchanged generator for that seed with PILE_SNAPSHOT_TICKS=<pre-impact tick> into scratch,
    check the rerun reproduces the recorded generation-poses (determinism), export portable state.
 2. from that state, over T=0.3 s, peak horizontal speed of the ejected part:
    Lw  legophys warm (restored snapshot, full pile)
    Lc  legophys cold rebuild (full pile)
    Ls  legophys cold, local subset (bodies within 0.15 m in xy of the part)
    R   Rapier Coulomb, subset, default geometry tolerance
    RH  Rapier Coulomb, subset, hi-res FASTTESTS_GEOM_TOL=7.8e-8
 Class: MATCHED if Ls <= 1.25*RH (or Ls <= 1 m/s); EXCESS otherwise. Also reports 40 ms-window speeds.
"""
import hashlib, json, os, subprocess, sys, tempfile
import numpy as np

FT = "/workspace/lp-stress/rust/legophys/fasttests"
sys.path.insert(0, FT)
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys
from lp_scene import Scene, DT

GEN = "/workspace/lego-piles-v12h/scripts/build_large_catalog_piles.py"
LIST = "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v26.json"
T = 0.3
N = int(round(T / DT))
WIN = 20  # 40 ms window


def run_gen(seed, tick, scratch):
    env = dict(os.environ, PILE_SNAPSHOT_TICKS=str(tick), PILE_SNAPSHOT_DIR=scratch)
    cmd = [sys.executable, GEN, "--seed", str(seed), "--output", scratch, "--piles", "1", "--max-attempts", "1",
           "--eligible", LIST, "--engine-override", "--settle-s", "20", "--spawn-rule", "v12h-highdrop",
           "--status", "DIAGNOSTIC physics-stress-impact ejection triage rerun"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd="/workspace/lego-piles-v12h")
    return p.returncode, p.stderr[-500:]


def peaks(X, V):
    """X: per-tick pose positions (origin), V: per-tick linear velocity. Returns
    [peak 1-tick origin hspeed, peak 17-tick (gate frame ~34 ms) origin hspeed, peak velocity hspeed]."""
    d1 = np.linalg.norm(np.diff(X[:, :2], axis=0), axis=1) / DT
    d17 = np.linalg.norm(X[17:, :2] - X[:-17, :2], axis=1) / (17 * DT)
    return [float(d1.max()), float(d17.max()), float(np.linalg.norm(V[:, :2], axis=1).max())]


def lp_run(w, i):
    X, V = [np.asarray(w.poses())[i][:3]], []
    for _ in range(N):
        w.step(1); V.append(np.asarray(w.velocities())[i]); X.append(np.asarray(w.poses())[i][:3])
    return peaks(np.array(X), np.array(V))


def build(bodies):
    sc = Scene()
    for x in bodies:
        p = x["pose_xyz_wxyz"]; sc.add(json.load(open(x["manifest_path"])), p[:3], p[3:])
    return sc


def rapier(bodies, i, tol):
    import importlib, oracle_geom, oracles
    oracle_geom.TOL = tol
    oracle_geom.segments_for.__defaults__ = (0.0, tol)
    fr = oracles.rapier_run(build(bodies), N, fixed=(), record_every=1, velocities=[x["vel"] for x in bodies],
                            extra={"friction_model": "coulomb"})
    X = np.array([bodies[i]["pose_xyz_wxyz"][:3]] + [f["bodies"][i][:3] for f in fr])
    V = np.array([f["bodies"][i][7:10] for f in fr])
    return peaks(X, V)


def main():
    run, rel, native, outp = sys.argv[1:5]
    pdir = os.path.join(run, rel); sdir = os.path.dirname(pdir)
    seed = int(os.path.basename(sdir).split("_")[1])
    gp = os.path.join(pdir, "gate-ejection.json")
    if os.path.exists(gp):
        gate = json.load(open(gp))
    else:  # failed generator attempt: same rule, computed read-only (no sidecar written)
        src = open("/workspace/lego-piles-v12h/scripts/ejection_gate.py").read().split("\nrun = Path")[0]
        ns = {}; exec(src, ns); from pathlib import Path
        gate = ns["check"](Path(pdir))
    pile = json.load(open(os.path.join(pdir, "pile.json")))
    z = np.load(os.path.join(pdir, "generation-poses.npz"))
    Tm, F = z["time_s"], z["poses_xyzwxyz"].astype(float)
    pid = gate["part_hspeed"]; th = gate["t_hspeed"]
    idx = [k for k, r in enumerate(pile["plan"]) if r["part_id"] == pid]
    # the plan index whose frame speed hit the peak at t_hspeed
    kf = int(np.argmin(abs(Tm - th)))
    best = max(idx, key=lambda k: np.nan_to_num(np.linalg.norm(F[kf, k, :2] - F[kf - 1, k, :2])))
    spawn = pile["plan"][best]["spawn_time_s"]
    t0 = max(spawn + 2 * DT, Tm[kf - 1] - 0.06)
    if os.environ.get("EARLY"):
        # snapshot before the FIRST frame (after spawn) whose horizontal frame speed exceeds 0.3 m/s
        ok = (~np.isnan(F[:, best, 0])) & (Tm >= spawn)
        ks = np.where(ok)[0]
        hv = np.linalg.norm(np.diff(F[ks, best, :2], axis=0), axis=1) / np.maximum(np.diff(Tm[ks]), 1e-9)
        first = ks[1:][hv > 0.3]
        if len(first):
            t0 = max(spawn + 2 * DT, Tm[first[0] - 1] - 0.06)
    tick = int(round(t0 / DT))
    import glob
    reuse = None
    for stp in glob.glob(f"/workspace/ej-scratch/ej-{seed}-*/state.json"):
        s0 = json.load(open(stp))
        if s0["native_sha256"] == native and s0["tick"] == tick and os.path.exists(s0["source_snapshot"]):
            reuse = os.path.dirname(stp)
    row = {"run": run, "pile": rel, "seed": seed, "part": pid, "plan_index": best, "gate_hspeed": gate["hspeed"],
           "t_hspeed": th, "spawn_s": spawn, "snapshot_tick": tick}
    if reuse:
        scratch = reuse; row["gen_rc"] = "reused"
    else:
        scratch = tempfile.mkdtemp(prefix=f"ej-{seed}-", dir="/workspace/ej-scratch")
        row["gen_rc"], err = run_gen(seed, tick, scratch)
    err = ""
    snaps = [f for f in os.listdir(scratch) if f.endswith(".snapshot")]
    import glob
    rz = (glob.glob(os.path.join(scratch, "pile_*", "generation-poses.npz")) +
          glob.glob(os.path.join(scratch, "failed_attempt_*", "generation-poses.npz")))
    if rz:
        F2 = np.load(rz[0])["poses_xyzwxyz"].astype(float)
        row["rerun_max_pose_diff_m"] = float(np.nanmax(abs(F2 - F))) if F2.shape == F.shape else "shape mismatch"
    else:
        row["rerun_max_pose_diff_m"] = None
    snap = os.path.join(scratch, f"tick{tick}.snapshot")
    if not os.path.exists(snap):
        row["error"] = "no snapshot " + str(snaps) + err
        open(outp, "a").write(json.dumps(row) + "\n"); return
    st = os.path.join(scratch, "state.json")
    if not os.path.exists(st):
        subprocess.run([sys.executable, os.path.join(FT, "export_state.py"), snap, sdir, native, st], check=True)
    S = json.load(open(st))
    bi = best  # body order == plan order (spawned prefix)
    assert S["bodies"][bi]["name"] == pid, (S["bodies"][bi]["name"], pid)
    row["state"] = st
    xy = np.array([b["pose_xyz_wxyz"][:2] for b in S["bodies"]])
    sub = [k for k in range(len(S["bodies"])) if np.linalg.norm(xy[k] - xy[bi]) < 0.15]
    si = sub.index(bi)
    row["n_full"], row["n_sub"] = len(S["bodies"]), len(sub)
    row["part_vel_at_state"] = S["bodies"][bi]["vel"]
    row["Lw"] = lp_run(legophys.World.restore(open(snap, "rb").read()), bi)
    w = build(S["bodies"]).build(); w.set_velocities([b["vel"] for b in S["bodies"]]); row["Lc"] = lp_run(w, bi)
    sb = [S["bodies"][k] for k in sub]
    w = build(sb).build(); w.set_velocities([b["vel"] for b in sb]); row["Ls"] = lp_run(w, si)
    row["R"] = rapier(sb, si, 5e-6)
    row["RH"] = rapier(sb, si, 7.8e-8)
    ls, rh = row["Ls"][0], row["RH"][0]
    row["ratio_Ls_RH"] = ls / max(rh, 1e-9)
    row["class"] = "MATCHED" if (ls <= 1.25 * rh or ls <= 1.0) else "EXCESS"
    row["reproduced_warm"] = bool(row["Lw"][1] >= 0.9 * gate["hspeed"])
    if not row["reproduced_warm"]:
        row["class"] = "NOREPRO-" + row["class"]
    row["native"] = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    open(outp, "a").write(json.dumps(row) + "\n")
    print(json.dumps(row))


main()
