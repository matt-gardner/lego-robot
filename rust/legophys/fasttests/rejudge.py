"""Paired re-judge (see REJUDGE.md).
  export: python rejudge.py export RUN_DIR TAG OUTDIR            (run with RUN_DIR's own build: restores world.snapshot)
  eval:   python rejudge.py eval OUTDIR BUILD_TAG                 (run with each build's python; cold rebuild of every state)
  oracle: python rejudge.py oracle OUTDIR                         (Rapier-Coulomb; FASTTESTS_GEOM_TOL respected)
  report: python rejudge.py report OUTDIR
State metric (per build): worst body motion in the 2nd second of a 2 s cold run (mm) and deepest overlap at the end
(mm). A state 'fails' on a build if worst motion > 0.1 mm or overlap > 1 mm."""
import glob, hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MOVE, OVL = 0.1, 1.0
# Oracle for resting-pile / settle judgements (coordinator, impacts helper probe): Rapier with 1 PGS iteration per
# substep cannot carry load through a deep resting pile from a cold start; pgs_iterations 32 holds them. Judged on the
# 2nd second (after the ~1 s opening transient). FASTTESTS_ORACLE_PGS=0 restores the legacy oracle (oracle.jsonl).
ORACLE_PGS = int(os.environ.get("FASTTESTS_ORACLE_PGS", "32"))
# allowed_linear_error 0.01 (10 um >= legophys 5 um rest slop): at 1 um every legophys rest contact starts as a penetration.
ORACLE_ALE = float(os.environ.get("FASTTESTS_ORACLE_ALE", "0.01"))
ORACLE_FILE = os.environ.get("FASTTESTS_ORACLE_FILE") or (
    f"oracle_pgs{ORACLE_PGS}" + (f"_ale{ORACLE_ALE:g}" if ORACLE_ALE else "") + ".jsonl" if ORACLE_PGS else "oracle.jsonl")


def export(run, tag, out, piles=None):
    """Export failed attempts (default) or, with `piles` = ["seed_x/pile_0001", ...], gate-rejected accepted piles."""
    import legophys
    os.makedirs(os.path.join(out, "states"), exist_ok=True)
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    snaps = ([os.path.join(run, p, "world.snapshot") for p in piles] if piles is not None else
             sorted(glob.glob(os.path.join(run, "seed_*", "failed_attempt_*", "world.snapshot"))))
    for f in snaps:
        d = os.path.dirname(f); seed = os.path.basename(os.path.dirname(d))
        pj = json.load(open(os.path.join(d, "pile.json")))
        if pj["engine"]["native_sha256"] != nat:
            print("skip (native mismatch)", d); continue
        w = legophys.World.restore(open(f, "rb").read())
        names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
        pieces = os.path.join(os.path.dirname(d), "pieces")
        bodies = [{"id": i + 1, "name": n, "manifest_path": os.path.join(pieces, n + ".json"), "pose_xyz_wxyz": list(p), "vel": list(v)}
                  for i, (n, p, v) in enumerate(zip(names, w.poses(), w.velocities()))]
        failed = [k for k, v in pj["checks"].items() if not v]
        from frozen import state_static_boxes
        json.dump({"schema": "fasttests-pile-state-v1", "source": d, "run_tag": tag, "seed": seed, "failed_checks": failed,
                   "native_sha256": nat, "bodies": bodies, "static_boxes": state_static_boxes(w)},
                  open(os.path.join(out, "states", f"{tag}__{seed}.json"), "w"))
        print("exported", tag, seed, failed)


def cold(st, seconds=2.0):
    from lp_scene import Scene, DT
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = sc.build()
    from frozen import apply_static_boxes
    why = apply_static_boxes(w, st)
    if why:
        return {"skipped": why, "worst_mm": float("nan"), "worst_body": 0, "worst_name": "", "overlap_mm": float("nan")}
    w.set_velocities([b["vel"] for b in st["bodies"]])
    X, Y = [], []
    n = int(seconds / DT) // 25
    for k in range(n):
        if k >= n // 2:          # 2nd second: sample every 5 ticks for the path metric (chatter; coordinator)
            for _ in range(5):
                w.step(5); Y.append(np.asarray(w.poses())[:, :3])
            X.append(Y[-1])
        else:
            w.step(25); X.append(np.asarray(w.poses())[:, :3])
    X = np.array(X); h = n // 2
    mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
    Y = np.concatenate([X[h - 1][None], np.array(Y)])
    pth = np.linalg.norm(np.diff(Y, axis=0), axis=2).sum(0) * 1e3
    ov = max([-g for a, c, g in w.current_contacts()] + [0.0]) * 1e3
    i = int(np.argmax(mv)); j = int(np.argmax(pth))
    return {"worst_mm": float(mv[i]), "worst_body": i + 1, "worst_name": st["bodies"][i]["name"], "overlap_mm": float(ov),
            "worst_path_mm": float(pth[j]), "path_body": j + 1, "path_name": st["bodies"][j]["name"],
            "net_of_path_body_mm": float(mv[j])}


def evaluate(out, btag):
    import legophys
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    path = os.path.join(out, f"eval_{btag}.jsonl")
    done = {json.loads(l)["state"] for l in open(path)} if os.path.exists(path) else set()
    with open(path, "a") as f:
        for s in sorted(glob.glob(os.path.join(out, "states", "*.json"))):
            k = os.path.basename(s)
            if k in done:
                continue
            r = cold(json.load(open(s)))
            r.update(state=k, build=btag, native=nat, fails=None if r.get("skipped") else
                     bool(r["worst_mm"] > MOVE or r["overlap_mm"] > OVL or r.get("worst_path_mm", 0) > MOVE))
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


def oracle(out):
    import oracles
    from lp_scene import Scene, DT
    path = os.path.join(out, ORACLE_FILE)
    done = {json.loads(l)["state"] for l in open(path)} if os.path.exists(path) else set()
    only = set(os.environ["FASTTESTS_ORACLE_ONLY"].split(",")) if os.environ.get("FASTTESTS_ORACLE_ONLY") else None
    with open(path, "a") as f:
        for s in sorted(glob.glob(os.path.join(out, "states", "*.json"))):
            k = os.path.basename(s)
            if k in done or (only is not None and k not in only):
                continue
            st = json.load(open(s)); sc = Scene()
            for b in st["bodies"]:
                p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
            from frozen import add_static_boxes_to_oracle_scene
            statics = add_static_boxes_to_oracle_scene(sc, st)
            nb = len(st["bodies"])
            try:
                extra = {"friction_model": "coulomb"}
                if ORACLE_PGS:
                    extra["pgs_iterations"] = ORACLE_PGS
                if ORACLE_PGS and ORACLE_ALE:
                    extra["allowed_linear_error"] = ORACLE_ALE
                fr = oracles.rapier_run(sc, int(2.0 / DT), fixed=statics, record_every=5, velocities=[b["vel"] for b in st["bodies"]],
                                        extra=extra)
                X = np.array([[b[:3] for b in fr_["bodies"][:nb]] for fr_ in fr]); h = len(X) // 2
                mv = np.linalg.norm(X[h:] - X[h], axis=2).max(0) * 1e3
                pth = np.linalg.norm(np.diff(X[h:], axis=0), axis=2).sum(0) * 1e3
                r = {"state": k, "rapier_mv": mv.tolist(), "rapier_path": pth.tolist(),
                     "geom_tol": os.environ.get("FASTTESTS_GEOM_TOL", "5e-6"), "pgs_iterations": ORACLE_PGS or None,
                     "allowed_linear_error": extra.get("allowed_linear_error")}
            except Exception as e:
                r = {"state": k, "error": repr(e)[:200]}
            f.write(json.dumps(r) + "\n"); f.flush(); print(k, "oracle done", flush=True)


def report(out):
    ev = {}
    for p in glob.glob(os.path.join(out, "eval_*.jsonl")):
        for l in open(p):
            r = json.loads(l); ev.setdefault(r["state"], {})[r["build"]] = r
    orc = {json.loads(l)["state"]: json.loads(l) for l in open(os.path.join(out, ORACLE_FILE))} if os.path.exists(os.path.join(out, ORACLE_FILE)) else {}
    builds = sorted({b for v in ev.values() for b in v})
    rows = []
    for s, v in sorted(ev.items()):
        st = json.load(open(os.path.join(out, "states", s)))
        origin = st["run_tag"]
        own = v.get(origin)
        fails = {b: v[b]["fails"] for b in builds if b in v}
        # Rapier on the worst mover of the origin build
        o = orc.get(s, {}); rmv = None
        if own and "rapier_mv" in o:
            rmv = o["rapier_mv"][own["worst_body"] - 1]
        if not any(fails.values()):
            label = "TRAJECTORY_OR_WARM"
        elif rmv is not None and own and rmv >= max(MOVE, 0.5 * own["worst_mm"]) and own["overlap_mm"] <= OVL:
            label = "PHYSICAL"
        elif all(fails.values()):
            label = "SHARED_ENGINE"
        else:
            label = "ENGINE_DIFF"
        rows.append({"state": s, "origin": origin, "failed_checks": st["failed_checks"], "label": label, "fails": fails,
                     "worst": {b: round(v[b]["worst_mm"], 3) for b in builds if b in v},
                     "overlap": {b: round(v[b]["overlap_mm"], 3) for b in builds if b in v},
                     "rapier_worst_mover_mm": None if rmv is None else round(rmv, 4)})
    with open(os.path.join(out, "report.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("builds:", builds)
    for b in builds:
        mine = [r for r in rows if r["origin"] == b]
        from collections import Counter
        print(b, "failed piles", len(mine), dict(Counter(r["label"] for r in mine)),
              "engine-attributable (fails cold on own build, Rapier holds):",
              sum(1 for r in mine if r["fails"].get(b) and r["label"] != "PHYSICAL"))
    print("cross table: rows = state origin, cols = build it fails on (cold)")
    for a in builds:
        print(" ", a, {b: sum(1 for r in rows if r["origin"] == a and r["fails"].get(b)) for b in builds})
    headline(out, rows, builds, ev, orc)


def path_engine(e, o):
    """Path rule (coordinator, chatter): legophys 2nd-second path of its worst-path body > 2 x Rapier's path for the
    same body (and > 0.1 mm). Needs eval + oracle rows with path fields; False if absent (older rows)."""
    if "worst_path_mm" not in e or "rapier_path" not in o:
        return False
    rp = o["rapier_path"][e["path_body"] - 1]
    return e["worst_path_mm"] > MOVE and e["worst_path_mm"] > 2 * rp


def chatter(e):
    """Chatter signature: path >> net (>= 10x) and path > 1 mm. Without a spin-friction reference such a body is
    UNDETERMINED_SPIN rather than PHYSICAL (Rapier-Coulomb has no torsional / rolling friction)."""
    return e.get("worst_path_mm", 0) > 1.0 and e["worst_path_mm"] >= 10 * max(e.get("net_of_path_body_mm", 0), 1e-9)


def headline(out, rows, builds, ev, orc):
    """Matt's scoring rule: a legitimate-physics failure is NOT an engine failure. Per build, over the SAME states:
    ENGINE = fails cold on this build AND Rapier-Coulomb holds this build's worst body (< max(0.1, 0.5 x legophys));
    PHYSICAL = fails and Rapier moves it comparably; OVERLAP = fails only by > 1 mm overlap (counted as engine);
    WARM_ONLY = the state fails on no build cold (needs the warm history; not scored);
    NO_REF = fails but no oracle row."""
    n = len(rows)
    print(f"\nHEADLINE (engine-attributable failures; {n} states)")
    out_rows = {}
    for b in builds:
        c = {"ENGINE": 0, "PHYSICAL": 0, "NO_REF": 0, "WARM_ONLY": 0, "PASS": 0}
        for r in rows:
            s = r["state"]; e = ev[s].get(b)
            if e is None or e.get("fails") is None:
                continue
            if r["label"] == "TRAJECTORY_OR_WARM":
                c["WARM_ONLY"] += 1; continue
            if not e["fails"]:
                c["PASS"] += 1; continue
            mv = orc.get(s, {}).get("rapier_mv")
            if mv is None:
                c["NO_REF"] += 1
            elif e["overlap_mm"] > OVL or mv[e["worst_body"] - 1] < max(MOVE, 0.5 * e["worst_mm"]):
                c["ENGINE"] += 1
            elif path_engine(e, orc.get(s, {})):
                c["ENGINE"] += 1; c["ENGINE_PATH"] = c.get("ENGINE_PATH", 0) + 1
            elif chatter(e):
                c["UNDETERMINED_SPIN"] = c.get("UNDETERMINED_SPIN", 0) + 1
            else:
                c["PHYSICAL"] += 1
        scored = n - c["WARM_ONLY"]
        out_rows[b] = c
        print(f"  {b:10s} ENGINE {c['ENGINE']:3d}/{scored} ({100 * c['ENGINE'] / max(1, scored):.1f}%)   "
              f"physical {c['PHYSICAL']}   warm-only/chaos {c['WARM_ONLY']}   no-ref {c['NO_REF']}   pass {c['PASS']}"
              f"   [of ENGINE by path rule: {c.get('ENGINE_PATH', 0)}; undetermined-spin {c.get('UNDETERMINED_SPIN', 0)}]")
    json.dump(out_rows, open(os.path.join(out, "headline.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "eval":
        evaluate(sys.argv[2], sys.argv[3])
    elif cmd == "oracle":
        oracle(sys.argv[2])
    else:
        report(sys.argv[2])
