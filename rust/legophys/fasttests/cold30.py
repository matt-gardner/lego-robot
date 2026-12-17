"""Cold-rebuild 30 s check of accepted piles in legophys and Rapier-Coulomb (coordinator, 0.6.13 cold-retro rejects).
Same poses, ZERO velocity, static boxes from the snapshot, 30 s. Window rule = post_accept_gate.py: reject max net > 1 mm,
or translation path > 0.5 mm, or rotation path > 0.05 rad in any sliding 1 s window. Poses sampled every 15 ticks
(33.3 fps; gate uses 30 fps).
usage: python cold30.py export BATCH_DIR OUT seed_x/pile_0001 ...   (generator build's python)
       python cold30.py legophys OUT TAG                              (any build's python)
       python cold30.py rapier OUT"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SECONDS, EVERY = 30.0, 15
NET, PATH, ROT = 1.0, 0.5, 0.05
OMEGA_THR = 0.05   # rad/s (coordinator: rotational rocking, e.g. s1860 9.6 Hz, ~0.01 mm displacement)


def step_sampled(w, n_ticks, nb, W):
    """Step n_ticks one at a time, appending every tick's |omega| (rad/s, [nb]) to W. Displacement metrics miss
    rotational rocking; peak |omega| and time above OMEGA_THR are reported alongside them."""
    for _ in range(n_ticks):
        w.step(1)
        W.append(np.linalg.norm(np.asarray(w.velocities())[:nb, 3:6], axis=1))


def omega_stats(W, dt_tick, names, focus_idx=None):
    W = np.asarray(W)
    if W.size == 0:
        return {}
    peak = W.max(0); above = (W > OMEGA_THR).sum(0) * dt_tick
    i = int(peak.argmax())
    r = {"omega_peak_rad_s": float(peak[i]), "omega_peak_body": i + 1, "omega_peak_name": names[i],
         "omega_above_s": float(above[i]), "omega_thr_rad_s": OMEGA_THR,
         "omega_movers": [[int(j) + 1, names[j], round(float(peak[j]), 4), round(float(above[j]), 3)]
                          for j in np.argsort(-above) if above[j] >= 0.5][:12]}   # bodies > thr for >= 0.5 s
    if focus_idx:
        r["focus_omega"] = {"peak_rad_s": float(peak[focus_idx].max()), "above_s": float(above[focus_idx].max())}
    return r


def lp_config():
    """legophys.CONFIG (B's profile preset, stick616e+) for the result record; None on older wheels."""
    import legophys
    c = getattr(legophys, "CONFIG", None)
    try:
        return json.loads(json.dumps(c, default=str))
    except Exception:
        return repr(c)


def metrics(P, dt_s, skip_s=0.0):
    """P: [frames, bodies, 7] xyz+wxyz. skip_s: judge only after this time (oracle opening transient)."""
    P = P[int(round(skip_s / dt_s)):]
    X = P[:, :, :3]; Q = P[:, :, 3:7] / np.linalg.norm(P[:, :, 3:7], axis=2, keepdims=True)
    net = np.linalg.norm(X - X[0], axis=2).max(0) * 1e3
    step = np.linalg.norm(np.diff(X, axis=0), axis=2) * 1e3
    dots = np.clip(np.abs((Q[1:] * Q[:-1]).sum(2)), 0, 1); rstep = 2 * np.arccos(dots)
    win = max(1, int(round(1.0 / dt_s)))
    cs = np.vstack([np.zeros(step.shape[1]), np.cumsum(step, 0)]); cr = np.vstack([np.zeros(rstep.shape[1]), np.cumsum(rstep, 0)])
    wp = (cs[win:] - cs[:-win]).max(0); wr = (cr[win:] - cr[:-win]).max(0)
    i, j, k = int(net.argmax()), int(wp.argmax()), int(wr.argmax())
    return {"max_net_mm": float(net[i]), "net_body": i + 1, "max_window_path_mm": float(wp[j]), "path_body": j + 1,
            "max_window_rot_rad": float(wr[k]), "rot_body": k + 1,
            "rejected": bool(net[i] > NET or wp[j] > PATH or wr[k] > ROT),
            "by": [n for n, c in (("net", net[i] > NET), ("path", wp[j] > PATH), ("rot", wr[k] > ROT)) if c]}


def load_scene(st):
    from lp_scene import Scene
    sc = Scene()
    mu = os.environ.get("COLD30_MU")          # oracle diagnostic: override every part's material friction
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; m = json.load(open(b["manifest_path"]))
        if mu:
            m.setdefault("material", {})["friction"] = float(mu)
        sc.add(m, p[:3], p[3:])
    return sc


def run_legophys(out, tag):
    import hashlib, legophys
    from lp_scene import DT
    from frozen import apply_static_boxes
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    with open(os.path.join(out, f"cold30_{tag}.jsonl"), "a") as f:
        for s in sorted(glob.glob(os.path.join(out, "states", "*.json"))):
            st = json.load(open(s)); w = load_scene(st).build()
            why = apply_static_boxes(w, st)
            if why:
                r = {"state": os.path.basename(s), "skipped": why}
            else:
                w.set_velocities([[0.0] * 6 for _ in st["bodies"]])
                P = [np.asarray(w.poses())[:, :7]]
                for _ in range(int(SECONDS / DT) // EVERY):
                    w.step(EVERY); P.append(np.asarray(w.poses())[:, :7])
                r = metrics(np.array(P), EVERY * DT); r.update(state=os.path.basename(s), engine=tag, native=nat, config=lp_config())
                r["net_name"] = st["bodies"][r["net_body"] - 1]["name"]; r["path_name"] = st["bodies"][r["path_body"] - 1]["name"]
                r["rot_name"] = st["bodies"][r["rot_body"] - 1]["name"]
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


def run_rapier(out):
    import oracles
    from lp_scene import DT
    from frozen import add_static_boxes_to_oracle_scene
    pgs = int(os.environ.get("COLD30_PGS", "0"))          # impacts helper: pgs_iterations >= 32 holds resting piles
    skip = float(os.environ.get("COLD30_SKIP_S", "0"))    # judge after the opening transient (~1 s)
    ale = float(os.environ.get("COLD30_ALE", "0"))         # allowed_linear_error (0.01 = 10 um with pgs32 for rest states)
    si = int(os.environ.get("COLD30_SI", "0"))            # solver_iterations (pgs64/si16 for dense clusters)
    extra = {"friction_model": "coulomb"}
    if si:
        extra["solver_iterations"] = si
    if pgs:
        extra["pgs_iterations"] = pgs
    if ale:
        extra["allowed_linear_error"] = ale
    with open(os.path.join(out, f"cold30_rapier{'_pgs%d' % pgs if pgs else ''}{'_ale%g' % ale if ale else ''}{'_si%d' % si if si else ''}{'_mu' + os.environ['COLD30_MU'] if os.environ.get('COLD30_MU') else ''}.jsonl"), "a") as f:
        for s in sorted(glob.glob(os.path.join(out, "states", "*.json"))):
            st = json.load(open(s)); sc = load_scene(st); statics = add_static_boxes_to_oracle_scene(sc, st); nb = len(st["bodies"])
            try:
                fr = oracles.rapier_run(sc, int(SECONDS / DT), fixed=statics, record_every=EVERY,
                                        velocities=[[0.0] * 6] * nb, extra=extra)
                P = np.array([[b[:7] for b in x["bodies"][:nb]] for x in fr])
                r = metrics(P, EVERY * DT); r.update(state=os.path.basename(s), engine="rapier-coulomb", pgs_iterations=pgs or None, allowed_linear_error=ale or None, solver_iterations=si or None,
                                                     geom_tol=os.environ.get("FASTTESTS_GEOM_TOL", "5e-6"))
                if skip:
                    r["after_skip"] = metrics(P, EVERY * DT, skip); r["skip_s"] = skip
                r["net_name"] = st["bodies"][r["net_body"] - 1]["name"]; r["path_name"] = st["bodies"][r["path_body"] - 1]["name"]
                r["rot_name"] = st["bodies"][r["rot_body"] - 1]["name"]
            except Exception as e:
                r = {"state": os.path.basename(s), "error": repr(e)[:300]}
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


def run_restore(out, tag):
    """Warm arm: World.restore(world.snapshot) on this build (native-build continuation if the build matches), 30 s."""
    import hashlib, legophys
    from lp_scene import DT
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    with open(os.path.join(out, f"restore30_{tag}.jsonl"), "a") as f:
        for s in sorted(glob.glob(os.path.join(out, "states", "*.json"))):
            st = json.load(open(s))
            w = legophys.World.restore(open(os.path.join(st["source"], "world.snapshot"), "rb").read())
            nb = len(st["bodies"])
            P = [np.asarray(w.poses())[:nb, :7]]; Wm = []
            for _ in range(int(SECONDS / DT) // EVERY):
                step_sampled(w, EVERY, nb, Wm); P.append(np.asarray(w.poses())[:nb, :7])
            r = metrics(np.array(P), EVERY * DT); r.update(state=os.path.basename(s), engine=tag, native=nat, config=lp_config(), arm="warm_restore",
                                                         native_match=st["native_sha256"][:8] == nat)
            bn = [b["name"] for b in st["bodies"]]; focus = os.environ.get("COLD30_PART")
            r.update(omega_stats(Wm, DT, bn, [i for i, nm in enumerate(bn) if nm == focus] if focus else None))
            for k in ("net", "path", "rot"):
                r[f"{k}_name"] = st["bodies"][r[f"{k}_body"] - 1]["name"]
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


def prod_cold_world(pile_dir, jitter_seed=None, sigma=1e-6):
    """Production post_accept_gate.py COLD builder (helper/data/pile-generator-v13-rim e86b845): pile.json plan manifests
    (sha-checked), final_poses_xyzwxyz, zero velocity, scene.rim boxes via add_static_box. Optional xyz jitter."""
    import hashlib, legophys
    from pathlib import Path
    p = json.load(open(os.path.join(pile_dir, "pile.json")))
    lst = json.loads(Path(p["pile_eligible_list"]["path"]).read_text())
    manifest = {i["part_id"]: i["manifest"] for i in lst["parts"]}
    rng = np.random.default_rng(jitter_seed) if jitter_seed else None
    texts, w = {}, None
    for pl, ps in zip(p["plan"], p["final_poses_xyzwxyz"]):
        pid = pl["part_id"]
        if pid not in texts:
            b = Path(manifest[pid]).read_bytes()
            if hashlib.sha256(b).hexdigest() != pl["manifest_sha256"]:
                raise RuntimeError(f"manifest hash mismatch for {pid}")
            texts[pid] = b.decode()
        xyz, q = [float(v) for v in ps[:3]], [float(v) for v in ps[3:]]
        if rng is not None:
            xyz = list(np.asarray(xyz) + rng.normal(0, sigma, 3))
        if w is None:
            w = legophys.World.from_catalog_part(texts[pid], xyz=xyz, wxyz=q)
            for c, h in ((p.get("scene") or {}).get("rim") or {}).get("boxes", []):
                w.add_static_box([float(v) for v in c], [float(v) for v in h], [1., 0., 0., 0.])
        else:
            w.add_catalog_part(texts[pid], xyz, q)
    return w, [pl["part_id"] for pl in p["plan"]]


def run_prod(pile_dir, tag, out_jsonl, seeds):
    """Cold 30 s on production's builder; seeds: 0 = no jitter, k>0 = 1e-6 m xyz jitter seed k."""
    import hashlib, legophys
    nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
    with open(out_jsonl, "a") as f:
        for sd in seeds:
            w, names = prod_cold_world(pile_dir, sd or None)
            n = len(names); dt = w.dt
            P = [np.asarray(w.poses())[:n, :7]]; Wm = []
            mark = os.environ.get("COLD30_TICKMARK") == "1"
            for j in range(int(round(SECONDS / dt)) // EVERY):
                if mark:
                    for t in range(EVERY):
                        sys.stderr.write(f"TICK {j * EVERY + t + 1}\n"); sys.stderr.flush(); step_sampled(w, 1, n, Wm)
                else:
                    step_sampled(w, EVERY, n, Wm)
                P.append(np.asarray(w.poses())[:n, :7])
            r = metrics(np.array(P), EVERY * dt)
            Pa = np.array(P); netb = np.linalg.norm(Pa[-1, :, :3] - Pa[0, :, :3], axis=1) * 1e3
            r["movers"] = [int(i) + 1 for i in np.argsort(-netb) if netb[i] > 0.1][:12]   # 1-based ids, net > 0.1 mm
            q0 = Pa[0, :, 3:7] / np.linalg.norm(Pa[0, :, 3:7], axis=1, keepdims=True)
            q1 = Pa[-1, :, 3:7] / np.linalg.norm(Pa[-1, :, 3:7], axis=1, keepdims=True)
            rotb = 2 * np.arccos(np.clip(np.abs((q0 * q1).sum(1)), 0, 1))
            r["rot_movers"] = [int(i) + 1 for i in np.argsort(-rotb) if rotb[i] > 0.05][:12]   # net rotation > 0.05 rad
            focus = os.environ.get("COLD30_PART")
            fidx = [i for i, nm in enumerate(names) if nm == focus] if focus else None
            r.update(omega_stats(Wm, dt, names, fidx))
            if focus:
                idx = [i for i, n in enumerate(names) if n == focus]
                if idx:
                    sub = np.array(P)[:, idx, :]
                    m = metrics(sub, EVERY * dt)
                    r["focus"] = {"part": focus, "n": len(idx), "net_mm": m["max_net_mm"],
                                  "window_path_mm": m["max_window_path_mm"], "window_rot_rad": m["max_window_rot_rad"]}
            r.update(pile=pile_dir, engine=tag, native=nat, config=lp_config(), builder="prod_post_accept_e86b845", jitter_seed=sd, sigma_m=1e-6 if sd else 0)
            for k in ("net", "path", "rot"):
                r[f"{k}_name"] = names[r[f"{k}_body"] - 1]
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prod":                 # cold30.py prod PILE_DIR TAG OUT_JSONL seed,seed,...
        run_prod(sys.argv[2], sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5].split(",")])
    elif cmd == "restore":
        run_restore(sys.argv[2], sys.argv[3])
    elif cmd == "export":
        import rejudge
        rejudge.export(sys.argv[2], "acc", sys.argv[3], piles=sys.argv[4:])
    elif cmd == "legophys":
        run_legophys(sys.argv[2], sys.argv[3])
    elif cmd == "rapier":
        run_rapier(sys.argv[2])
