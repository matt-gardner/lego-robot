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
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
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
                r = metrics(np.array(P), EVERY * DT); r.update(state=os.path.basename(s), engine=tag, native=nat)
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
    with open(os.path.join(out, f"cold30_rapier{'_pgs%d' % pgs if pgs else ''}{'_ale%g' % ale if ale else ''}{'_si%d' % si if si else ''}.jsonl"), "a") as f:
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
            P = [np.asarray(w.poses())[:nb, :7]]
            for _ in range(int(SECONDS / DT) // EVERY):
                w.step(EVERY); P.append(np.asarray(w.poses())[:nb, :7])
            r = metrics(np.array(P), EVERY * DT); r.update(state=os.path.basename(s), engine=tag, native=nat, arm="warm_restore",
                                                         native_match=st["native_sha256"][:8] == nat)
            for k in ("net", "path", "rot"):
                r[f"{k}_name"] = st["bodies"][r[f"{k}_body"] - 1]["name"]
            f.write(json.dumps(r) + "\n"); f.flush(); print(json.dumps(r), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "restore":
        run_restore(sys.argv[2], sys.argv[3])
    elif cmd == "export":
        import rejudge
        rejudge.export(sys.argv[2], "acc", sys.argv[3], piles=sys.argv[4:])
    elif cmd == "legophys":
        run_legophys(sys.argv[2], sys.argv[3])
    elif cmd == "rapier":
        run_rapier(sys.argv[2])
