"""Mid-settle triage: restore each pile's tick-N snapshot on its own build (warm), run 2 s, take the worst
mover in the 2nd second, then run Lego-scale Rapier (8 substeps; and Coulomb) on the whole pile from the same
poses AND velocities, same window. Classes: PHYSICAL / SOLVER / SOLVER_FRICTION / SETTLED (nothing moves > 0.1 mm).
usage: python triage_mid.py OUT.jsonl ROOT [TICK=12000]   (SHARD=i/n env)"""
import glob, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import legophys, oracles
from lp_scene import DT, Scene
from frozen import add_static_boxes_to_oracle_scene, state_static_boxes

MOVE = 0.1


def _snap(seed_dir, tick):
    if tick == "end":  # end state of a failed attempt (or the accepted pile)
        import glob as _g
        c = sorted(_g.glob(os.path.join(seed_dir, "failed_attempt_*", "world.snapshot"))) or \
            sorted(_g.glob(os.path.join(seed_dir, "pile_*", "world.snapshot")))
        return c[0] if c else None
    p = os.path.join(seed_dir, f"tick{tick}.snapshot")
    return p if os.path.exists(p) else None


def run(seed_dir, tick, S=2.0):
    snap = _snap(seed_dir, tick)
    w = legophys.World.restore(open(snap, "rb").read())
    mp = os.path.join(seed_dir, "run", "manifest.json")
    run_dir = os.path.dirname(mp) if os.path.exists(mp) else seed_dir
    man = json.load(open(os.path.join(run_dir, "manifest.json")))
    names = [p["name"].split("#")[0] for p in w.body_mass_properties()]
    P, V = w.poses(), w.velocities()
    c0 = sorted(w.current_contacts(), key=lambda t: t[2])
    ov0 = float(max(-c0[0][2], 0.0) * 1e3) if c0 else 0.0
    ov0_pair = [names[a - 1] if 0 < a <= len(names) else str(a) for a in c0[0][:2]] if c0 else []
    n = int(S / DT) // 25
    X = []
    t0 = time.time()
    for k in range(n):
        w.step(25)
        X.append(np.array(w.poses())[:, :3])
    X = np.array(X)
    h = n // 2
    mv = np.linalg.norm(X[h:] - X[h - 1], axis=2).max(0) * 1e3
    i = int(np.argmax(mv))
    row = {"seed": os.path.basename(seed_dir), "tick": tick, "bodies": len(names), "body": i + 1, "name": names[i],
           "L": float(mv[i]), "L_median": float(np.median(mv)), "L_n_moving": int((mv > MOVE).sum()), "L_wall": time.time() - t0}
    sc = Scene()
    for p, nm in zip(P, names):
        sc.add(json.load(open(man["parts"][nm]["manifest"] if os.path.exists(man["parts"][nm]["manifest"])
                              else os.path.join(run_dir, "pieces", nm + ".json"))), p[:3], p[3:])
    statics = add_static_boxes_to_oracle_scene(sc, {"static_boxes": state_static_boxes(w)})
    nb = len(names)
    for key, extra in (("R", {}), ("RC", {"friction_model": "coulomb"})):
        fr = oracles.rapier_run(sc, int(S / DT), fixed=statics, record_every=25, velocities=list(V), extra=extra)
        Y = np.array([[b[:3] for b in f["bodies"][:nb]] for f in fr])
        hh = len(Y) // 2
        rm = np.linalg.norm(Y[hh:] - Y[hh], axis=2).max(0) * 1e3
        row[key] = float(rm[i]); row[key + "_median"] = float(np.median(rm)); row[key + "_n_moving"] = int((rm > MOVE).sum())
    L = row["L"]
    if L < MOVE:
        row["class"] = "SETTLED"
    elif row["R"] >= max(MOVE, 0.5 * L):
        row["class"] = "PHYSICAL"
    elif row["RC"] >= max(MOVE, 0.5 * L):
        row["class"] = "SOLVER_FRICTION"
    else:
        row["class"] = "SOLVER"
    # B (s882): a SOLVER mover in a state that already carries a > 1 mm overlap is depenetration of an earlier
    # sink (harvest/onset problem), not creep.
    row["overlap_t0_mm"], row["overlap_t0_pair"] = ov0, ov0_pair
    if row["class"] == "SOLVER" and ov0 > 1.0:
        row["class"] = "DEPENETRATION"
    return row


def main():
    out, root = sys.argv[1], sys.argv[2]
    tick = sys.argv[3] if len(sys.argv) > 3 else "12000"
    tick = tick if tick == "end" else int(tick)
    dirs = sorted(d for d in glob.glob(os.path.join(root, "seed_*")) if os.path.isdir(d) and _snap(d, tick))
    if tick == "end":  # only failed attempts
        dirs = [d for d in dirs if glob.glob(os.path.join(d, "failed_attempt_*", "world.snapshot"))]
    if os.environ.get("SHARD"):
        a, b = map(int, os.environ["SHARD"].split("/"))
        dirs = dirs[a::b]
    with open(out, "a") as f:
        for d in dirs:
            try:
                row = run(d, tick)
            except Exception as e:
                row = {"seed": os.path.basename(d), "class": "ERROR", "error": repr(e)[:300]}
            f.write(json.dumps(row) + "\n"); f.flush()
            print(row["seed"], row.get("name"), row["class"], {k: round(row[k], 3) for k in ("L", "R", "RC", "L_median", "R_median") if k in row}, flush=True)


if __name__ == "__main__":
    main()
