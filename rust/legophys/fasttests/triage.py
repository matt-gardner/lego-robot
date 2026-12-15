"""Root-cause triage of pile movers (legophys vs Lego-scale Rapier variants).

Population: failed piles (pile-failure-classes-001/<v>.json rows) + accepted piles whose post-accept
5 s continuation moved > 0.1 mm (pile-post-accept-001/<v>.json). Worst mover per pile.
For each case (whole pile, cold from pile.json final poses AND velocities via set_velocities if available):
  L    legophys (wheel under test) mover displacement over S s; also warm restore of world.snapshot if the
       native matches (same build only)
  R    Rapier Lego scale, 8 substeps, Simplified friction (reference)
  R1   Rapier 1 substep (legophys substepping)
  RC   Rapier Coulomb friction, 8 substeps (legophys friction model)
  RI   Rapier 1 substep + Coulomb (legophys ingredients)
Classes (thresholds MOVE = 0.1 mm over S):
  SQUEEZE   L > 50 mm or legophys speed > 1 m/s (jam/explosion)
  PHYSICAL  R moves too (R >= MOVE and R >= 0.5 L): genuinely unstable pile
  SUBSTEP   R holds, R1 moves, RC holds
  FRICTION  R holds, RC moves, R1 holds
  INGREDIENTS  R holds, only RI (both together) moves
  CONTACT-SET  R, R1, RC and RI all hold while legophys moves: the solver ingredients do not explain it,
               the contact set/geometry does (inferred; confirm with A's contacts_sbs)
  NOREPRO   legophys does not reproduce motion from the state (L < MOVE)
usage: python triage.py OUT.jsonl VERSION [S=1.0] [limit]
"""
import hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import legophys
import harvest, oracles
from lp_scene import DT, Scene

ROOTS = {"v11": "/mnt/dockyard/lego-robot-data/lego-canonical/piles-rust-v11-067-list23"}
CLS = "/mnt/dockyard/lego-robot-data/outputs/pile-failure-classes-001/{}.json"
POST = "/mnt/dockyard/lego-robot-data/outputs/pile-post-accept-001/{}.json"
SDIR = "/mnt/dockyard/lego-robot-data/outputs/physics-fasttests-001/harvest/states"
MOVE = 0.1


def population(v):
    root = ROOTS[v]
    out = {}
    for r in json.load(open(CLS.format(v)))["rows"]:
        out.setdefault(r["pile"], {"pile": r["pile"], "body": int(r["body_index"]) + 1, "part": r["part"],
                                   "source": "failed:" + r["class"], "recorded_mm": r["net_mm"]})
    if os.path.exists(POST.format(v)):
        for r in json.load(open(POST.format(v)))["rows"]:
            if r["max_net_mm"] > MOVE:
                out.setdefault(r["pile"], {"pile": r["pile"], "body": int(r["worst_index"]) + 1, "part": r["worst_part"],
                                           "source": "post-accept", "recorded_mm": r["max_net_mm"]})
    return root, sorted(out.values(), key=lambda x: -x["recorded_mm"])


def rapier_move(sc, vel, steps, idx, extra):
    """Mover displacement in the SECOND half of the run (after the cold-start transient), plus pile median."""
    fr = oracles.rapier_run(sc, steps, fixed=(), record_every=25, velocities=vel, extra=extra)
    X = np.array([[b[:3] for b in f["bodies"]] for f in fr])
    h = len(X) // 2
    mv = np.linalg.norm(X[h:] - X[h], axis=2).max(0) * 1e3
    return float(mv[idx]), float(np.median(mv))


def classify(L, vmax, R, R1, RC, RI):
    if L > 50 or vmax > 1.0:
        return "SQUEEZE"
    if L < MOVE:
        return "NOREPRO"
    if R >= MOVE and R >= 0.5 * L:
        return "PHYSICAL"
    r1, rc, ri = R1 >= max(MOVE, 0.5 * L), RC >= max(MOVE, 0.5 * L), RI >= max(MOVE, 0.5 * L)
    if r1 and not rc:
        return "SUBSTEP"
    if rc and not r1:
        return "FRICTION"
    if r1 and rc:
        return "SUBSTEP+FRICTION"
    if ri:
        return "INGREDIENTS"
    return "CONTACT-SET"


def run_case(root, c, S):
    pj = os.path.join(root, c["pile"], "pile.json")
    sp = os.path.join(SDIR, "triage_" + c["pile"].replace("/", "__") + ".json")
    if not os.path.exists(sp):
        harvest.state_from_pile(pj, sp)
    st = json.load(open(sp))
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    vel = [b.get("vel", [0] * 6) for b in st["bodies"]]
    idx = c["body"] - 1
    row = dict(c, bodies=len(st["bodies"]), name=st["bodies"][idx]["name"])
    w = sc.build()
    if hasattr(w, "set_velocities"):
        w.set_velocities(vel)
        row["legophys_velocities"] = True
    P0 = np.array(w.poses())[:, :3]
    mx = np.zeros(len(P0)); vmax = 0.0
    n = int(S / DT) // 25
    t0 = time.time()
    for k in range(n):
        w.step(25)
        if k == n // 2 - 1:
            P0 = np.array(w.poses())[:, :3]
            mx = np.zeros(len(P0))
        mx = np.maximum(mx, np.linalg.norm(np.array(w.poses())[:, :3] - P0, axis=1))
        vmax = max(vmax, float(np.linalg.norm(np.array(w.velocities())[:, :3], axis=1).max()))
    row.update(L=float(mx[idx] * 1e3), L_median=float(np.median(mx) * 1e3), L_vmax=vmax, L_wall=time.time() - t0)
    # warm, same build only
    snap = os.path.join(root, c["pile"], "world.snapshot")
    native = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()
    pile_native = json.load(open(pj))["engine"].get("native_sha256")
    if os.path.exists(snap) and native == pile_native:
        ww = legophys.World.restore(open(snap, "rb").read())
        Q0 = np.array(ww.poses())[idx, :3]; m = 0.0
        n = int(S / DT) // 25
        for k in range(n):
            ww.step(25)
            if k == n // 2 - 1:
                Q0 = np.array(ww.poses())[idx, :3]; m = 0.0
            m = max(m, float(np.linalg.norm(np.array(ww.poses())[idx, :3] - Q0)))
        row["L_warm"] = m * 1e3
    steps = int(S / DT)
    for key, extra in (("R", {}), ("R1", {"solver_iterations": 1}), ("RC", {"friction_model": "coulomb"}),
                       ("RI", {"solver_iterations": 1, "friction_model": "coulomb"})):
        try:
            row[key], row[key + "_median"] = rapier_move(sc, vel, steps, idx, extra)
        except Exception as e:
            row[key + "_error"] = repr(e)[:200]
            row[key] = float("nan")
    row["oracle_max_dev_um"] = oracles.rapier_run.last_max_deviation_m * 1e6
    Leff = max(row["L"], row.get("L_warm", 0.0))
    row["L_eff"] = Leff
    row["class"] = classify(Leff, row["L_vmax"], row["R"], row["R1"], row["RC"], row["RI"])
    return row


def main():
    out, v = sys.argv[1], sys.argv[2]
    S = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    lim = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 6
    shard = os.environ.get("SHARD")  # "i/n"
    root, pop = population(v)
    pop = pop[:lim]
    if shard:
        i, n = map(int, shard.split("/"))
        pop = pop[i::n]
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["pile"] for l in open(out)}
    with open(out, "a") as f:
        for c in pop:
            if c["pile"] in done:
                continue
            try:
                row = run_case(root, c, S)
            except Exception as e:
                row = dict(c, error=repr(e)[:300], **{"class": "ERROR"})
            f.write(json.dumps(row) + "\n"); f.flush()
            print(c["pile"], row.get("name"), row["class"], {k: round(row[k], 3) for k in ("L", "L_warm", "R", "R1", "RC", "RI") if isinstance(row.get(k), float)}, flush=True)


if __name__ == "__main__":
    main()
