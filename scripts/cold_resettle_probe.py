"""OFFLINE prototype of a generator 'cold re-settle' stage (no production change, read-only on run data).
For each cold-only post-accept reject in the given trees: rebuild from pile.json exactly like the cold gate
(final poses, zero velocity, fresh contact cache, same rim), step until settled with the generator's criterion
(configure_settlement(1 s, 1e-4 m), path criterion, checked every 1/30 s after 1.5 s, cap RESETTLE_S),
record per-part motion during re-settle, then run the unchanged 30 s gate (warm from re-settle snapshot,
and cold rebuild from re-settled poses). usage: cold_resettle_probe.py OUT.jsonl TREE..."""
import json, os, sys
from pathlib import Path
os.environ.update(POST_ACCEPT_SECONDS="30", POST_ACCEPT_PATH_MM="0.5", POST_ACCEPT_ROT_RAD="0.05",
                  POST_ACCEPT_REJECT_MM="1.0", POST_ACCEPT_FLAG_MM="0.1", POST_ACCEPT_COLD="1")
sys.path.insert(0, "/workspace/lego-v13/scripts")
import numpy as np
import legophys
import post_accept_gate as G

RESETTLE_S = float(os.environ.get("RESETTLE_S", 20))
SIDE = "gate-post-accept-30s-path30fps"


def rot_between(q0, q1):
    return 2 * np.arccos(np.clip(np.abs((q0 * q1).sum(1)), 0, 1))


def one(d):
    d = Path(d)
    p = G.check_build(d)
    w = G.cold_world(p)
    P0 = np.asarray(w.poses())
    w.configure_settlement(1., max_motion_m=1e-4)
    every = max(1, round(1 / 30 / w.dt)); settled = False
    while w.time < RESETTLE_S:
        w.step(every)
        if w.time > 1.5 and w.settlement(criterion="path")["settled"]:
            settled = True; break
    s = w.settlement(criterion="path")
    P1 = np.asarray(w.poses())
    dx = np.linalg.norm(P1[:, :3] - P0[:, :3], axis=1) * 1e3
    dr = rot_between(P0[:, 3:], P1[:, 3:])
    contacts = w.current_contacts()
    deepest = max([-g for _, _, g in contacts], default=0.) * 1e3
    snap = bytes(w.save())
    q = dict(p, final_poses_xyzwxyz=P1.tolist())
    warm = G.continue_and_measure(legophys.World.restore(snap), q); warm.pop("_initial_pose_err_m")
    cold = G.continue_and_measure(G.cold_world(q), q); cold.pop("_initial_pose_err_m")
    i, j = int(dx.argmax()), int(dr.argmax())
    keep = lambda r: {k: r[k] for k in ("rejected", "max_net_mm", "max_window_path_mm", "max_window_rot_rad",
                                        "worst_part", "window_path_worst_part", "window_rot_worst_part")}
    return {"pile": str(d), "seed": int(d.parent.name.split("_")[1]),
            "resettle_settled": settled and bool(s["settled"]), "resettle_s": round(w.time, 3),
            "resettle_finite": bool(s["finite"] and np.isfinite(P1).all()), "deepest_overlap_mm": round(deepest, 4),
            "move_max_mm": round(float(dx.max()), 4), "move_p99_mm": round(float(np.percentile(dx, 99)), 4),
            "move_max_part": p["plan"][i]["part_id"],
            "rot_max_rad": round(float(dr.max()), 4), "rot_p99_rad": round(float(np.percentile(dr, 99)), 4),
            "rot_max_part": p["plan"][j]["part_id"], "n_bodies": len(dx),
            "warm": keep(warm), "cold": keep(cold), "passes": not warm["rejected"] and not cold["rejected"]}


def cold_only(tree):
    out = []
    for b in sorted(Path(tree).glob("batch_*")):
        for c in sorted(b.glob(f"seed_*/pile_0001/{SIDE}-cold.json")):
            w = c.with_name(SIDE + ".json")
            if json.loads(c.read_text())  and G.decide(json.loads(c.read_text()))["rejected"] \
                    and not G.decide(json.loads(w.read_text()))["rejected"]:
                out.append(c.parent)
    return out


if __name__ == "__main__":
    out = Path(sys.argv[1]); assert not out.exists(), "refusing to overwrite"
    dirs = [d for t in sys.argv[2:] for d in cold_only(t)]
    print(len(dirs), "cold-only rejects", flush=True)
    import multiprocessing as mp
    with mp.Pool(int(os.environ.get("WORKERS", 6))) as pool, out.open("w") as f:
        for r in pool.imap(one, dirs):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["seed"], r["resettle_settled"], r["move_max_mm"], r["rot_max_rad"], r["passes"], flush=True)
