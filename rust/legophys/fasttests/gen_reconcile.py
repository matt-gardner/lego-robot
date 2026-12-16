"""Reconcile generator 'settled' path (pile.json settlement) with the cold-rebuild triage for a failed attempt.
Prints the generator's worst body (translation path, rotation path, radius, bound), its final velocity, the
generation-recording motion of that body over the last 1 s, and (optional) cold legophys + Rapier motion from the
final poses + velocities for 2 s, reporting both net displacement and path length in the 2nd second, plus the
same body's speed at t=0.
usage: python gen_reconcile.py ATTEMPT_DIR [--sim]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
d = sys.argv[1]; sim = "--sim" in sys.argv
pj = json.load(open(os.path.join(d, "pile.json")))
s = pj["settlement"]; i = s["worst_path_index"]; b = s["bodies"][i]
out = {"attempt": os.path.basename(d), "part": pj["plan"][i]["part_id"], "index0": i,
       "worst_path_mm": s["worst_path_m"] * 1e3, "translation_path_mm": b["translation_path_m"] * 1e3,
       "rotation_path_rad": b["rotation_path_rad"], "radius_mm": b["radius_m"] * 1e3,
       "final_lin_speed_mm_s": float(np.linalg.norm(pj["final_velocities"][i][:3]) * 1e3),
       "final_ang_speed_rad_s": float(np.linalg.norm(pj["final_velocities"][i][3:])),
       "spawn_time_s": pj["plan"][i].get("spawn_time_s"), "simulated_s": pj.get("simulated_s")}
try:
    z = np.load(os.path.join(d, "generation-poses.npz"))
    T = z["time_s"]; P = z[[k for k in z.files if k != "time_s"][0]]
    m = T >= T[-1] - 1.0
    X = P[m][:, i, :3]
    out["rec_last1s_translation_path_mm"] = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum() * 1e3)
    out["rec_last1s_net_mm"] = float(np.linalg.norm(X[-1] - X[0]) * 1e3)
except Exception as e:
    out["rec_error"] = repr(e)[:120]
if sim:
    import oracles
    from lp_scene import Scene
    pieces = os.path.join(os.path.dirname(d), "pieces")
    sc = Scene()
    for p, ps in zip(pj["plan"], pj["final_poses_xyzwxyz"]):
        sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), ps[:3], ps[3:])
    boxes = [(g["pos"], g["half_size"], g.get("quat", [1.0, 0, 0, 0])) for g in pj.get("static_geometry", []) if g.get("type") == "box"]
    w = sc.build()
    for c, h, q in boxes:
        w.add_static_box(list(c), list(h), list(q))
    w.set_velocities(pj["final_velocities"])
    X = [np.asarray(w.poses())[i, :3]]
    for _ in range(1000):
        w.step(1); X.append(np.asarray(w.poses())[i, :3])
    X = np.array(X)
    out["lp_cold_2nd_s_path_mm"] = float(np.linalg.norm(np.diff(X[500:], axis=0), axis=1).sum() * 1e3)
    out["lp_cold_2nd_s_net_mm"] = float(np.linalg.norm(X[-1] - X[500]) * 1e3)
    out["lp_cold_1st_s_path_mm"] = float(np.linalg.norm(np.diff(X[:501], axis=0), axis=1).sum() * 1e3)
    import copy
    from lp_scene import box
    rs = copy.deepcopy(sc); n = len(sc.items)
    for k, (c, h, q) in enumerate(boxes):
        rs.add(box(f"rim{k}", list(h), friction=1.0), list(c))
    fr = oracles.rapier_run(rs, 1000, fixed=tuple(range(n, n + len(boxes))), record_every=1,
                            velocities=pj["final_velocities"] + [None] * len(boxes), extra={"friction_model": "coulomb"})
    R = np.array([f["bodies"][i][:3] for f in fr])
    out["rapier_2nd_s_path_mm"] = float(np.linalg.norm(np.diff(R[500:], axis=0), axis=1).sum() * 1e3)
    out["rapier_2nd_s_net_mm"] = float(np.linalg.norm(R[-1] - R[500]) * 1e3)
    out["rapier_1st_s_path_mm"] = float(np.linalg.norm(np.diff(R[:501], axis=0), axis=1).sum() * 1e3)
print(json.dumps(out))
