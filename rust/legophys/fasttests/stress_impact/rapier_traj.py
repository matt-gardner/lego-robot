"""Rapier + legophys 30 s trajectories for one accepted pile (Matt's video request).
Start state: pile.json final poses; velocities zero (mode cold) or pile.json final_velocities (mode final-vel).
Rapier settings (recorded in the npz): Rapier 0.29 f64 test oracle (fasttests oracle_rapier), Coulomb friction,
friction combine Max, restitution 0, length_unit 1 mm, contact_natural_frequency 700 Hz, 8 substeps (solver
iterations), dt 2 ms, NO rolling resistance (Rapier has none; legophys has 0.6.5 rolling resistance), geometry =
oracle_geom conversion at GEOM_TOL (default 5e-6 m sag), whole pile (no subset), table 800x800x20 mm cuboid
(friction 1.0) and the v13 rim as 4 FIXED box bodies (friction 1.0).
Saves rl-rest/rapier-traj/<pile>__<mode>.npz with rapier_poses[f, body, 7], legophys_poses[f, body, 7],
times_s, part_ids, manifest_paths, settings_json, and last-5-s net motion per body for both engines.
usage: rapier_traj.py PILE_DIR cold|final-vel [T=30]"""
import hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import legophys, oracle_geom, oracles
from lp_scene import Scene
pdir, mode = sys.argv[1], sys.argv[2]; T = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
TOL = float(os.environ.get("GEOM_TOL", "5e-6")); oracle_geom.segments_for.__defaults__ = (0.0, TOL)
XTRA = json.loads(os.environ.get("RAPIER_EXTRA", "{}"))
SUFFIX = "".join(f"__{k}{v}" for k, v in sorted(XTRA.items()))
DT = 0.002; EVERY = 17; N = int(round(T / DT)) // EVERY * EVERY
sdir = os.path.dirname(pdir.rstrip("/")); pj = json.load(open(os.path.join(pdir, "pile.json")))
man = json.load(open(os.path.join(sdir, "manifest.json")))["parts"]
paths = [man[r["part_id"]]["manifest"] if os.path.exists(man[r["part_id"]]["manifest"]) else os.path.join(sdir, "pieces", r["part_id"] + ".json") for r in pj["plan"]]
poses = pj["final_poses_xyzwxyz"]
vel = [[0.0] * 6 for _ in poses] if mode == "cold" else pj["final_velocities"]
sc = Scene()
for pth, p in zip(paths, poses):
    sc.add(json.load(open(pth)), p[:3], p[3:])
rim = (pj.get("scene") or {}).get("rim") or {"boxes": []}
n = len(poses)
for c, h in rim["boxes"]:
    sc.add({"schema": "rust-catalog-part-v1", "part_id": "rim", "shapes": [{"kind": "box", "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]}, "half_extents_m": h}],
            "material": {"friction": 1.0, "density_kg_m3": 1050.0}}, c, [1, 0, 0, 0])
fixed = tuple(range(n, n + len(rim["boxes"])))
t0 = time.time()
fr = oracles.rapier_run(sc, N, fixed=fixed, record_every=EVERY, velocities=vel + [None] * len(fixed),
                        extra={"friction_model": "coulomb", **XTRA})
R = np.array([[b[:7] for b in f["bodies"][:n]] for f in fr]); tr = time.time() - t0
# legophys (running build), same start, same frames
w = None
for r, pth, p in zip(pj["plan"], paths, poses):
    if w is None:
        w = legophys.World.from_catalog_part(open(pth).read(), xyz=list(p[:3]), wxyz=list(p[3:]))
        for c, h in rim["boxes"]:
            w.add_static_box(list(map(float, c)), list(map(float, h)), [1., 0., 0., 0.])
    else:
        w.add_catalog_part(open(pth).read(), list(p[:3]), list(p[3:]))
w.set_velocities(vel)
L = []
for _ in range(N // EVERY):
    w.step(EVERY); L.append(np.asarray(w.poses())[:n, :7])
L = np.array(L); times = (np.arange(len(R)) + 1) * EVERY * DT
k5 = int(np.searchsorted(times, times[-1] - 5.0))
last5 = lambda X: np.linalg.norm(X[-1, :, :3] - X[k5, :, :3], axis=1) * 1e3
settings = {"oracle": "fasttests oracle_rapier (rapier3d-f64 0.29)", "friction_model": "coulomb", "friction_combine": "max",
            "restitution": 0, "length_unit_m": 0.001, "contact_natural_frequency_hz": 700, "solver_iterations_substeps": 8,
            "dt_s": DT, "rolling_resistance": "absent in Rapier", "geom_tol_m": TOL, "subset": "whole pile (no subset)",
            "table": "cuboid half [0.4,0.4,0.01] center z -0.013, friction 1.0", "rim": "4 fixed box bodies, friction 1.0" if fixed else "none",
            "start": mode, "frames_every_ticks": EVERY, "fps": 1 / (EVERY * DT), "extra_overrides": XTRA,
            "legophys_native": hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()}
name = pdir.split("lego-canonical/")[-1].replace("/", "__")
os.makedirs("rl-rest/rapier-traj", exist_ok=True)
lr, ll = last5(R), last5(L)
np.savez_compressed(f"rl-rest/rapier-traj/{name}__{mode}{SUFFIX}.npz", rapier_poses=R.astype(np.float32), legophys_poses=L.astype(np.float32),
                    times_s=times, part_ids=np.array([r["part_id"] for r in pj["plan"]]), manifest_paths=np.array(paths),
                    settings_json=json.dumps(settings), rapier_last5s_net_mm=lr, legophys_last5s_net_mm=ll,
                    pile_dir=pdir, rim_boxes=json.dumps(rim["boxes"]))
print(json.dumps({"pile": name, "mode": mode, "extra": XTRA, "rapier_wall_s": tr, "rapier_last5_max_mm": float(lr.max()), "rapier_last5_body": int(lr.argmax()),
                  "rapier_last5_part": pj["plan"][int(lr.argmax())]["part_id"], "n_rapier_last5_gt_0p1": int((lr > 0.1).sum()),
                  "legophys_last5_max_mm": float(ll.max()), "legophys_last5_body": int(ll.argmax()), "n_legophys_last5_gt_0p1": int((ll > 0.1).sum()),
                  "rapier_lost": int((R[-1, :, 2] < -0.05).sum())}))
