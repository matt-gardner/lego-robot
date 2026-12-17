"""Rapier oracle-config probe on a resting accepted pile. Each config runs T s from pile.json final poses
(velocities zero, or final_velocities with --finalvel), and reports the max per-body net motion in the last 2 s and
how many bodies exceed 0.1 mm there. Configs are oracle spec overrides ("extra"); geometry tolerance and subset
radius (around body CREEPER, 0 = whole pile) are separate.
usage: rapier_probe.py PILE_DIR CREEPER_PART T CONFIG_JSON [--finalvel] >> out.jsonl
CONFIG_JSON e.g. '{"name":"lu016_300hz","extra":{"length_unit":0.016,"contact_hz":300},"tol":5e-6,"subset_m":0}'"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, "/workspace/lp-stress/rust/legophys/fasttests")
os.environ.setdefault("FASTTESTS_RAPIER", "/workspace/cargo-stress/release/fasttests-oracle-rapier")
import oracle_geom, oracles
from lp_scene import Scene
pdir, creeper, T, cfg = sys.argv[1], sys.argv[2], float(sys.argv[3]), json.loads(sys.argv[4]); fv = "--finalvel" in sys.argv
oracle_geom.segments_for.__defaults__ = (0.0, cfg.get("tol", 5e-6))
sdir = os.path.dirname(pdir.rstrip("/")); pj = json.load(open(os.path.join(pdir, "pile.json")))
man = json.load(open(os.path.join(sdir, "manifest.json")))["parts"]
ids = [r["part_id"] for r in pj["plan"]]; poses = pj["final_poses_xyzwxyz"]
vel = pj["final_velocities"] if fv else [[0.0] * 6] * len(poses)
ci = ids.index(creeper)
idx = list(range(len(poses)))
if cfg.get("subset_m"):
    c = np.array(poses[ci][:2]); idx = [i for i in idx if np.linalg.norm(np.array(poses[i][:2]) - c) < cfg["subset_m"]]
sc = Scene()
for i in idx:
    sc.add(json.load(open(man[ids[i]]["manifest"])), poses[i][:3], poses[i][3:])
rim = (pj.get("scene") or {}).get("rim") or {"boxes": []}
for c, h in rim["boxes"]:
    sc.add({"schema": "rust-catalog-part-v1", "part_id": "rim", "shapes": [{"kind": "box", "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]}, "half_extents_m": h}],
            "material": {"friction": 1.0, "density_kg_m3": 1050.0}}, c, [1, 0, 0, 0])
nb = len(idx); fixed = tuple(range(nb, nb + len(rim["boxes"])))
N = int(round(T / 0.002)); ev = 25
t0 = time.time()
fr = oracles.rapier_run(sc, N, fixed=fixed, record_every=ev, velocities=[vel[i] for i in idx] + [None] * len(fixed), extra=cfg.get("extra", {}))
X = np.array([[b[:3] for b in f["bodies"][:nb]] for f in fr]); k2 = len(X) - int(2.0 / (ev * 0.002)) - 1
m = np.linalg.norm(X[-1] - X[k2], axis=1) * 1e3; m1 = np.linalg.norm(X[int(1.0 / (ev * 0.002)) - 1] - X[0], axis=1) * 1e3
j = int(m.argmax())
print(json.dumps({"pile": pdir.split("/")[-2], "config": cfg["name"], "start": "final_velocities" if fv else "zero", "T": T,
                  "n_bodies": nb, "last2s_max_mm": float(m.max()), "last2s_part": ids[idx[j]], "n_last2s_gt_0p1": int((m > 0.1).sum()),
                  "creeper_last2s_mm": float(m[idx.index(ci)]), "first1s_max_mm": float(m1.max()), "wall_s": time.time() - t0, "cfg": cfg}), flush=True)
