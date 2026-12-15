"""Generator replay in the Rapier oracle.

1. Run the real generator on the current wheel (generation.generate, keep the output dir) to get the
   spawn plan (part, pose, spawn time) for a seed.
2. Replay that plan OPEN-LOOP in Lego-scale Rapier (bodies enabled at their spawn tick), same dt, same
   total simulated time.
3. Apply the generator's acceptance to the Rapier run: settled (per-body translation path over the final
   1 s <= 0.1 mm, plus rotation path x collision radius), deepest overlap <= 1 mm (legophys's own cold
   geometry query on Rapier's final poses), hard motion (A's thresholds: >1 m/s or >100 rad/s after
   last spawn + 0.6 s), on-table.
usage: python rapier_replay.py SEED [PARTS=30] [SETTLE=10] [extra-json]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import generation, oracles
from lp_scene import DT, Scene, max_overlap


def replay(seed, parts=30, settle=10.0, extra=None, keep=False):
    g = generation.generate(seed, parts, settle)
    att = [json.loads(l) for l in open(os.path.join(g["dir"], "attempts.jsonl"))][-1]
    pdir = os.path.join(g["dir"], att["pile"])
    pile = json.load(open(os.path.join(pdir, "pile.json")))
    pieces = os.path.join(g["dir"], "pieces")
    sc = Scene()
    spawn = []
    for p in pile["plan"]:
        sc.add(json.load(open(os.path.join(pieces, p["part_id"] + ".json"))), p["spawn_xyz_m"], p["spawn_wxyz"])
        spawn.append(int(round(p["spawn_time_s"] / DT)))
    total = int(round(pile["simulated_s"] / DT))
    every = 15  # 1/33 s
    import subprocess
    bodies = [{"manifest": json.loads(m), "xyz": x, "wxyz": q, "fixed": False, "spawn_tick": spawn[i]}
              for i, (m, x, q) in enumerate(sc.items)]
    import oracle_geom
    for b in bodies:
        b["manifest"]["shapes"], _ = oracle_geom.convert(b["manifest"]["shapes"])
    spec = {"dt": DT, "steps": total, "record_every": every,
            "table": {"half": [0.4, 0.4, 0.01], "center": [0, 0, -0.013], "friction": 1.0}, "bodies": bodies}
    spec.update(extra or {})
    out = subprocess.run([oracles.rapier_binary()], input=json.dumps(spec), capture_output=True, text=True, check=True)
    frames = json.loads(out.stdout)["frames"]
    T = np.array([f["tick"] for f in frames]) * DT
    X = np.array([[[np.nan if v is None else v for v in b] for b in f["bodies"]] for f in frames], float)
    last_spawn = max(spawn) * DT
    # settlement over the final 1 s: translation path + rotation path * collision radius
    props = {}
    import legophys
    m = T >= T[-1] - 1.0 - 1e-9
    radii = []
    for (mm, x, q) in sc.items:
        w = legophys.World.from_catalog_part(mm, xyz=[0, 0, 0.05])
        radii.append(w.body_mass_properties()[0]["collision_radius_m"])
    radii = np.array(radii)
    seg = np.linalg.norm(np.diff(X[m, :, :3], axis=0), axis=2).sum(0)
    qd = np.abs(np.sum(X[m][1:, :, 3:7] * X[m][:-1, :, 3:7], axis=2)).clip(0, 1)
    rot = (2 * np.arccos(qd)).sum(0)
    path = seg + rot * radii
    settled = bool(np.nanmax(path) <= 1e-4)
    # hard motion after last spawn + 0.6 s
    hm = T >= last_spawn + 0.6
    lin = float(np.nanmax(np.linalg.norm(X[hm, :, 7:10], axis=2)))
    ang = float(np.nanmax(np.linalg.norm(X[hm, :, 10:13], axis=2)))
    hard = lin > 1.0 or ang > 100.0
    # deepest overlap with legophys geometry on Rapier final poses
    sc2 = Scene()
    for (mm, x, q), b in zip(sc.items, X[-1]):
        sc2.add(mm, b[:3], b[3:7])
    deep = max_overlap(sc2.build()) * 1e3
    on_table = bool(np.all(X[-1, :, 2] > -0.003 - 0.002) and np.all(np.abs(X[-1, :, :2]) < 0.39))
    res = {"seed": seed, "parts": parts, "legophys_passed": g["passed"], "legophys_deepest_mm": g["deepest_overlap_mm"],
           "rapier_settled": settled, "rapier_worst_path_mm": float(np.nanmax(path) * 1e3),
           "rapier_median_path_mm": float(np.nanmedian(path) * 1e3), "rapier_deepest_mm": deep,
           "rapier_hard_motion": hard, "rapier_lin": lin, "rapier_ang": ang, "rapier_on_table": on_table,
           "rapier_passed": bool(settled and deep <= 1.0 and not hard and on_table), "extra": extra or {}}
    if not keep:
        import shutil
        shutil.rmtree(g["dir"], ignore_errors=True)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(replay(int(a[0]), int(a[1]) if len(a) > 1 else 30, float(a[2]) if len(a) > 2 else 10.0,
                            json.loads(a[3]) if len(a) > 3 else None)))
