"""Diagnostic: PGS convergence of resting piles vs sweep budget (LEGOPHYS_SUBSTEP_SWEEPS).

    python3 convergence.py --wheel W.whl [--out DIR]
Each (scene, per-substep sweeps) runs in a subprocess with LEGOPHYS_PROFILE_NARROW=1.
Scenes: rest88 (s203 tick 14000, 50 warm ticks), gen30end (final snapshot of bench gen30, seed 11).
Records 100 ticks x 4 substep solves: final residual (max |delta impulse|, N*s scene units),
converged fraction (<= 1e-6), residual at sweep checkpoints, worst-row body pairs in the final sweep.
Body ids are engine indices (0 = table).
"""
import collections, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402


def child(scene, out):
    import numpy as np
    sys.path[:0] = [bench.FT, os.path.join(bench.REPO, "scripts")]
    import legophys
    if scene == "rest88":
        from frozen import load_state
        from lp_scene import Scene
        st = load_state(f"{bench.FT}/states/s203_tick14000.json")
        sc = Scene()
        for b in st["bodies"]:
            p = b["pose_xyz_wxyz"]
            sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
        w = sc.build()
    else:
        snap = os.path.join(out, "gen30.snapshot")
        if not os.path.exists(snap):
            import build_large_catalog_piles as g
            from pathlib import Path
            _, _, parts, _, _ = g.load_list(Path(bench.LIST), (), None, True)
            r = g.build_pile(np.random.default_rng(11), parts, 30, 6, 2.0, 0.04)
            open(snap, "wb").write(r["snapshot"])
        w = legophys.World.restore(open(snap, "rb").read())
    w.step(50)
    w.solver_curves()
    w.step(100)
    rec = w.solver_curves()
    solves, cur = [], []
    for s, r, pair in rec:
        if s == 0 and cur:
            solves.append(cur)
            cur = []
        cur.append((r, pair))
    solves.append(cur)
    final = np.sqrt([c[-1][0] for c in solves])
    cps = {}
    for k in (1, 8, 32, 128, 512):
        vals = [np.sqrt(c[k - 1][0]) for c in solves if len(c) >= k]
        if vals:
            cps[k] = {"n": len(vals), "median": float(np.median(vals)), "max": float(np.max(vals))}
    worst = collections.Counter(tuple(c[-1][1]) for c in solves if c[-1][0] > 1e-12)
    pos = np.asarray(w.poses())
    return {"scene": scene, "sweeps_per_substep": os.environ.get("LEGOPHYS_SUBSTEP_SWEEPS"), "solves": len(solves),
            "sweeps_mean": float(np.mean([len(c) for c in solves])), "converged_frac": float(np.mean(final <= 1e-6)),
            "final_residual_median": float(np.median(final)), "final_residual_max": float(final.max()),
            "checkpoints": cps, "worst_pairs_top": [[list(p), n] for p, n in worst.most_common(8)],
            "worst_pair_z_mm": {f"{p[0]}-{p[1]}": [float(pos[i - 1][2] * 1e3) if i else None for i in p]
                                for p, _ in worst.most_common(3)}}


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        print(json.dumps(child(sys.argv[2], sys.argv[3])))
        sys.exit()
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--out", default="/tmp/conv-out")
    a = ap.parse_args()
    sys.path.insert(0, bench.FT)
    import run
    py = run.venv_for(a.wheel)["python"]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for scene in ("rest88", "gen30end"):
        for per in (8, 32, 128, 512):
            env = dict(os.environ, LEGOPHYS_PROFILE_NARROW="1", LEGOPHYS_SUBSTEP_SWEEPS=str(per))
            p = subprocess.run([py, os.path.abspath(__file__), "--child", scene, a.out], capture_output=True,
                               text=True, env=env, cwd="/")
            try:
                r = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception:
                r = {"scene": scene, "per": per, "error": p.stderr[-1500:]}
            rows.append(r)
            print(json.dumps(r), flush=True)
    json.dump(rows, open(os.path.join(a.out, "convergence.json"), "w"), indent=1)
