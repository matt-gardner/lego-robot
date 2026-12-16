"""legophys performance benchmark + trajectory bit-identity.

    python3 rust/legophys/bench/bench.py --wheel W.whl [--only a,b] [--repeat N] [--out DIR] [--env K=V]

Scenarios (each in its own subprocess, venv per wheel sha via fasttests/run.py venv_for):
  gen30/gen80/gen150  real generator build_pile (scripts/build_large_catalog_piles.py, unchanged)
                      seed 11, batch 6, region 0.04 m, settle 2 s: drops + settling.
  rest88              s203 tick-14000 pile (88 bodies) cold from poses, 50 warm + 300 timed ticks.
  rest150             gen150's final snapshot (from this --out dir) restored, 300 timed ticks.
  arm                 fasttests arm_trace(with_brick=True): 8 hold ticks + 800 driven ticks.
Each scenario reports wall, ticks, ms/tick and a sha256 over the bit pattern of the full recorded
trajectory (generator: all 30 fps frames + final float64 poses/velocities; rest: float64 poses every
25 ticks + final velocities; arm: the suite's arm identity hash). Equal hash = bit-identical run.
"""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FT = os.path.join(REPO, "rust", "legophys", "fasttests")
LIST = "/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"
SCEN = ["gen30", "gen80", "gen150", "rest88", "rest150", "arm"]


def h(*arrs):
    import numpy as np
    d = hashlib.sha256()
    for a in arrs:
        d.update(np.ascontiguousarray(a).tobytes())
    return d.hexdigest()


def child(name, out):
    import numpy as np
    sys.path[:0] = [FT, os.path.join(REPO, "scripts")]
    import legophys
    res = {"scenario": name}
    if name.startswith("gen"):
        import build_large_catalog_piles as g
        from pathlib import Path
        _, _, parts, _, _ = g.load_list(Path(LIST), (), None, True)
        rng = np.random.default_rng(11)
        t0 = time.perf_counter()
        r = g.build_pile(rng, parts, int(name[3:]), 6, 2.0, 0.04)
        wall = time.perf_counter() - t0
        res.update(wall_s=wall, ticks=r["ticks"], ms_per_tick=wall / r["ticks"] * 1e3, passed=r["passed"],
                   bodies=len(r["plan"]), contacts_end=r["overlap_count"], checks=r["checks"],
                   deepest_overlap_mm=r["deepest_overlap_mm"], settled_s=r["simulated_s"],
                   hash=h(r["frames"], np.asarray(r["final_poses_xyzwxyz"], np.float64),
                          np.asarray(r["final_velocities"], np.float64)))
        if name == "gen150":
            open(os.path.join(out, "gen150.snapshot"), "wb").write(r["snapshot"])
        if os.environ.get("LEGOPHYS_PROFILE_NARROW") == "1":
            res["profile"] = legophys.World.restore(r["snapshot"]).narrow_profile()
        return res
    if name.startswith("rest"):
        if name == "rest88":
            from frozen import load_state
            from lp_scene import Scene
            st = load_state(f"{FT}/states/s203_tick14000.json")
            sc = Scene()
            for b in st["bodies"]:
                p = b["pose_xyz_wxyz"]
                sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
            w = sc.build()
            w.step(50)
        else:
            snap = os.path.join(out, "gen150.snapshot")
            if not os.path.exists(snap):
                return dict(res, skipped="no gen150.snapshot")
            try:
                w = legophys.World.restore(open(snap, "rb").read())
            except Exception as e:
                return dict(res, skipped=repr(e)[:200])
        rec, t = [], 0.
        for _ in range(12):
            t0 = time.perf_counter()
            w.step(25)
            t += time.perf_counter() - t0
            rec.append(np.asarray(w.poses(), np.float64))
        res.update(wall_s=t, ticks=300, ms_per_tick=t / 300 * 1e3, bodies=len(rec[0]),
                   contacts_end=len(w.current_contacts()),
                   hash=h(np.stack(rec), np.asarray(w.velocities(), np.float64)))
    elif name == "arm":
        import scenes
        t0 = time.perf_counter()
        hh, w = scenes.arm_trace(True)
        wall = time.perf_counter() - t0
        res.update(wall_s=wall, ticks=808, ms_per_tick=wall / 808 * 1e3, hash=hh)
    if os.environ.get("LEGOPHYS_PROFILE_NARROW") == "1":
        res["profile"] = w.narrow_profile()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--only")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default="/tmp/bench-out")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()
    sys.path.insert(0, FT)
    import run
    info = run.venv_for(a.wheel)
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, **dict(e.split("=", 1) for e in a.env))
    rows = []
    for n in (a.only.split(",") if a.only else SCEN):
        for k in range(a.repeat):
            p = subprocess.run([info["python"], os.path.abspath(__file__), "--child", n, a.out],
                               capture_output=True, text=True, env=env, cwd="/")
            try:
                r = json.loads(p.stdout.strip().splitlines()[-1])
            except Exception:
                r = {"scenario": n, "error": p.stderr[-1500:]}
            r["rep"], r["loadavg_1m"] = k, os.getloadavg()[0]
            rows.append(r)
            print(json.dumps({k2: v for k2, v in r.items() if k2 != "profile"}), flush=True)
    json.dump({"wheel": info, "env": a.env, "rows": rows}, open(os.path.join(a.out, "report.json"), "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        print(json.dumps(child(sys.argv[2], sys.argv[3])))
    else:
        main()
