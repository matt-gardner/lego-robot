"""Per-tick cost of the stick/exact path. usage (fasttests dir): stage_run.py s1716|gen30 NTICKS OUT.json
stderr carries STICKSTAGE lines (LEGOPHYS_STICK_STAGE=1); stage_sum.py combines both."""
import json, sys, time
import numpy as np
sys.path[:0] = [".", "../../../scripts"]
import legophys
which, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
walls = []


class Stop(Exception):
    pass


if which == "s1716":
    w = legophys.World.restore(open("/mnt/dockyard/lego-robot-data/outputs/s1716-warm-repro/tick5410.snapshot", "rb").read())
    for _ in range(N):
        t0 = time.perf_counter(); w.step(1); walls.append(time.perf_counter() - t0)
        print("TICKWALL", len(walls), walls[-1], file=sys.stderr, flush=True)
else:
    import build_large_catalog_piles as g
    from pathlib import Path
    _, _, parts, _, _ = g.load_list(Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"), (), None, True)
    orig = legophys.World.step

    def step(self, n=1):
        for _ in range(n):
            t0 = time.perf_counter(); orig(self, 1); walls.append(time.perf_counter() - t0)
            print("TICKWALL", len(walls), walls[-1], file=sys.stderr, flush=True)
            if len(walls) >= N:
                raise Stop()
    legophys.World.step = step
    try:
        r = g.build_pile(np.random.default_rng(11), parts, 30, 6, 2.0, 0.04)
        # final-pile creep: restore the final snapshot, 500 ticks, max body displacement (mm)
        if len(sys.argv) > 4 and sys.argv[4] == "creep":
            w = legophys.World.restore(r["snapshot"])
            p0 = np.asarray(w.poses())[:, :3]
            legophys.World.step = orig
            w.step(500)
            d = np.linalg.norm(np.asarray(w.poses())[:, :3] - p0, axis=1) * 1e3
            print("CREEP500 max_mm %.5f p90_mm %.5f worst_body %d passed %s" % (d.max(), np.percentile(d, 90), int(d.argmax()), r.get("passed")), file=sys.stderr, flush=True)
    except Stop:
        pass
w_ = np.asarray(walls)
res = dict(scene=which, ticks=len(w_), ms_per_tick=float(w_.mean() * 1e3), ms_p50=float(np.median(w_) * 1e3), ms_max=float(w_.max() * 1e3))
json.dump(res, open(out, "w")); print(json.dumps(res))
