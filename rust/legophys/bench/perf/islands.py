"""Island structure per tick (narrow_profile islands / largest_island_rows / solver_rows; reset each tick).
Speedup bound of an island-parallel solve with ideal scaling = solver_rows / largest_island_rows.
usage: islands.py rest88|gen30|pick"""
import json, sys, time
import numpy as np
which = sys.argv[1]
rows = []


def rec(w):
    p = w.narrow_profile(reset=True)
    if p["solver_rows"]:
        rows.append((p["islands"], p["largest_island_rows"], p["solver_rows"]))


if which == "pick":
    sys.path.insert(0, "/tmp/pp")
    from pile_pick import build
    d = np.load("/tmp/pp/runF.npz", allow_pickle=True)
    w, *_ = build()
    w.narrow_profile(reset=True)
    for q in d["cmd"][::1][:36000]:
        w.control(list(map(float, q))); w.step(1); rec(w)
elif which == "rest88":
    sys.path[:0] = ["/tmp/rs/rust/legophys/fasttests"]
    from frozen import load_state
    from lp_scene import Scene
    st = load_state("/tmp/rs/rust/legophys/fasttests/states/s203_tick14000.json")
    sc = Scene()
    for b in st["bodies"]:
        pp = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), pp[:3], pp[3:])
    w = sc.build(); w.step(50); w.narrow_profile(reset=True)
    for _ in range(300):
        w.step(1); rec(w)
else:
    sys.path[:0] = ["/tmp/rs/rust/legophys/fasttests", "/tmp/rs/scripts"]
    import legophys, build_large_catalog_piles as g
    from pathlib import Path
    _, _, parts, _, _ = g.load_list(Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"), (), None, True)
    orig = legophys.World.step

    def step(self, n=1):
        for _ in range(n):
            orig(self, 1); rec(self)
    legophys.World.step = step
    g.build_pile(np.random.default_rng(11), parts, 30, 6, 2.0, 0.04)
a = np.array(rows, float)
bound = a[:, 2] / np.maximum(a[:, 1], 1)
wbound = a[:, 2].sum() / a[:, 1].sum()
print(f"{which}: ticks {len(a)}  islands/tick p50 {np.median(a[:,0]):.0f} [min {a[:,0].min():.0f} max {a[:,0].max():.0f}]  "
      f"rows/tick p50 {np.median(a[:,2]):.0f}  largest-island share p50 {np.median(a[:,1]/a[:,2]):.2f}  "
      f"ideal island-parallel speedup of solve (rows-weighted) {wbound:.3f}  per-tick p10/p50/p90 {np.percentile(bound,10):.2f}/{np.median(bound):.2f}/{np.percentile(bound,90):.2f}")
