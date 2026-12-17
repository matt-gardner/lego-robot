"""Stage profile (LEGOPHYS_PROFILE_NARROW=1) for rest88 (bench child) or the pile-pick scene (replay 2000 ticks).
usage: stageprof.py rest88|pick"""
import json, os, subprocess, sys, time
import numpy as np
which = sys.argv[1]
if which == "pick":
    sys.path.insert(0, "/tmp/pp")
    from pile_pick import build
    d = np.load("/tmp/pp/runF.npz", allow_pickle=True)
    w, *_ = build()
    cmd = d["cmd"]
    for q in cmd[:1000]:
        w.control(list(map(float, q))); w.step(1)
    w.narrow_profile(reset=True)
    t0 = time.perf_counter()
    for q in cmd[1000:4000]:
        w.control(list(map(float, q))); w.step(1)
    wall = time.perf_counter() - t0
    p = w.narrow_profile()
else:
    sys.path[:0] = ["/tmp/rs/rust/legophys/fasttests"]
    from frozen import load_state
    from lp_scene import Scene
    st = load_state("/tmp/rs/rust/legophys/fasttests/states/s203_tick14000.json")
    sc = Scene()
    for b in st["bodies"]:
        pp = b["pose_xyz_wxyz"]; sc.add(json.load(open(b["manifest_path"])), pp[:3], pp[3:])
    w = sc.build(); w.step(50); w.narrow_profile(reset=True)
    t0 = time.perf_counter(); w.step(300); wall = time.perf_counter() - t0
    p = w.narrow_profile()
s = p["stages"]
tot = s["step_total"]["wall_s"]
print(f"{which}: wall {wall:.2f} s, step_total {tot:.2f} s")
for k, v in sorted(s.items(), key=lambda x: -x[1]["wall_s"]):
    if v["wall_s"] > 0.002:
        print(f"  {k:26s} {v['wall_s']:7.3f} s  {100 * v['wall_s'] / tot:5.1f}%  calls {v['calls']}")
