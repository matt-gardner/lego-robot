"""Live-RL speed of the arm + production-pile scene (single thread per process).
Replays a pp_record run's per-tick commanded joints (control + step only, no recording/contact queries) in a fresh
world and times every tick, grouped by phase. usage: pp_bench.py RUN.npz OUT.json"""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pile_pick import build

d = np.load(sys.argv[1], allow_pickle=True)
cmd, ph = d["cmd"], [str(x) for x in d["tick_phase"]]
if os.environ.get("MAXTICKS"):
    cmd, ph = cmd[:int(os.environ["MAXTICKS"])], ph[:int(os.environ["MAXTICKS"])]
w, *_ = build()
dt = w.dt
wall = np.zeros(len(cmd))
for i, q in enumerate(cmd):
    t0 = time.perf_counter()
    w.control(list(map(float, q)))
    w.step(1)
    wall[i] = time.perf_counter() - t0
out = {"dt": dt, "ticks": len(cmd), "sim_s": len(cmd) * dt, "wall_s": float(wall.sum()), "rtf": len(cmd) * dt / float(wall.sum()),
       "pid": os.getpid(), "phases": {}}
for name in dict.fromkeys(ph):
    m = np.array([p == name for p in ph])
    out["phases"][name] = {"ticks": int(m.sum()), "ms_per_tick": float(wall[m].mean() * 1e3),
                           "ms_per_tick_p99": float(np.percentile(wall[m], 99) * 1e3), "rtf": float(dt / wall[m].mean())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "phases"}))
