"""Harvested pile probe: per-tick speeds of target + dynamic bodies. usage (fasttests dir): s49_probe.py SEED_SUBSTR TICKS"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import scenes
spec = [s for s in json.load(open("harvested.json")) if sys.argv[1] in s["state"]][0]
st = scenes.load_state(os.path.join("states", spec["state"]))
sc, ids, _ = scenes.extract(st, [spec["target"]], frozen=spec["frozen"], dynamic=spec["dynamic"])
w = sc.build()
bodies = [spec["target"]] + spec["dynamic"]
print("ids", {b: ids[b] for b in bodies})
for t in range(int(sys.argv[2])):
    w.step(1)
    V = np.asarray(w.velocities())
    sp = {b: float(np.linalg.norm(V[ids[b]][:3])) for b in bodies}
    om = {b: float(np.linalg.norm(V[ids[b]][3:])) for b in bodies}
    if t % 10 == 0 or max(sp.values()) > 0.05:
        print(t, " ".join(f"{b}:v{sp[b]*1e3:.1f}mm/s w{om[b]:.1f}" for b in bodies))
    if max(sp.values()) > 0.5:
        break
