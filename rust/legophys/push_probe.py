"""push_pile_v4_0001 per-tick diagnosis (fasttests dir): fastest horizontal part, tick, and its contacts
(arm vs pile) around the peak. usage: push_probe.py"""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s.json")))
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
nb = len(np.asarray(w.velocities()))
print("bodies", nb, "part ids (velocity index) first/last", ids[0], ids[-1])
hist = []
best = (0, None, None)
tick = 0
for i, (g, ticks) in enumerate(fx["schedule"]):
    w.control(list(map(float, g)))
    if i == 0:
        w.step(ticks); tick += ticks; continue
    for _ in range(ticks):
        V0 = np.asarray(w.velocities())[ids].copy()
        w.step(1); tick += 1
        V = np.asarray(w.velocities())[ids]
        s = np.linalg.norm(V[:, :2], axis=1)
        k = int(s.argmax())
        hist.append((tick, k, float(s[k])))
        if s[k] > best[0] and tick <= int(os.environ.get("PROBE_MAX_TICK", "10**9").replace("10**9", "1000000000")):
            best = (float(s[k]), k, tick)
            snap = dict(tick=tick, k=k, v_before=V0[k].tolist(), v_after=V[k].tolist(),
                        arm=[str(c)[:200] for c in (w.current_arm_contacts() or [])],
                        pile=[str(c)[:200] for c in w.current_contacts_with_methods() if ids[k] + 1 in tuple(c[:2]) or ids[k] in tuple(c[:2])])
print("peak horizontal speed %.3f m/s part %s (list idx %d, vel idx %d) at tick %d" % (best[0], fx["parts"][best[1]]["manifest"]["part_id"], best[1], ids[best[1]], best[2]))
print("v before", np.round(snap["v_before"], 4).tolist()); print("v after ", np.round(snap["v_after"], 4).tolist())
print("arm contacts at peak:", len(snap["arm"])); [print("  ", c) for c in snap["arm"][:12]]
print("pile contacts of that body:"); [print("  ", c) for c in snap["pile"][:12]]
# ramp: speed of that part in the 10 ticks before the peak
ramp = [h for h in hist if best[2] - 12 <= h[0] <= best[2] + 3]
print("ticks around peak (tick, fastest idx, speed):", [(t, k, round(v, 3)) for t, k, v in ramp])
