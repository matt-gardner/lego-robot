"""COM step vs velocity integration for one body on chosen ticks of the ramped push_pile replay (fasttests dir).
usage: com_step.py BODY TICKS(comma)
Prints, per tick: COM dz, v_before.z*dt, v_after.z*dt, v_avg.z*dt, and every ledger pose correction on the body.
The energy balance's PE-not-from-gravity term is m g (dz - v_avg.z dt); a symplectic-Euler COM update (dz = v_after dt)
makes that m g (v_after - v_before).z dt / 2, which is not a projection."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
B = int(sys.argv[1]); TICKS = sorted(int(x) for x in sys.argv[2].split(","))
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
for p in fx["parts"]:
    w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"])
mp = {r["id"]: r for r in w.body_mass_properties()}
m = mp[B]["mass_kg"]; c_local = np.asarray(mp[B]["center_of_mass_m"], float)
def R(q):
    a, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - a * z), 2 * (x * z + a * y)],
                     [2 * (x * y + a * z), 1 - 2 * (x * x + z * z), 2 * (y * z - a * x)],
                     [2 * (x * z - a * y), 2 * (y * z + a * x), 1 - 2 * (x * x + y * y)]])
def com():
    p = np.asarray(w.poses())[B - 1]; return p[:3] + R(p[3:7]) @ c_local
tick, prev = 0, None
for i, (g, ticks) in enumerate(fx["schedule"]):
    g = np.asarray(g, float)
    if i == 0:
        w.control(list(map(float, g))); w.step(ticks); tick += ticks; prev = g; continue
    ramped = i >= ramp["from_segment"]
    for k in range(1, ticks + 1):
        if ramped and k <= ramp["ticks"]:
            w.control(list(map(float, prev + (g - prev) * (k / ramp["ticks"]))))
        elif k == 1 or (ramped and k == ramp["ticks"] + 1):
            w.control(list(map(float, g)))
        rec = tick + 1 in TICKS
        if rec:
            w.configure_impulse_ledger(True)
            c0 = com(); v0 = np.asarray(w.velocities())[B - 1][:3].copy()
        w.step(1); tick += 1
        if rec:
            dt = w.dt; c1 = com(); v1 = np.asarray(w.velocities())[B - 1][:3]
            dz = c1[2] - c0[2]
            last = w.impulse_ledger(B)["last_native_interval"]
            pcs = [p for p in last.get("pose_corrections", []) if p["endpoint"].get("body_id") == B]
            print(f"tick {tick}: dz {dz*1e6:+.4f} um | v0z*dt {v0[2]*dt*1e6:+.4f} v1z*dt {v1[2]*dt*1e6:+.4f} vavg*dt {(v0[2]+v1[2])/2*dt*1e6:+.4f} um"
                  f" | dz - v1z*dt {(dz - v1[2]*dt)*1e6:+.4f} um, dz - vavg*dt {(dz - (v0[2]+v1[2])/2*dt)*1e6:+.4f} um"
                  f" -> m g (dz - vavg dt) {m*9.81*(dz - (v0[2]+v1[2])/2*dt)*1e9:+.4f} nJ; m g (dz - v1 dt) {m*9.81*(dz - v1[2]*dt)*1e9:+.4f} nJ")
            dxy = (c1 - c0)[:2] - v1[:2] * dt
            print(f"        horizontal: (c1-c0)_xy - v1_xy dt = {np.round(dxy*1e6, 4).tolist()} um; pose corrections: "
                  f"{[(p['producer'], np.round(np.asarray(p['com_translation_world_m'])*1e6, 4).tolist()) for p in pcs]}")
            w.configure_impulse_ledger(False)
        if tick >= TICKS[-1]:
            sys.exit(0)
    prev = g
