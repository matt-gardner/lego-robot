"""Loaded pile solver rows at positive step-start gap (run from fasttests dir).
usage: SNAP=export.bin gap_rows.py T0 T1 [BODY]   (snapshot from THIS wheel; native checked)
For every solver_final pile row with signed_gap > 5 um and normal impulse > 0 (optionally touching BODY) prints:
pair, subshapes, producer, ledger speculative flag, step-start gap, normal impulse, and the normal closing distance over
the tick at the application point from pre-step and post-step velocities (rigid rate, gap_end ~= gap + vn_after*dt).
A loaded speculative row is physical when the bodies close the gap within the tick (gap_end ~ 0, not >> 0), i.e. the
row stops the approach exactly at contact; gap_end >> 5 um with load would be force at a distance.
Also prints how many consecutive ticks each (pair, subshape) key has carried such a row."""
import hashlib, json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T0, T1 = int(sys.argv[1]), int(sys.argv[2])
BODY = int(sys.argv[3]) if len(sys.argv) > 3 else None
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
SNAP = os.environ["SNAP"]
meta = json.load(open(SNAP + ".json"))
nat = hashlib.sha256(open(legophys._native.__file__, "rb").read()).hexdigest()[:8]
assert meta["native"] == nat, f"snapshot from native {meta['native']}, this wheel is {nat}: no cross-load"
w = legophys.World.restore(open(SNAP, "rb").read())
T = int(meta["tick"])
assert T <= T0
mp = {r["id"]: r for r in w.body_mass_properties()}
def goals():
    tick, prev = 0, None
    for i, (g, ticks) in enumerate(fx["schedule"]):
        g = np.asarray(g, float)
        for k in range(1, ticks + 1):
            tick += 1
            if i == 0:
                yield tick, (g if k == 1 else None)
            elif i >= ramp["from_segment"] and k <= ramp["ticks"]:
                yield tick, prev + (g - prev) * (k / ramp["ticks"])
            elif k == 1 or (i >= ramp["from_segment"] and k == ramp["ticks"] + 1):
                yield tick, g
            else:
                yield tick, None
        prev = g
def R(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def point_vel(P, V, bid, pt):
    if bid == 0:
        return np.zeros(3)
    p = P[bid - 1]; com = p[:3] + R(p[3:7]) @ np.asarray(mp[bid]["center_of_mass_m"], float)
    return V[bid - 1][:3] + np.cross(V[bid - 1][3:], pt - com)
w.configure_impulse_ledger(True)
dt = w.dt
last_g, streak, rows, nloaded = None, {}, [], 0
for tick, g in goals():
    if g is not None:
        last_g = g
    if tick <= T:
        continue
    if tick == T + 1 or g is not None:
        w.control(list(map(float, last_g)))
    P0, V0 = np.asarray(w.poses()), np.asarray(w.velocities())
    w.step(1)
    if tick <= T0:
        continue
    P1, V1 = np.asarray(w.poses()), np.asarray(w.velocities())
    L = w.impulse_ledger()["last_native_interval"]
    seen = set()
    for r in L.get("pairs", []):
        if r["phase"] != "solver_final" or not r["producer"].startswith("pile_") or r["producer"] == "pile_rolling_resistance":
            continue
        a, b = r["a"].get("body_id") or 0, r["b"].get("body_id") or 0
        if BODY is not None and BODY not in (a, b):
            continue
        n = np.asarray(r["normal_world"], float); jn = float(np.asarray(r["normal_impulse_on_b_world_ns"]) @ n)
        gap = float(r["signed_gap_m"])
        if gap <= 5e-6 or jn <= 0:
            continue
        nloaded += 1
        pt = np.asarray(r["application_point_world_m"], float)
        vn0 = (point_vel(P0, V0, b, pt) - point_vel(P0, V0, a, pt)) @ n
        vn1 = (point_vel(P1, V1, b, pt) - point_vel(P1, V1, a, pt)) @ n
        key = (a, b, r["a"].get("subshape_id"), r["b"].get("subshape_id"))
        seen.add(key); streak[key] = streak.get(key, 0) + 1
        rows.append(dict(tick=tick, a=a, b=b, sa=key[2], sb=key[3], producer=r["producer"], spec=r["speculative"],
                         gap_um=gap * 1e6, jn=jn, vn_before=vn0, vn_after=vn1, gap_end_um=(gap + vn1 * dt) * 1e6,
                         streak=streak[key]))
    for k in list(streak):
        if k not in seen:
            del streak[k]
    if tick >= T1:
        break
print(f"ticks {T0+1}..{T1} dt {dt}: loaded pile rows with gap > 5 um: {nloaded}")
print(f"{'tick':>6} {'pair':>7} {'sub':>9} {'producer':<28} {'spec':>5} {'gap_um':>8} {'Jn_Ns':>10} {'vn0_mm/s':>9} {'vn1_mm/s':>9} {'gap_end_um':>10} {'streak':>6}")
for x in rows:
    print(f"{x['tick']:>6} {x['a']:>3}-{x['b']:<3} {str(x['sa'])+'/'+str(x['sb']):>9} {x['producer']:<28} {str(x['spec']):>5} {x['gap_um']:>8.2f} "
          f"{x['jn']:>10.3e} {x['vn_before']*1e3:>9.2f} {x['vn_after']*1e3:>9.2f} {x['gap_end_um']:>10.3f} {x['streak']:>6}")
ge = np.array([x["gap_end_um"] for x in rows]) if rows else np.zeros(1)
print(f"gap_end_um: median {np.median(ge):.3f} p95 {np.percentile(ge, 95):.3f} max {ge.max():.3f}; "
      f"rows with gap_end > 5 um: {int((ge > 5).sum())}; max streak {max((x['streak'] for x in rows), default=0)}")
