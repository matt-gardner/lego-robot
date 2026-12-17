"""Loaded pile solver rows at positive step-start gap on the bench scenes (run from fasttests dir).
usage: gap_rows_bench.py rest88|gen30
rest88: s203 tick-14000 pile cold from poses, 50 warm + 300 ticks (bench.py). gen30: generator build_pile seed 11,
batch 6, settle 2 s, region 0.04 m (bench.py), every world step split into single ticks so each tick's ledger is read.
Counts per tick-row: loaded (J_n > 0) pile solver rows with signed_gap > 5 um slop, how the ledger labels them, and
their end-of-tick gap gap + vn_after*dt at the application point (physical speculative row: ~0)."""
import json, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "scripts")]
import legophys
SC = sys.argv[1]
stats = dict(ticks=0, rows=0, loaded=0, loaded_gap=0, labelled_spec=0, gap_end_gt5=0, max_gap_um=0.0, max_gap_end_um=-1e9,
             unexplained_gt5=0, max_unexplained_um=-1e9)
worst = []
gap_ends = []
def R(q):
    w_, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w_ * z), 2 * (x * z + w_ * y)],
                     [2 * (x * y + w_ * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w_ * x)],
                     [2 * (x * z - w_ * y), 2 * (y * z + w_ * x), 1 - 2 * (x * x + y * y)]])
def account(w, P0, V0):
    L = w.impulse_ledger()["last_native_interval"]
    P, V = np.asarray(w.poses()), np.asarray(w.velocities())
    com = {r["id"]: np.asarray(r["center_of_mass_m"], float) for r in w.body_mass_properties()}
    def pv(bid, pt, P=P, V=V):
        if bid == 0:
            return np.zeros(3)
        p = P[bid - 1]; c = p[:3] + R(p[3:7]) @ com[bid]
        return V[bid - 1][:3] + np.cross(V[bid - 1][3:], pt - c)
    stats["ticks"] += 1
    for r in L.get("pairs", []):
        if r["phase"] != "solver_final" or not r["producer"].startswith("pile_") or r["producer"] == "pile_rolling_resistance":
            continue
        stats["rows"] += 1
        n = np.asarray(r["normal_world"], float); jn = float(np.asarray(r["normal_impulse_on_b_world_ns"]) @ n)
        if jn <= 0:
            continue
        stats["loaded"] += 1
        gap = float(r["signed_gap_m"])
        if gap <= 5e-6:
            continue
        a, b = r["a"].get("body_id") or 0, r["b"].get("body_id") or 0
        pt = np.asarray(r["application_point_world_m"], float)
        ge = (gap + (pv(b, pt) - pv(a, pt)) @ n * w.dt) * 1e6
        # closing capacity over the tick: pre-step approach plus gravity's free-fall gain (normal component)
        vb = (pv(b, pt, P0, V0) - pv(a, pt, P0, V0)) @ n
        va_ = (pv(b, pt) - pv(a, pt)) @ n
        cap = max(0.0, -vb * w.dt, -va_ * w.dt) + 0.5 * 9.81 * w.dt ** 2 * abs(n[2])
        unexpl = (gap - cap) * 1e6
        stats["unexplained_gt5"] += unexpl > 5; stats["max_unexplained_um"] = max(stats["max_unexplained_um"], unexpl)
        if unexpl > 5:
            worst.append((unexpl, stats["ticks"], a, b, gap * 1e6, jn, vb * 1e3))
        stats["loaded_gap"] += 1; stats["labelled_spec"] += bool(r["speculative"])
        stats["gap_end_gt5"] += ge > 5; gap_ends.append(ge)
        stats["max_gap_um"] = max(stats["max_gap_um"], gap * 1e6); stats["max_gap_end_um"] = max(stats["max_gap_end_um"], ge)
        if os.environ.get("DUMP") and gap * 1e6 > float(os.environ.get("DUMP_MIN_UM", "0")) and len(gap_ends) <= int(os.environ["DUMP"]):
            vn = (pv(b, pt) - pv(a, pt)) @ n
            print(f"ROW tick {stats['ticks']} pair {a}-{b} sub {r['a'].get('subshape_id')}/{r['b'].get('subshape_id')} {r['producer']} "
                  f"gap_um {gap*1e6:.2f} Jn {jn:.3e} vn_after_mm/s {vn*1e3:.3f} gap_end_um {ge:.2f} n {np.round(n, 3).tolist()} "
                  f"pt {np.round(pt*1e3, 3).tolist()} dt {w.dt}", flush=True)
TRACE = None
if os.environ.get("TRACE"):   # TRACE="t1,t2:b1,b2" -> per listed tick: listed bodies' v/w before-after and all their loaded rows
    tt, bb = os.environ["TRACE"].split(":")
    TRACE = ({int(x) for x in tt.split(",")}, {int(x) for x in bb.split(",")})
def trace(w, P0, V0):
    P1, V1 = np.asarray(w.poses()), np.asarray(w.velocities())
    print(f"TRACE tick {stats['ticks']} dt {w.dt}")
    for bid in sorted(TRACE[1]):
        print(f"  b{bid} v {np.round(V0[bid-1][:3]*1e3, 1).tolist()} -> {np.round(V1[bid-1][:3]*1e3, 1).tolist()} mm/s  "
              f"w {np.round(V0[bid-1][3:], 2).tolist()} -> {np.round(V1[bid-1][3:], 2).tolist()}  z {P1[bid-1][2]*1e3:.3f} mm")
    L = w.impulse_ledger()["last_native_interval"]
    for r in L.get("pairs", []):
        a, b = r["a"].get("body_id") or 0, r["b"].get("body_id") or 0
        if not ({a, b} & TRACE[1]) or r["phase"] != "solver_final" or r["producer"] == "pile_rolling_resistance":
            continue
        n = np.asarray(r["normal_world"], float); jn = float(np.asarray(r["normal_impulse_on_b_world_ns"]) @ n)
        if jn <= 1e-7:
            continue
        print(f"    {a}-{b} sub {r['a'].get('subshape_id')}/{r['b'].get('subshape_id')} {r['producer']} spec {r['speculative']} "
              f"gap_um {r['signed_gap_m']*1e6:.2f} Jn {jn:.3e} n {np.round(n, 3).tolist()} pt_mm {np.round(np.asarray(r['application_point_world_m'])*1e3, 2).tolist()}")
EB = tuple(int(x) for x in os.environ["EB"].split(",")) if os.environ.get("EB") else None   # EB="T0,T1,BODY"
EB_TOT = {}
def eb(w, P0, V0):
    """Per-tick energy balance of one body (energy_balance.py conventions: v_avg work, integration_steps PE side)."""
    T, B = stats["ticks"], EB[2]
    mp = next(r for r in w.body_mass_properties() if r["id"] == B)
    m = float(mp["mass_kg"]); cl = np.asarray(mp["center_of_mass_m"], float); I = np.asarray(mp["tensor_kg_m2"], float).reshape(3, 3)
    P1, V1 = np.asarray(w.poses()), np.asarray(w.velocities())
    def st(P, V):
        Rm = R(P[B - 1][3:7]); c = P[B - 1][:3] + Rm @ cl; v, om = V[B - 1][:3], V[B - 1][3:]
        return Rm, c, v, om, 0.5 * m * v @ v + 0.5 * om @ (Rm @ I @ Rm.T) @ om, m * 9.81 * c[2]
    R0, c0, v0, o0, K0, U0 = st(P0, V0); R1, c1, v1, o1, K1, U1 = st(P1, V1)
    va, oa = (v0 + v1) / 2, (o0 + o1) / 2
    L = w.impulse_ledger()["last_native_interval"]
    groups = {}
    for r in L.get("pairs", []):
        a, b = r["a"].get("body_id") or 0, r["b"].get("body_id") or 0
        if B not in (a, b) or r["a"].get("kind") == "arm":
            continue
        sg = 1.0 if b == B else -1.0
        J = sg * np.asarray(r["impulse_on_b_world_ns"], float)
        M = np.asarray(r["moment_on_b_about_reference_world_nms" if b == B else "moment_on_a_about_reference_world_nms"], float)
        Wt = J @ va + M @ oa
        o = a if b == B else b
        part = "table" if o == 0 else f"b{o}"
        cls = "spec" if r.get("speculative") else ("pen" if r["signed_gap_m"] < 0 else "touch")
        k = f"{part}|{r['phase']}/{cls}" if r["producer"] != "pile_rolling_resistance" else f"{part}|rolling"
        groups[k] = groups.get(k, 0.0) + Wt
    pc = sum(m * 9.81 * float(x["com_translation_world_m"][2]) for x in L.get("pose_corrections", []) if x["endpoint"].get("body_id") == B)
    stp = [s for s in L.get("integration_steps", []) if s["body_id"] == B]
    dz = float(stp[0]["com_displacement_world_m"][2]) if stp else v1[2] * w.dt
    Wg = -m * 9.81 * va[2] * w.dt
    Wrows = sum(groups.values())
    resKE = (K1 - K0) - Wrows - Wg; resPE = (U1 - U0) - m * 9.81 * dz - pc
    for k, v in groups.items():
        EB_TOT[k] = EB_TOT.get(k, 0.0) + v
    EB_TOT["_proj"] = EB_TOT.get("_proj", 0.0) + pc
    top = sorted(groups.items(), key=lambda kv: -abs(kv[1]))[:5]
    print(f"EB tick {T} |v| {np.linalg.norm(v1)*1e3:7.1f} mm/s |w| {np.linalg.norm(o1):6.1f} KE {K1*1e6:8.3f} uJ PE {U1*1e6:8.3f} uJ "
          f"dE {(K1+U1-K0-U0)*1e6:+8.3f} Wrows {Wrows*1e6:+8.3f} Wg {Wg*1e6:+7.3f} Wproj {pc*1e6:+7.3f} resKE {resKE*1e6:+.1e} resPE {resPE*1e6:+.1e} | "
          + "  ".join(f"{k} {v*1e6:+.3f}" for k, v in top), flush=True)
class Proxy:
    def __init__(self, w):
        self._w = w; w.configure_impulse_ledger(True)
    def step(self, n=1):
        for _ in range(int(n)):
            P0, V0 = np.asarray(self._w.poses()), np.asarray(self._w.velocities())
            self._w.step(1); account(self._w, P0, V0)
            if TRACE and stats["ticks"] in TRACE[0]:
                trace(self._w, P0, V0)
            if EB and EB[0] <= stats["ticks"] <= EB[1]:
                print(f"EBWORLD {id(self._w)} bodies {len(P0)}", flush=True) if stats["ticks"] == EB[0] else None
                eb(self._w, P0, V0)
    def __getattr__(self, k):
        return getattr(self._w, k)
if SC == "rest88":
    from frozen import load_state
    from lp_scene import Scene
    st = load_state(f"{HERE}/states/s203_tick14000.json")
    sc = Scene()
    for b in st["bodies"]:
        p = b["pose_xyz_wxyz"]
        sc.add(json.load(open(b["manifest_path"])), p[:3], p[3:])
    w = Proxy(sc.build())
    w.step(350)
else:
    import build_large_catalog_piles as g
    from pathlib import Path
    real = legophys.World
    shim = types.SimpleNamespace(World=types.SimpleNamespace(
        from_catalog_part=lambda *a, **k: Proxy(real.from_catalog_part(*a, **k)),
        restore=real.restore, from_compiled=real.from_compiled), _native=legophys._native)
    g.legophys = shim
    _, _, parts, _, _ = g.load_list(Path("/mnt/dockyard/lego-robot-data/outputs/rust-catalog-v2/pile-eligible-277/list-v22.json"), (), None, True)
    r = g.build_pile(np.random.default_rng(11), parts, 30, 6, 2.0, 0.04)
    print("gen30 passed", r["passed"], "ticks", r["ticks"])
ge = np.asarray(gap_ends) if gap_ends else np.zeros(1)
print(SC, json.dumps({k: (float(v) if isinstance(v, float) else int(v)) for k, v in stats.items()}))
print(f"{SC} gap_end_um of loaded gap>5um rows: median {np.median(ge):.3f} p99 {np.percentile(ge, 99):.3f} max {ge.max():.3f}")
for x in sorted(worst, reverse=True)[:12]:
    print(f"{SC} UNEXPLAINED {x[0]:.2f} um: tick {x[1]} pair {x[2]}-{x[3]} gap_um {x[4]:.2f} Jn {x[5]:.3e} vn_before_mm/s {x[6]:.3f}")
if EB:
    print("EB cumulative work (uJ):", "  ".join(f"{k} {v*1e6:+.3f}" for k, v in sorted(EB_TOT.items(), key=lambda kv: -abs(kv[1]))))
