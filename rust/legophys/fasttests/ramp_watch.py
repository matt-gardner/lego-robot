"""Watch one engine body through the ramped push_pile_v4_0001 replay (run from fasttests dir).
usage: ramp_watch.py T0 T1 BODY [STRIDE] [LEDGER_TICK]
Prints speed / pose / contacts of BODY every STRIDE ticks in [T0, T1]; at LEDGER_TICK prints the impulse ledger
on BODY for that one step (arm + pile rows, solver_final and repairs)."""
import json, os, sys
sys.path.insert(0, ".")
import numpy as np
import legophys
T0, T1, B = map(int, sys.argv[1:4])
STRIDE = int(sys.argv[4]) if len(sys.argv) > 4 else 5
LT = int(sys.argv[5]) if len(sys.argv) > 5 else None
PROJ_TICKS = {int(x) for x in os.environ.get("PROJ_DIAG_TICKS", "").split(",") if x}
fx = json.load(open(os.path.join("fixtures", "push_pile_v4_0001_20mm_s_ramp.json")))
ramp = fx["ramp"]
w = legophys.World.from_compiled(fx["compiled"]["xml"], fx["compiled"]["description"])
ids = [w.add_catalog_part(json.dumps(p["manifest"]), p["xyz"], p["wxyz"]) - 1 for p in fx["parts"]]
name = {i + 1: p["manifest"]["part_id"] for i, p in zip(ids, fx["parts"])}
def end(e):
    return f'{e["kind"]}:{e["link_id"] if e["kind"] == "arm" else e["body_id"]}/{e["subshape_id"]}'
def ledger():
    last = w.impulse_ledger(B)["last_native_interval"]
    rows = []
    for r in last.get("pairs", []):
        j = np.asarray(r["impulse_on_b_world_ns"], float) * (1 if r["b"]["body_id"] == B else -1)
        if np.linalg.norm(j) > 0:
            rows.append((float(np.linalg.norm(j)), r, j))
    rows.sort(key=lambda x: -x[0])
    for m, r, j in rows[:14]:
        nn = float(np.linalg.norm(r["normal_impulse_on_b_world_ns"])); tt = float(np.linalg.norm(r["tangent_impulse_on_b_world_ns"]))
        print(f'   {end(r["a"]):>14} -> {end(r["b"]):<12} |J| {m:.3e} J_on_B {np.round(j, 7).tolist()} gap_mm {r["signed_gap_m"]*1e3:.4f} '
              f'n {np.round(r["normal_world"], 3).tolist()} t/n {tt / nn if nn > 0 else float("nan"):.3f} {r["producer"]}/{r["phase"]}')
    pc = [p for p in last.get("pose_corrections", [])]
    if pc:
        print("   pose corrections:", json.dumps(pc)[:400])
tick, prev = 0, None
print("body", B, "=", name.get(B))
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
        if LT is not None and tick + 1 == LT:
            w.configure_impulse_ledger(True)
        if PROJ_TICKS:
            if tick + 1 in PROJ_TICKS:
                os.environ["LEGOPHYS_DIAG_PROJ_BODY"] = str(B); print(f"--- PROJ diag step {tick + 1}", flush=True)
            else:
                os.environ.pop("LEGOPHYS_DIAG_PROJ_BODY", None)
        w.step(1); tick += 1
        if PROJ_TICKS and tick in PROJ_TICKS:
            sys.stdout.flush(); sys.stderr.flush()
        if LT is not None and tick == LT:
            v = np.asarray(w.velocities())[B - 1]
            print(f"LEDGER step {tick}: v {np.round(v, 4).tolist()}")
            ledger()
            w.configure_impulse_ledger(False)
        if T0 <= tick <= T1 and tick % STRIDE == 0:
            v = np.asarray(w.velocities())[B - 1]; p = np.asarray(w.poses())[B - 1]
            cs = [c for c in w.current_contacts_with_methods() if B in (int(c[0]), int(c[1]))]
            others = sorted({int(c[0]) if int(c[1]) == B else int(c[1]) for c in cs})
            ac = [list(c) for c in w.current_arm_contacts() if int(c[1]) == B]
            q = p[3:7]
            tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))
            print(f"tick {tick} |vh| {np.linalg.norm(v[:2]):.4f} v {np.round(v[:3], 4).tolist()} w {np.round(v[3:], 2).tolist()} "
                  f"z_mm {p[2]*1e3:.2f} tilt_deg {tilt:.1f} touching {[(o, name.get(o, 'static')) for o in others]} arm {ac}")
        if tick >= max(T1, LT or 0):
            sys.exit(0)
    prev = g
