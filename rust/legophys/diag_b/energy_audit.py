"""Impulse-energy audit for one drop case (default 3245a corner 0.45 m onto 3001), legophys.
Per tick from first contact (~30 ticks): KE lin/rot of the part, rows touching it (cached geometry), and the
per-substep trace (LEGOPHYS_DIAG_SUBSTEP_TRACE, set by this script) interleaved on stderr.
usage (fasttests dir, diag-wheel venv): python energy_audit.py [part h orient base] > out.txt 2> trace.txt"""
import os, sys, json, math
sys.path.insert(0, os.getcwd())
import numpy as np
part, h, ori, base = (sys.argv[1:5] + ["3245a", "0.45", "corner", "3001"][len(sys.argv) - 1:])[:4]
h = float(h)
import drop_rebound as dr
sc, i = dr.scene(part, h, ori, None if base == "table" else base)
w = sc.build()
mp = w.body_mass_properties()[i]
m, I = mp["mass_kg"], np.array(mp["tensor_kg_m2"])
body = i + 1  # legophys world body index (0 = table)
def ke():
    P = np.asarray(w.poses())[i]; V = np.asarray(w.velocities())[i]
    R = dr.qmat(P[3:])
    return 0.5 * m * float(V[:3] @ V[:3]), 0.5 * float(V[3:] @ (R @ I @ R.T) @ V[3:]), V
n = int((math.sqrt(2 * h / 9.81) + 0.3) / dr.DT)
first = None
for k in range(n):
    os.write(2, f"TICK {k}\n".encode())
    kl0, kr0, V0 = ke()
    w.step(1)
    kl, kr, V = ke()
    rows = [r for r in w.cached_pile_contact_geometry() if body in r["pair"]]
    touching = [r for r in rows if r["signed_gap_m"] < 1e-4]
    if first is None and touching:
        first = k
    if first is not None and k <= first + 30:
        J = sum(np.linalg.norm(r["solver_impulse_world_ns"]) for r in rows)
        print(f"tick {k} KE lin {kl*1e3:.4f} rot {kr*1e3:.4f} mJ (before {kl0*1e3:.4f} {kr0*1e3:.4f}) v {np.round(V[:3],3).tolist()} w {np.round(V[3:],2).tolist()} rows {len(rows)} touching {len(touching)} sum|J| {J:.3e}")
        for r in touching[:6]:
            print(f"    pair {r['pair']} sub {r['subshapes']} gap_um {r['signed_gap_m']*1e6:.1f} n1 {np.round(r['normal_body1'],3).tolist()} J {np.round(r['solver_impulse_world_ns'],6).tolist()}")
    if first is not None and k > first + 30:
        break
